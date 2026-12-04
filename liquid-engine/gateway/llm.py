"""Minimal OpenAI-compatible chat client (stdlib only): works with any /v1 server (lion, liquid-server, llama-server,
vLLM, SGLang, Ollama, LM Studio, OpenAI, OpenRouter, ...).

Two request fields are not part of the OpenAI API and are dropped by themselves when a server refuses them:
  chat_template_kwargs {"enable_thinking"}  reasoning on/off for llama.cpp, vLLM, SGLang and our engines;
  stream_options {"include_usage"}           token counts at the end of a stream.
A 400 with either present is retried once without them, and they stay off for that client. A 4xx/5xx that blames
`tools` (llama-server without --jinja, vLLM without --enable-auto-tool-choice, models without tool support) is
retried without tools, and that model stays tool-less (`no_tools`) until the gateway restarts.
"""
import json
import re
import urllib.error
import urllib.parse
import urllib.request

OPTIONAL = ("chat_template_kwargs", "stream_options")
# a 400 about a request field (not, say, a context overflow): only then are the OPTIONAL fields dropped
FIELD_ERROR = re.compile(r"chat_template_kwargs|stream_options|unrecogni[sz]ed|unknown (field|param|arg)|unexpected|"
                         r"extra (inputs|fields)|not permitted|additional propert|invalid (field|param|request arg)", re.I)


class ServerError(RuntimeError):
    def __init__(self, code, msg):
        super().__init__(f"server error {code}: {msg}")
        self.code, self.msg = code, msg


class LLM:
    def __init__(self, base_url="http://127.0.0.1:11434/v1", model="", api_key=None, timeout=900, log=None):
        self.base = base_url.rstrip("/")
        self.model, self.api_key, self.timeout = model, api_key, timeout
        self.log = log or (lambda *a: None)
        self.extras = True      # send OPTIONAL fields until the server refuses them
        self.no_tools = {}      # model -> the server's reason for refusing tools

    def _open(self, path, body=None, timeout=None):
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(body).encode() if body is not None else None
        try:
            return urllib.request.urlopen(urllib.request.Request(self.base + path, data, h), timeout=timeout or self.timeout)
        except urllib.error.HTTPError as e:  # surface the server's message, not just "Bad Request"
            try:
                j = json.load(e)
                err = j.get("error", j) if isinstance(j, dict) else j
                msg = (err.get("message") or err.get("detail") or err) if isinstance(err, dict) else err
                msg = msg if isinstance(msg, str) else json.dumps(msg)
            except Exception:
                msg = str(e)
            raise ServerError(e.code, msg) from None

    def _post(self, body):
        """POST /chat/completions, falling back as described in the module docstring."""
        try:
            return self._open("/chat/completions", body)
        except ServerError as e:
            if e.code == 400 and any(k in body for k in OPTIONAL) and FIELD_ERROR.search(e.msg):
                self.extras = False
                self.log(f"server refused a request ({e.msg[:150]}); retrying without {', '.join(OPTIONAL)} from now on")
                return self._post({k: v for k, v in body.items() if k not in OPTIONAL})
            if body.get("tools") and e.code in (400, 404, 422, 500, 501) and re.search(r"tool", e.msg, re.I):
                self.no_tools[body.get("model")] = e.msg[:200]
                self.log(f"server refused tools for {body.get('model')} ({e.msg[:150]}); answering without tools")
                return self._post({k: v for k, v in body.items() if k not in ("tools", "tool_choice")})
            raise

    def _body(self, messages, think, model, **kw):
        b = {"model": model or self.model, "messages": messages, **kw}
        if b["model"] in self.no_tools:
            b.pop("tools", None)
        if think is not None:
            b["chat_template_kwargs"] = {"enable_thinking": bool(think)}
        if not self.extras:
            for k in OPTIONAL:
                b.pop(k, None)
        return b

    def chat(self, messages, think=None, model=None, **kw):
        """Non-streaming call -> {"content", "reasoning", "tool_calls", "finish", "usage"}."""
        with self._post(self._body(messages, think, model, **kw)) as r:
            j = json.load(r)
        c = j["choices"][0]
        m = c.get("message") or {}
        return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or m.get("reasoning") or "",
                "tool_calls": m.get("tool_calls") or [], "finish": c.get("finish_reason"), "usage": j.get("usage") or {}}

    def stream(self, messages, think=None, model=None, cancel=None, **kw):
        """Yields ("reasoning", text) / ("content", text) deltas, ("tool", name) when a tool call starts, then
        ("done", {"finish", "usage", "timings", "tool_calls"}); tool_calls are assembled from the streamed pieces
        (OpenAI deltas keyed by index: id/name once, arguments in fragments) as [{id, type, function{name, arguments}}].
        Setting the `cancel` threading.Event closes the connection (the server then frees the slot)."""
        body = self._body(messages, think, model, stream=True, stream_options={"include_usage": True}, **kw)
        info = {"finish": None, "usage": {}, "timings": {}, "tool_calls": []}
        calls = {}
        with self._post(body) as r:
            for raw in r:
                if cancel is not None and cancel.is_set():
                    info["finish"] = "cancelled"
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                j = json.loads(data)
                if j.get("error"):
                    e = j["error"]
                    raise RuntimeError(e.get("message", str(e)) if isinstance(e, dict) else str(e))
                info["usage"] = j.get("usage") or info["usage"]
                info["timings"] = j.get("timings") or info["timings"]
                for c in j.get("choices") or []:
                    d = c.get("delta") or {}
                    rd = d.get("reasoning_content") or d.get("reasoning")
                    if rd and isinstance(rd, str):
                        yield "reasoning", rd
                    if d.get("content"):
                        yield "content", d["content"]
                    for tc in d.get("tool_calls") or []:
                        i = tc.get("index", len(calls))
                        cur = calls.setdefault(i, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                        f = tc.get("function") or {}
                        cur["id"] = tc.get("id") or cur["id"]
                        if f.get("name") and f["name"] != cur["function"]["name"]:
                            cur["function"]["name"] += f["name"]
                            yield "tool", cur["function"]["name"]
                        a = f.get("arguments")
                        cur["function"]["arguments"] += a if isinstance(a, str) else (json.dumps(a) if a else "")
                    if c.get("finish_reason"):
                        info["finish"] = c["finish_reason"]
        info["tool_calls"] = [calls[i] for i in sorted(calls) if calls[i]["function"]["name"]]
        for n, tc in enumerate(info["tool_calls"]):
            tc["id"] = tc["id"] or f"call_{n}"
        yield "done", info

    def models(self):
        return [m["id"] for m in self.model_info()]

    def model_info(self):
        """The raw /models entries (servers add fields: meta.n_ctx, max_model_len, context_length...)."""
        with self._open("/models", timeout=10) as r:
            return json.load(r).get("data", [])

    def server_default(self):
        """The model a router serves by default, or None: lion and llama-server in router mode answer /props with
        role "router" and their default model's props."""
        try:
            root = re.sub(r"/v1$", "", self.base)
            with urllib.request.urlopen(f"{root}/props", timeout=5) as r:
                j = json.load(r)
            if j.get("role") == "router":
                m = j.get("model_alias") or j.get("model")
                return m if isinstance(m, str) and m else None
        except Exception:
            pass
        return None

    def context_window(self, model):
        """The model's context size in tokens, as the server reports it, or None. /models fields first (lion and our
        engines: meta.n_ctx; vLLM: max_model_len; OpenRouter, LM Studio: context_length), then llama-server's /props."""
        try:
            for m in self.model_info():
                if m.get("id") == model:
                    for v in ((m.get("meta") or {}).get("n_ctx"), m.get("max_model_len"), m.get("context_length"),
                              m.get("context_window"), m.get("max_context_length")):
                        if isinstance(v, int) and v > 0:
                            return v
        except Exception:
            pass
        try:
            root = re.sub(r"/v1$", "", self.base)
            with urllib.request.urlopen(f"{root}/props?model={urllib.parse.quote(model)}", timeout=5) as r:
                j = json.load(r)
            v = (j.get("default_generation_settings") or {}).get("n_ctx") or j.get("n_ctx")
            return v if isinstance(v, int) and v > 0 else None
        except Exception:
            return None
