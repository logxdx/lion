"""Minimal OpenAI-compatible chat client (stdlib only) for liquid-server or any /v1 endpoint."""
import json
import urllib.error
import urllib.request


class LLM:
    def __init__(self, base_url="http://127.0.0.1:11434/v1", model="lfm3", api_key=None, timeout=900):
        self.base = base_url.rstrip("/")
        self.model, self.api_key, self.timeout = model, api_key, timeout

    def _open(self, path, body=None, timeout=None):
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(body).encode() if body is not None else None
        try:
            return urllib.request.urlopen(urllib.request.Request(self.base + path, data, h), timeout=timeout or self.timeout)
        except urllib.error.HTTPError as e:  # surface the server's message, not just "Bad Request"
            try:
                msg = json.load(e)["error"]["message"]
            except Exception:
                msg = str(e)
            raise RuntimeError(f"server error {e.code}: {msg}") from None

    def _body(self, messages, think, model, **kw):
        b = {"model": model or self.model, "messages": messages, **kw}
        if think is not None:
            b["chat_template_kwargs"] = {"enable_thinking": bool(think)}
        return b

    def chat(self, messages, think=None, model=None, **kw):
        """Non-streaming call -> {"content", "reasoning", "finish", "usage"}."""
        with self._open("/chat/completions", self._body(messages, think, model, **kw)) as r:
            j = json.load(r)
        c = j["choices"][0]
        m = c.get("message") or {}
        return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
                "finish": c.get("finish_reason"), "usage": j.get("usage") or {}}

    def stream(self, messages, think=None, model=None, cancel=None, **kw):
        """Yields ("reasoning", text) / ("content", text) deltas, then ("done", {"finish", "usage", "timings"}).
        Setting the `cancel` threading.Event closes the connection (the server then frees the slot)."""
        body = self._body(messages, think, model, stream=True, stream_options={"include_usage": True}, **kw)
        info = {"finish": None, "usage": {}, "timings": {}}
        with self._open("/chat/completions", body) as r:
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
                    raise RuntimeError(j["error"].get("message", str(j["error"])))
                info["usage"] = j.get("usage") or info["usage"]
                info["timings"] = j.get("timings") or info["timings"]
                for c in j.get("choices") or []:
                    d = c.get("delta") or {}
                    if d.get("reasoning_content"):
                        yield "reasoning", d["reasoning_content"]
                    if d.get("content"):
                        yield "content", d["content"]
                    if c.get("finish_reason"):
                        info["finish"] = c["finish_reason"]
        yield "done", info

    def models(self):
        with self._open("/models", timeout=5) as r:
            return [m["id"] for m in json.load(r).get("data", [])]
