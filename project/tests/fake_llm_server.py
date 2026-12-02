"""Servidor local que imita las APIs de OpenAI y Anthropic, para probar la resiliencia
del conector con los SDKs reales, sin API keys ni costo.

A cada proveedor se le da un guion: la respuesta de cada request, en orden. Cuando
se termina el guion, responde "ok".

    ok          respuesta exitosa (normal o en streaming, según el request)
    429         rate limit sin Retry-After
    429:5       rate limit con Retry-After de 5 segundos
    500, 503... error del servidor con ese código (529 = Anthropic saturado)
    timeout     no responde hasta pasados `hang_s` segundos
    cut         corta la conexión: sin respuesta, o a mitad del stream
    badjson     responde 200 con texto que no es JSON (solo sin streaming)

Sin streaming, "ok" responde un JSON: {"respuesta": "de <proveedor>"}.

Uso manual (ver README, "Pruebas de resiliencia"):

    python3 tests/fake_llm_server.py --port 8765 --anthropic 429:5 --openai 500,500,500
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OPENAI = "openai"
ANTHROPIC = "anthropic"
STEP_PATTERN = re.compile(r"^(ok|badjson|timeout|cut|429(:\d+(\.\d+)?)?|5\d\d)$")


class FakeLLMServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 0, hang_s: float = 5.0, verbose: bool = False):
        self.hang_s = hang_s
        self.verbose = verbose
        self.requests: list[dict] = []
        self._scripts: dict[str, list[str]] = {OPENAI: [], ANTHROPIC: []}
        self._lock = threading.Lock()
        handler = type("Handler", (_Handler,), {"fake": self})
        self._httpd = ThreadingHTTPServer((host, port), handler)
        self._httpd.daemon_threads = True
        self._httpd.block_on_close = False  # no esperar a los requests colgados por "timeout"
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> "FakeLLMServer":
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05},
                                        daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def script(self, provider: str, *steps: str) -> None:
        """Define las próximas respuestas de un proveedor."""
        for step in steps:
            if not STEP_PATTERN.match(step):
                raise ValueError(f"paso inválido: {step!r}")
        with self._lock:
            self._scripts[provider] = list(steps)

    def calls(self, provider: str) -> int:
        with self._lock:
            return sum(1 for r in self.requests if r["provider"] == provider)

    def last(self, provider: str) -> dict:
        with self._lock:
            return [r for r in self.requests if r["provider"] == provider][-1]

    def _next_step(self, provider: str) -> str:
        with self._lock:
            steps = self._scripts[provider]
            return steps.pop(0) if steps else "ok"

    def _record(self, request: dict) -> None:
        with self._lock:
            self.requests.append(request)
        if self.verbose:
            print(f"[fake] {request['provider']:9} {request['step']:8} stream={request['stream']}", flush=True)


class _Handler(BaseHTTPRequestHandler):
    fake: FakeLLMServer

    def log_message(self, *args):  # sin logs por request
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        if self.path.endswith("/chat/completions"):
            provider = OPENAI
            messages = body.get("messages", [])
            system = next((m["content"] for m in messages if m["role"] == "system"), None)
            user = next((m["content"] for m in messages if m["role"] == "user"), None)
        elif self.path.endswith("/messages"):
            provider = ANTHROPIC
            system = body.get("system")
            user = body.get("messages", [{}])[0].get("content")
        else:
            self.send_error(404)
            return

        step = self.fake._next_step(provider)
        stream = bool(body.get("stream"))
        self.fake._record({"provider": provider, "step": step, "stream": stream, "system": system,
                           "user": user, "model": body.get("model"), "time": time.monotonic(),
                           "response_format": body.get("response_format")})
        model = body.get("model", "fake-model")
        try:
            if step == "ok":
                self._ok(provider, model, stream)
            elif step == "badjson":
                self._ok(provider, model, stream, text="esto no es JSON")
            elif step == "timeout":
                time.sleep(self.fake.hang_s)
                self._ok(provider, model, stream)
            elif step == "cut":
                self._cut(provider, model, stream)
            else:
                code, _, retry_after = step.partition(":")
                self._error(provider, int(code), retry_after)
        except (BrokenPipeError, ConnectionResetError):
            pass  # el cliente ya se fue (por ejemplo, después de un timeout)

    # -- respuestas -------------------------------------------------------------
    def _json(self, status: int, payload: dict, headers: dict | None = None) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def _sse(self, events: list[bytes]) -> None:
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("connection", "close")
        self.end_headers()
        for event in events:
            self.wfile.write(event)
            self.wfile.flush()
        self.close_connection = True

    def _error(self, provider: str, code: int, retry_after: str) -> None:
        headers = {"retry-after": retry_after} if retry_after else {}
        kind = {429: "rate_limit_error", 529: "overloaded_error"}.get(code, "api_error")
        if provider == OPENAI:
            payload = {"error": {"message": f"fake {code}", "type": kind, "code": None}}
        else:
            payload = {"type": "error", "error": {"type": kind, "message": f"fake {code}"}}
        self._json(code, payload, headers)

    def _ok(self, provider: str, model: str, stream: bool, text: str | None = None) -> None:
        parts = ["respuesta ", f"de {provider}"]
        # Sin streaming, complete() espera JSON.
        content = text if text is not None else json.dumps({"respuesta": f"de {provider}"})
        if provider == OPENAI:
            if stream:
                self._sse(_openai_events(model, parts, finished=True))
            else:
                self._json(200, {
                    "id": "chatcmpl-fake", "object": "chat.completion", "created": 0, "model": model,
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": content, "refusal": None}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                })
        elif stream:
            self._sse(_anthropic_events(model, parts, finished=True))
        else:
            self._json(200, {
                "id": "msg_fake", "type": "message", "role": "assistant", "model": model,
                "content": [{"type": "text", "text": content}],
                "stop_reason": "end_turn", "stop_sequence": None, "usage": _anthropic_usage(10, 2),
            })

    def _cut(self, provider: str, model: str, stream: bool) -> None:
        if not stream:
            self.close_connection = True  # cierra sin responder: error de red en el cliente
            return
        parts = ["respuesta "]
        events = (_openai_events(model, parts, finished=False) if provider == OPENAI
                  else _anthropic_events(model, parts, finished=False))
        self._sse(events)


def _sse_event(data: dict, named: bool) -> bytes:
    prefix = f"event: {data['type']}\n" if named else ""
    return f"{prefix}data: {json.dumps(data)}\n\n".encode()


def _openai_chunk(model, content=None, finish=None, usage=None, empty=False):
    choices = [] if empty else [{"index": 0, "delta": {"content": content}, "finish_reason": finish}]
    return {"type": "chunk", "id": "chatcmpl-fake", "object": "chat.completion.chunk", "created": 0,
            "model": model, "choices": choices, "usage": usage}


def _openai_events(model: str, parts: list[str], finished: bool) -> list[bytes]:
    events = [_sse_event(_openai_chunk(model, part), named=False) for part in parts]
    if finished:
        usage = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
        events += [_sse_event(_openai_chunk(model, finish="stop"), named=False),
                   _sse_event(_openai_chunk(model, usage=usage, empty=True), named=False),
                   b"data: [DONE]\n\n"]
    return events


def _anthropic_usage(i: int, o: int) -> dict:
    return {"input_tokens": i, "output_tokens": o, "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0}


def _anthropic_events(model: str, parts: list[str], finished: bool) -> list[bytes]:
    events = [
        {"type": "message_start", "message": {
            "id": "msg_fake", "type": "message", "role": "assistant", "model": model, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": _anthropic_usage(10, 1)}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    ]
    events += [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": part}}
               for part in parts]
    if finished:
        events += [{"type": "content_block_stop", "index": 0},
                   {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 2}},
                   {"type": "message_stop"}]
    return [_sse_event(e, named=True) for e in events]


def main() -> None:
    ap = argparse.ArgumentParser(description="APIs falsas de OpenAI y Anthropic para pruebas.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--anthropic", default="", help="guion separado por comas, p. ej. 429:5,ok")
    ap.add_argument("--openai", default="", help="guion separado por comas, p. ej. 500,500,500")
    ap.add_argument("--hang", type=float, default=5.0, help="segundos que tarda el paso 'timeout'")
    args = ap.parse_args()

    server = FakeLLMServer(port=args.port, hang_s=args.hang, verbose=True)
    for provider, raw in ((ANTHROPIC, args.anthropic), (OPENAI, args.openai)):
        server.script(provider, *[s.strip() for s in raw.split(",") if s.strip()])
    server.start()
    print(f"Servidor falso en {server.url}. Usalo con:\n"
          f"  ANTHROPIC_BASE_URL={server.url} ANTHROPIC_API_KEY=test \\\n"
          f"  OPENAI_BASE_URL={server.url}/v1 OPENAI_API_KEY=test \\\n"
          f"  python3 src/main.py \"hola\" --var prioridad=alta\nCtrl+C para terminar.", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
