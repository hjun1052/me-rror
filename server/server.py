"""Me-rror local API server: TTS (edge/openai) + OpenRouter chat/models proxy.

Run: .venv/bin/python server/server.py   (listens on 127.0.0.1:8787)
"""
import base64
import os
import re
import time

import aiohttp
import edge_tts
from aiohttp import web

HOST, PORT = "127.0.0.1", 8787
OR_BASE = "https://openrouter.ai/api/v1"
MAX_TEXT = 600
EDGE_DEFAULT = "ko-KR-SunHiNeural"
OPENAI_VOICES = {"alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse"}
VOICE_RE = re.compile(r"^[a-z]{2,3}-[A-Z]{2,4}-[A-Za-z]+Neural$")
OR_HEADERS = {"HTTP-Referer": "http://localhost:5173", "X-Title": "Me-rror"}

_models_cache: dict = {"t": 0.0, "data": None}


def or_key(request: web.Request) -> str:
    return (request.headers.get("X-OpenRouter-Key") or "").strip() or os.environ.get("OPENROUTER_API_KEY", "")


def bad(msg: str, status: int = 400) -> web.Response:
    return web.json_response({"error": msg}, status=status)


async def health(_: web.Request) -> web.Response:
    return web.json_response({
        "openrouterKey": bool(os.environ.get("OPENROUTER_API_KEY")),
        "openaiKey": bool(os.environ.get("OPENAI_API_KEY")),
        "edge": True,
    })


async def tts(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        return bad("invalid json")
    text = str(body.get("text") or "").strip()
    engine = body.get("engine")
    voice = body.get("voice") or ""
    try:
        rate = float(body.get("rate") or 1.0)
    except (TypeError, ValueError):
        return bad("invalid rate")
    rate = min(2.0, max(0.5, rate))
    if not text:
        return bad("empty text")
    if len(text) > MAX_TEXT:
        return bad(f"text too long (max {MAX_TEXT})")

    if engine == "edge":
        voice = voice if VOICE_RE.match(voice) else EDGE_DEFAULT
        pct = round((rate - 1.0) * 100)
        comm = edge_tts.Communicate(text, voice, rate=f"{pct:+d}%", boundary="WordBoundary")
        audio, words = bytearray(), []
        try:
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    audio += chunk["data"]
                elif chunk["type"] == "WordBoundary":
                    # offsets are in 100ns ticks
                    words.append({"text": chunk["text"], "start": chunk["offset"] / 1e7, "dur": chunk["duration"] / 1e7})
        except Exception as e:  # network / service errors
            return bad(f"edge-tts failed: {e}", 502)
        if not audio:
            return bad("edge-tts returned no audio", 502)
        return web.json_response({"audio": base64.b64encode(audio).decode(), "mime": "audio/mpeg", "words": words})

    if engine == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            return bad("OPENAI_API_KEY not set on server", 503)
        voice = voice if voice in OPENAI_VOICES else "nova"
        payload = {
            "model": "gpt-4o-mini-tts", "voice": voice, "input": text, "response_format": "mp3", "speed": rate,
            "instructions": "Speak natural, warm, conversational Korean.",
        }
        async with aiohttp.ClientSession() as s:
            async with s.post("https://api.openai.com/v1/audio/speech", json=payload,
                              headers={"Authorization": f"Bearer {key}"}) as r:
                data = await r.read()
                if r.status != 200:
                    return bad(f"openai tts {r.status}: {data[:300].decode(errors='replace')}", 502)
        return web.json_response({"audio": base64.b64encode(data).decode(), "mime": "audio/mpeg", "words": []})

    return bad("engine must be 'edge' or 'openai'")


async def chat(request: web.Request) -> web.StreamResponse:
    key = or_key(request)
    if not key:
        return bad("no OpenRouter key", 401)
    body = await request.read()
    headers = {**OR_HEADERS, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=120)) as s:
        async with s.post(f"{OR_BASE}/chat/completions", data=body, headers=headers) as r:
            if r.status != 200:
                return web.Response(status=r.status, body=await r.read(),
                                    content_type=r.content_type or "application/json")
            resp = web.StreamResponse(headers={"Content-Type": r.headers.get("Content-Type", "text/event-stream"),
                                               "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
            await resp.prepare(request)
            try:
                async for chunk in r.content.iter_any():
                    await resp.write(chunk)
            except (ConnectionResetError, aiohttp.ClientConnectionResetError):
                pass  # client aborted
            return resp


async def models(request: web.Request) -> web.Response:
    if _models_cache["data"] is not None and time.time() - _models_cache["t"] < 600:
        return web.json_response(_models_cache["data"])
    headers = {**OR_HEADERS}
    if key := or_key(request):
        headers["Authorization"] = f"Bearer {key}"
    async with aiohttp.ClientSession() as s:
        async with s.get(f"{OR_BASE}/models", headers=headers) as r:
            if r.status != 200:
                return bad(f"openrouter models {r.status}", 502)
            raw = await r.json()
    data = [{"id": m["id"], "name": m.get("name", m["id"]), "context_length": m.get("context_length")}
            for m in raw.get("data", [])]
    _models_cache.update(t=time.time(), data=data)
    return web.json_response(data)


def make_app() -> web.Application:
    app = web.Application(client_max_size=1 << 20)
    app.router.add_get("/api/health", health)
    app.router.add_post("/api/tts", tts)
    app.router.add_post("/api/chat", chat)
    app.router.add_get("/api/models", models)
    return app


if __name__ == "__main__":
    web.run_app(make_app(), host=HOST, port=PORT, print=lambda *_: print(f"me-rror api on http://{HOST}:{PORT}", flush=True))
