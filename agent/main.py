"""Server entry point.

    .venv\\Scripts\\python.exe -m agent.main            # then open http://127.0.0.1:8000
"""
from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from agent.audio.asr import WhisperEngine
from agent.core.config import Settings
from agent.core.logging_setup import setup_logging
from agent.llm.groq_llm import GroqLLM
from agent.session import Services, SessionManager
from agent.transport.ws_server import handle_websocket
from agent.tts.kokoro_engine import KokoroEngine
from agent.vision.describer import GeminiVision
from agent.vision.local_captioner import LocalVLM

ROOT = Path(__file__).resolve().parents[1]
CLIENT_DIR = ROOT / "client"

load_dotenv(ROOT / ".env")
setup_logging("agent")
logger = logging.getLogger("agent.main")


def _load_optional(name: str, factory):
    """Optional services degrade gracefully: the agent still runs (with reduced capability) without them."""
    try:
        return factory()
    except Exception as exc:  # noqa: BLE001
        logger.error("%s unavailable: %r", name, exc, exc_info=True)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.from_env()
    settings.log_summary()
    logger.info("Loading shared models...")
    services = Services(settings=settings, whisper=WhisperEngine(settings))
    services.tts = _load_optional("Kokoro TTS", lambda: KokoroEngine(settings))
    if settings.vision_local_captioner:
        services.local_vlm = _load_optional("Local VLM", lambda: LocalVLM(settings))
    warmups = []
    if settings.vision_describer == "gemini" and os.getenv("GEMINI_API_KEY"):
        services.gemini = GeminiVision(os.environ["GEMINI_API_KEY"], settings)
        warmups.append(services.gemini.warm_up())
    else:
        logger.warning("Gemini describer disabled (vision_describer=%s, key set=%s)", settings.vision_describer,
                       bool(os.getenv("GEMINI_API_KEY")))
    if os.getenv("GROQ_API_KEY"):
        services.llm = GroqLLM(os.environ["GROQ_API_KEY"], settings)
        warmups.append(services.llm.warm_up())
    else:
        logger.error("GROQ_API_KEY not set: the agent cannot answer")
    app.state.warmups = asyncio.gather(*warmups)  # network warm-ups don't block startup
    app.state.settings = settings
    app.state.manager = SessionManager(services)
    logger.info("Server ready on http://%s:%d (tts=%s, local_vlm=%s, gemini=%s, llm=%s)", settings.host,
                settings.port, bool(services.tts), bool(services.local_vlm), bool(services.gemini),
                bool(services.llm))
    try:
        yield
    finally:
        logger.info("Shutting down: closing sessions")
        await app.state.manager.close_all()
        services.whisper.close()
        if services.tts:
            services.tts.close()
        if services.local_vlm:
            services.local_vlm.close()
        if services.llm:
            await services.llm.close()


app = FastAPI(title="Realtime Multimodal Voice Agent", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=CLIENT_DIR), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(CLIENT_DIR / "index.html")


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok"})


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await handle_websocket(ws, app.state.manager)


def main() -> None:
    settings = Settings.from_env()
    # log_config=None: uvicorn's loggers propagate to our root handlers (same format + file).
    uvicorn.run(app, host=settings.host, port=settings.port, log_config=None, ws_max_size=4 * 1024 * 1024)


if __name__ == "__main__":
    main()
