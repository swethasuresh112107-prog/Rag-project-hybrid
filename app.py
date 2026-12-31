import json
import logging
import os
import re
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Request, Security, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

load_dotenv()  # must run before importing code that reads the Gemini key

from answer import answer as answer_question
from answer import answer_stream
from ingest import chunk_file
from retrieval import Retriever

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag-api")

APP_API_KEY = os.getenv("APP_API_KEY")
if not APP_API_KEY:
    raise RuntimeError("APP_API_KEY is not set. Add it to your .env file.")

INDEX_FILE = Path(__file__).with_name("index.html")
UPLOAD_DIR = Path("data/uploads")
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ALLOWED_EXTENSIONS = {".md", ".txt", ".pdf"}
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the Retriever once at startup so every request is fast."""
    state["retriever"] = Retriever()
    yield
    state.clear()


limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="Hybrid RAG API", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
llm_limit = limiter.shared_limit("5/minute", scope="llm")  # /ask and chat share it


@app.exception_handler(RequestValidationError)
def invalid_input(request: Request, exc: RequestValidationError):
    problems = "; ".join(
        f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}"
        for e in exc.errors()
    )
    return JSONResponse(status_code=422, content={"detail": problems})


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Security(api_key_header)) -> None:
    if not key or not secrets.compare_digest(key.encode(), APP_API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(
        min_length=3, max_length=500, examples=["How do I declare a path parameter?"]
    )


class Message(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(AskRequest):
    history: list[Message] = Field(default_factory=list, max_length=50)


class AskResponse(BaseModel):
    answer: str
    sources: list


@app.get("/")
def root():
    if INDEX_FILE.is_file():
        return FileResponse(INDEX_FILE)
    return {"message": "Hybrid RAG API. See /docs."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(require_api_key)])
@llm_limit
def ask(request: Request, body: AskRequest):  # slowapi needs `request`
    try:
        result = answer_question(body.question, retriever=state.get("retriever"))
        return AskResponse(answer=result["answer"], sources=result["sources"])
    except Exception:
        logger.exception("Failed to answer question")
        raise HTTPException(
            status_code=502, detail="Could not generate an answer. Try again later."
        )


@app.post("/chat/stream", dependencies=[Depends(require_api_key)])
@llm_limit
def chat_stream(request: Request, body: ChatRequest):
    error = "Could not generate an answer. Try again later."
    history = [m.model_dump() for m in body.history[-6:]]

    try:
        events = answer_stream(
            body.question,
            history=history,
            retriever=state.get("retriever"),
        )
    except Exception:
        logger.exception("Retrieval failed")
        raise HTTPException(status_code=502, detail=error)

    def lines():  # one JSON object per line
        try:
            for event in events:
                yield json.dumps(event) + "\n"
        except Exception:
            logger.exception("Streaming failed")
            yield json.dumps({"type": "error", "detail": error}) + "\n"

    return StreamingResponse(
        lines(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _safe_upload_path(filename: str | None) -> Path:
    raw_name = Path(filename or "").name
    ext = Path(raw_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400, detail="Only .md, .txt, and .pdf files are supported."
        )
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(raw_name).stem).strip("._") or "upload"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOAD_DIR / f"{stem}{ext}"
    if dest.exists():
        dest = UPLOAD_DIR / f"{stem}_{secrets.token_hex(4)}{ext}"
    return dest


@app.post("/upload", dependencies=[Depends(require_api_key)])
async def upload(file: UploadFile = File(...)):
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 5 MB).")
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    dest = _safe_upload_path(file.filename)
    dest.write_bytes(data)

    try:
        chunks = chunk_file(dest, rel=f"uploads/{dest.name}")
    except Exception:
        dest.unlink(missing_ok=True)
        logger.exception("Failed to parse uploaded file")
        raise HTTPException(status_code=400, detail="Could not read the uploaded file.")

    if not chunks:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="No extractable text found in file.")

    retriever = state.get("retriever")
    if retriever is None:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail="Retriever is not ready.")

    added = retriever.add_chunks(chunks)
    return {"filename": dest.name, "chunks": added}