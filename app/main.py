from functools import lru_cache
from pathlib import Path
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from redis.exceptions import RedisError

from app.chunking import ChunkStrategy, chunk_text, extract_text
from app.config import settings
from app.db import BookingRow, Database, DocumentRow
from app.llm import GeminiService
from app.memory import RedisChatMemory
from app.vector_store import PineconeStore


class DocumentOut(BaseModel):
    id: int
    filename: str
    file_type: str
    strategy: str
    chunk_count: int
    created_at: str


class IngestResponse(BaseModel):
    document: DocumentOut
    chunks_stored: int


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    query: str = Field(..., min_length=1)


class BookingOut(BaseModel):
    id: int
    session_id: str
    name: str
    email: str
    date: str
    time: str
    created_at: str


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    sources: list[str]
    booking: BookingOut | None = None


@lru_cache
def get_db() -> Database:
    return Database(settings.db_path)


@lru_cache
def get_vector_store() -> PineconeStore:
    return PineconeStore(
        api_key=settings.pinecone_api_key,
        index_name=settings.pinecone_index,
        cloud=settings.pinecone_cloud,
        region=settings.pinecone_region,
    )


@lru_cache
def get_memory() -> RedisChatMemory:
    return RedisChatMemory(settings.redis_url)


@lru_cache
def get_llm() -> GeminiService:
    return GeminiService(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        embedding_model=settings.embedding_model,
    )


app = FastAPI(title="Palm Mind RAG & Booking API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/documents/ingest", response_model=IngestResponse)
async def ingest_document(
    file: UploadFile = File(...),
    strategy: ChunkStrategy = Form("fixed"),
    db: Database = Depends(get_db),
    store: PineconeStore = Depends(get_vector_store),
    llm: GeminiService = Depends(get_llm),
) -> IngestResponse:
    filename = file.filename or ""
    ext = Path(filename).suffix.lower()
    if ext not in {".pdf", ".txt"}:
        raise HTTPException(status_code=400, detail="Only .pdf and .txt files are allowed.")

    raw = await file.read()
    try:
        text = extract_text(filename, raw)
        chunks = chunk_text(text, strategy=strategy)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read file: {exc}") from exc

    if not chunks:
        raise HTTPException(status_code=400, detail="No readable text found in file.")

    try:
        vectors = llm.embed_texts(chunks)
        doc: DocumentRow = db.save_document(
            filename=filename,
            file_type=ext.lstrip("."),
            strategy=strategy,
            chunk_count=len(chunks),
        )
        store.upsert_chunks(document_id=doc["id"], filename=filename, chunks=chunks, vectors=vectors)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return IngestResponse(document=DocumentOut(**doc), chunks_stored=len(chunks))


@app.post("/api/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    db: Database = Depends(get_db),
    store: PineconeStore = Depends(get_vector_store),
    memory: RedisChatMemory = Depends(get_memory),
    llm: GeminiService = Depends(get_llm),
) -> ChatResponse:
    try:
        history = memory.get_history(payload.session_id)
    except RedisError as exc:
        raise HTTPException(status_code=503, detail=f"Redis unavailable: {exc}") from exc

    try:
        query_vector = llm.embed_texts([payload.query])[0]
        hits = store.search(query_vector=query_vector, limit=4)
        contexts = [h["text"] for h in hits]
        sources = list(dict.fromkeys(h["filename"] for h in hits if h["filename"]))

        def _save_booking(name: str, email: str, date: str, time: str) -> BookingRow:
            return db.save_booking(payload.session_id, name, email, date, time)

        reply, booked = llm.answer_with_rag(
            query=payload.query,
            context_chunks=contexts,
            history=history,
            save_booking=_save_booking,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    try:
        memory.append_turn(payload.session_id, payload.query, reply)
    except RedisError as exc:
        raise HTTPException(status_code=503, detail=f"Redis unavailable: {exc}") from exc

    return ChatResponse(
        session_id=payload.session_id,
        reply=reply,
        sources=sources,
        booking=BookingOut(**booked) if booked else None,
    )


@app.get("/api/documents", response_model=list[DocumentOut])
def list_documents(db: Database = Depends(get_db)) -> list[DocumentOut]:
    return [DocumentOut(**row) for row in db.list_documents()]


@app.get("/api/bookings", response_model=list[BookingOut])
def list_bookings(db: Database = Depends(get_db)) -> list[BookingOut]:
    return [BookingOut(**row) for row in db.list_bookings()]
