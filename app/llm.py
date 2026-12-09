import json
from typing import Any, Callable
from google import genai
from pydantic import BaseModel, EmailStr, ValidationError
from app.db import BookingRow
from app.memory import ChatMessage


class BookingPayload(BaseModel):
    name: str
    email: EmailStr
    date: str
    time: str


BOOKING_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "book_interview",
    "description": "Book an interview once name, email, date, and time are all provided by the user.",
    "parameters": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Candidate full name"},
            "email": {"type": "string", "description": "Candidate email address"},
            "date": {"type": "string", "description": "Preferred interview date (e.g. 2026-12-15)"},
            "time": {"type": "string", "description": "Preferred interview time (e.g. 14:30)"},
        },
        "required": ["name", "email", "date", "time"],
    },
}

SYSTEM_INSTRUCTION = (
    "You are a helpful assistant answering questions from the provided document context "
    "and helping candidates book interviews. "
    "Use the retrieved context to answer document questions accurately; if the answer is not "
    "in the context, say you do not have that information. "
    "If the user wants to book an interview, collect their name, email, date, and time. "
    "Ask for any missing details across turns, and only call book_interview when all four are known."
)


class GeminiService:
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        embedding_model: str = "gemini-embedding-001",
    ) -> None:
        self.client = genai.Client(api_key=api_key) if api_key else None
        self.model = model
        self.embedding_model = embedding_model

    def _require_client(self) -> genai.Client:
        if self.client is None:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        return self.client

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        client = self._require_client()
        vectors: list[list[float]] = []
        for i in range(0, len(texts), 100):
            batch = texts[i : i + 100]
            response = client.models.embed_content(model=self.embedding_model, contents=batch)
            for emb in response.embeddings or []:
                vectors.append(list(emb.values or []))
        return vectors

    def answer_with_rag(
        self,
        query: str,
        context_chunks: list[str],
        history: list[ChatMessage],
        save_booking: Callable[[str, str, str, str], BookingRow],
    ) -> tuple[str, BookingRow | None]:
        client = self._require_client()
        history_block = "\n".join(f"{m['role']}: {m['content']}" for m in history) or "None"
        context_block = "\n---\n".join(context_chunks) if context_chunks else "No relevant chunks found."

        prompt = (
            f"Conversation history:\n{history_block}\n\n"
            f"Retrieved document context:\n{context_block}\n\n"
            f"Current user message:\n{query}"
        )

        kwargs: dict[str, Any] = {}
        if self.model.startswith("gemini-4"):
            kwargs["generation_config"] = {"thinking_level": "low"}

        interaction = client.interactions.create(
            model=self.model,
            system_instruction=SYSTEM_INSTRUCTION,
            input=prompt,
            tools=[BOOKING_TOOL],
            **kwargs,
        )

        booked: BookingRow | None = None
        for step in interaction.steps or []:
            if step.type == "function_call" and step.name == "book_interview":
                args = dict(step.arguments or {})
                try:
                    valid = BookingPayload(**args)
                    booked = save_booking(valid.name, str(valid.email), valid.date, valid.time)
                    result_payload = json.dumps({"status": "confirmed", "booking": booked})
                except ValidationError as exc:
                    result_payload = json.dumps({"status": "error", "detail": str(exc)})

                interaction = client.interactions.create(
                    model=self.model,
                    system_instruction=SYSTEM_INSTRUCTION,
                    previous_interaction_id=interaction.id,
                    tools=[BOOKING_TOOL],
                    input=[
                        {
                            "type": "function_result",
                            "name": step.name,
                            "call_id": step.id,
                            "result": result_payload,
                        }
                    ],
                    **kwargs,
                )
                break

        reply = interaction.output_text or "Done."
        return reply, booked
