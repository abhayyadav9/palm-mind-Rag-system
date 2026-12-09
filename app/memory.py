import json
from typing import Literal, TypedDict
import redis


class ChatMessage(TypedDict):
    role: Literal["user", "assistant"]
    content: str


class RedisChatMemory:
    def __init__(self, redis_url: str, max_messages: int = 20, ttl_seconds: int = 86400) -> None:
        self.client: redis.Redis[str] = redis.Redis.from_url(
            redis_url, decode_responses=True, protocol=2
        )
        self.max_messages = max_messages
        self.ttl_seconds = ttl_seconds

    def _key(self, session_id: str) -> str:
        return f"chat:{session_id}"

    def get_history(self, session_id: str) -> list[ChatMessage]:
        raw = self.client.get(self._key(session_id))
        if not raw:
            return []
        data: list[ChatMessage] = json.loads(raw)
        return data

    def append_turn(self, session_id: str, user_text: str, assistant_text: str) -> None:
        history = self.get_history(session_id)
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": assistant_text})
        history = history[-self.max_messages :]
        self.client.set(self._key(session_id), json.dumps(history), ex=self.ttl_seconds)
