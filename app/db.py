import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, TypedDict, cast


class DocumentRow(TypedDict):
    id: int
    filename: str
    file_type: str
    strategy: str
    chunk_count: int
    created_at: str


class BookingRow(TypedDict):
    id: int
    session_id: str
    name: str
    email: str
    date: str
    time: str
    created_at: str


class Database:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_tables()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_tables(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bookings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    date TEXT NOT NULL,
                    time TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def save_document(
        self, filename: str, file_type: str, strategy: str, chunk_count: int
    ) -> DocumentRow:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO documents (filename, file_type, strategy, chunk_count, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (filename, file_type, strategy, chunk_count, created_at),
            )
            doc_id = cur.lastrowid or 0
        return {
            "id": doc_id,
            "filename": filename,
            "file_type": file_type,
            "strategy": strategy,
            "chunk_count": chunk_count,
            "created_at": created_at,
        }

    def list_documents(self) -> list[DocumentRow]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY id DESC").fetchall()
        return cast(list[DocumentRow], [dict(r) for r in rows])

    def save_booking(
        self, session_id: str, name: str, email: str, date: str, time: str
    ) -> BookingRow:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO bookings (session_id, name, email, date, time, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, name, email, date, time, created_at),
            )
            booking_id = cur.lastrowid or 0
        return {
            "id": booking_id,
            "session_id": session_id,
            "name": name,
            "email": email,
            "date": date,
            "time": time,
            "created_at": created_at,
        }

    def list_bookings(self) -> list[BookingRow]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM bookings ORDER BY id DESC").fetchall()
        return cast(list[BookingRow], [dict(r) for r in rows])
