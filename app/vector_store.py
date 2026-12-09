from typing import Any, TypedDict
import uuid
from pinecone import Pinecone, ServerlessSpec


class SearchHit(TypedDict):
    text: str
    filename: str
    document_id: int
    score: float


class PineconeStore:
    def __init__(
        self,
        api_key: str,
        index_name: str,
        cloud: str = "aws",
        region: str = "us-east-1",
    ) -> None:
        self.client = Pinecone(api_key=api_key) if api_key else None
        self.index_name = index_name
        self.cloud = cloud
        self.region = region
        self._index: Any = None

    def _require_client(self) -> Pinecone:
        if self.client is None:
            raise RuntimeError("PINECONE_API_KEY is not configured.")
        return self.client

    def _get_index(self, dimension: int | None = None) -> Any:
        if self._index is not None:
            return self._index
        pc = self._require_client()
        if not pc.has_index(self.index_name):
            if dimension is None:
                return None
            pc.create_index(
                name=self.index_name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=self.cloud, region=self.region),
            )
        self._index = pc.Index(self.index_name)
        return self._index

    def upsert_chunks(
        self,
        document_id: int,
        filename: str,
        chunks: list[str],
        vectors: list[list[float]],
    ) -> None:
        if not chunks or not vectors:
            return
        index = self._get_index(dimension=len(vectors[0]))
        records = [
            {
                "id": str(uuid.uuid4()),
                "values": vector,
                "metadata": {
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": idx,
                    "text": chunk,
                },
            }
            for idx, (chunk, vector) in enumerate(zip(chunks, vectors))
        ]
        for i in range(0, len(records), 100):
            index.upsert(vectors=records[i : i + 100])

    def search(self, query_vector: list[float], limit: int = 4) -> list[SearchHit]:
        index = self._get_index()
        if index is None:
            return []
        result = index.query(vector=query_vector, top_k=limit, include_metadata=True)
        hits: list[SearchHit] = []
        for match in result.get("matches", []):
            metadata = match.get("metadata") or {}
            hits.append(
                {
                    "text": str(metadata.get("text", "")),
                    "filename": str(metadata.get("filename", "")),
                    "document_id": int(metadata.get("document_id", 0)),
                    "score": float(match.get("score", 0.0)),
                }
            )
        return hits
