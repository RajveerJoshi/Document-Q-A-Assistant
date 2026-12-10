"""ChromaDB persistence wrapper."""

from __future__ import annotations
import chromadb
from app.rag.chunking import Chunk


class VectorStore:
    COLLECTION = "documents"

    def __init__(self, path: str) -> None:
        self._client = chromadb.PersistentClient(path=path)
        self._col = self._client.get_or_create_collection(
            self.COLLECTION, metadata={"hnsw:space": "cosine"}
        )
        self.revision = 0

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        self._col.add(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "doc_name": c.doc_name,
                    "doc_id": c.doc_id,
                    "page": c.page,
                    "chunk_id": c.chunk_id,
                }
                for c in chunks
            ],
        )
        self.revision += 1

    def delete_by_doc_id(self, doc_id: str) -> None:
        if self._col.count() == 0:
            return
        self._col.delete(where={"doc_id": doc_id})
        self.revision += 1

    def search(
        self, query_vec: list[float], k: int, where: dict | None = None
    ) -> list[dict]:
        res = self._col.query(
            query_embeddings=[query_vec],
            n_results=k,
            where=where,
        )
        out: list[dict] = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            out.append(
                {
                    "text": doc,
                    "metadata": meta,
                    "score": round(1.0 - float(dist), 4),
                }
            )
        return out

    def get_all(self) -> dict:
        res = self._col.get(include=["documents", "metadatas"])
        return {
            "ids": res["ids"],
            "documents": res["documents"],
            "metadatas": res["metadatas"],
        }
