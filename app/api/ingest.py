"""POST /ingest: upload a PDF, parse -> chunk -> embed -> store."""

from __future__ import annotations
import hashlib
from fastapi import APIRouter, File, HTTPException, UploadFile
from app.deps import LLMClientDep, SettingsDep, VectorStoreDep
from app.rag.chunking import chunk_pages
from app.rag.embeddings import embed_texts
from app.rag.parser import parse_pdf
from app.schemas.ingest import IngestResponse

router = APIRouter(tags=["ingest"])
_PDF_TYPES = {"application/pdf", "application/x-pdf", "application/octet-stream", ""}


@router.post("/ingest", response_model=IngestResponse)
async def ingest(
    file: UploadFile = File(...),
    llm: LLMClientDep = None,
    store: VectorStoreDep = None,
    settings: SettingsDep = None,
) -> IngestResponse:
    name = file.filename or "upload.pdf"
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are accepted")
    if file.content_type and file.content_type not in _PDF_TYPES:
        raise HTTPException(status_code=400, detail="Content-Type must be application/pdf")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.max_upload_mb}MB")

    doc_id = hashlib.sha256(data).hexdigest()
    pages = parse_pdf(data)
    if not pages:
        raise HTTPException(status_code=400, detail="No extractable text found in PDF")

    chunks = chunk_pages(
        pages,
        doc_name=name,
        doc_id=doc_id,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    vectors = await embed_texts(llm, [c.text for c in chunks], settings.embed_batch_size)

    store.delete_by_doc_id(doc_id)
    store.add_chunks(chunks, vectors)

    return IngestResponse(
        doc_id=doc_id,
        doc_name=name,
        chunk_count=len(chunks),
        pages=len(pages),
    )
