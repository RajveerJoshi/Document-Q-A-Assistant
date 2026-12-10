"""POST /ask: SSE streaming endpoint."""

import json
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from app.deps import PipelineDep
from app.guardrails.injection import detect_injection
from app.schemas.ask import AskRequest

router = APIRouter(tags=["ask"])


@router.post("/ask")
async def ask(body: AskRequest, pipeline: PipelineDep) -> StreamingResponse:
    reason = detect_injection(body.question)
    if reason:
        raise HTTPException(
            status_code=400,
            detail=f"Request rejected: possible prompt injection ({reason!r})",
        )

    async def event_stream():
        async for evt in pipeline.answer(body.question):
            yield f"event: {evt['event']}\ndata: {json.dumps(evt['data'])}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
