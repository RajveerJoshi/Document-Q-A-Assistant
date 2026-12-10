"""Golden-set evaluation for retrieval quality."""

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY", ""))

from openai import AsyncOpenAI
from app.config import get_settings
from app.rag.retriever import Retriever
from app.rag.vectorstore import VectorStore
from app.services.llm_client import LLMClient

GOLDEN_PATH = Path(__file__).parent / "golden_set.json"
RESULTS_PATH = Path(__file__).parent / "results.json"
KS = (3, 5)


def _is_hit(chunk, expected_doc: str, expected_pages: list[int]) -> bool:
    doc_match = chunk.doc_name == expected_doc or expected_doc in chunk.doc_name
    return doc_match and chunk.page in expected_pages


async def eval_mode(mode: str, items: list[dict], chroma_path: str) -> list[dict]:
    settings = get_settings()
    settings.retrieval_mode = mode

    llm = LLMClient(
        AsyncOpenAI(api_key=settings.openai_api_key, timeout=settings.llm_timeout_seconds),
        settings,
    )
    store = VectorStore(chroma_path)
    retriever = Retriever(store, llm, settings)

    rows = []
    for item in items:
        chunks = await retriever.retrieve(item["question"])
        per_k = {}
        for k in KS:
            top = chunks[:k]
            hit_rank = next(
                (i + 1 for i, c in enumerate(top)
                 if _is_hit(c, item["expected_doc"], item["expected_pages"])),
                None,
            )
            per_k[k] = {"hit": hit_rank is not None, "rank": hit_rank}
        rows.append({"question": item["question"], "per_k": per_k})
    return rows


def _metrics(rows: list[dict], k: int) -> tuple[float, float]:
    n = len(rows)
    recall = sum(1 for r in rows if r["per_k"][k]["hit"]) / n if n else 0.0
    mrr = sum(1.0 / r["per_k"][k]["rank"] for r in rows if r["per_k"][k]["rank"]) / n if n else 0.0
    return recall, mrr


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["vector", "hybrid", "all"], default="all")
    parser.add_argument("--chroma_path", default=get_settings().chroma_path)
    args = parser.parse_args()

    items = json.loads(GOLDEN_PATH.read_text())
    modes = ["vector", "hybrid"] if args.mode == "all" else [args.mode]

    table = []
    all_results = {}
    for mode in modes:
        rows = await eval_mode(mode, items, args.chroma_path)
        all_results[mode] = rows
        for k in KS:
            recall, mrr = _metrics(rows, k)
            table.append({"mode": mode, "k": k, "recall": recall, "mrr": mrr})

    print("\n| mode | k | Recall@k | MRR@k |")
    print("|---|---|---|---|")
    for r in table:
        print(f"| {r['mode']} | {r['k']} | {r['recall']:.3f} | {r['mrr']:.3f} |")

    RESULTS_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "n_questions": len(items),
                "metrics": table,
                "per_question": all_results,
            },
            indent=2,
        )
    )
    print(f"\nSaved -> {RESULTS_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
