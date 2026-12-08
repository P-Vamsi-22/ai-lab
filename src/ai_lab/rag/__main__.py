"""Ask the policy bot one question.

uv run python -m ai_lab.rag "How many leave days do I get?"              # v1 (Day 12)
uv run python -m ai_lab.rag --config v2 "How many leave days do I get?"  # v2 (Day 13)
"""

import argparse
import asyncio

from ai_lab.client import ClientError
from ai_lab.config import get_settings
from ai_lab.embeddings import build_embed_client, build_embedder
from ai_lab.llm import build_client
from ai_lab.rag.hybrid import CrossEncoderReranker
from ai_lab.rag.pipeline import RagPipeline
from ai_lab.rag.retrievers import CONFIGS, build_retriever


async def ask(question: str, config_name: str) -> None:
    settings = get_settings()
    config = CONFIGS[config_name]
    reranker = CrossEncoderReranker() if config.needs_reranker else None
    async with build_embed_client(settings) as eclient, build_client(settings) as llm:
        embedder = build_embedder(settings, eclient)
        try:
            retriever, report = await build_retriever(
                config, embedder, settings.chroma_path, reranker
            )
            print(
                f"config {config.name}: {config.chunker} chunks, {config.mode} | "
                f"{report.chunks} chunks ({report.embedded} embedded now, {report.cached} cached)"
            )
            pipe = RagPipeline(
                embedder,
                retriever.store,
                llm,
                settings.llm_model,
                top_k=settings.rag_top_k,
                min_score=settings.rag_min_score,
                retriever=retriever,
            )
            ans = await pipe.answer(question)
        finally:
            embedder.cache.close()
    print(f"retrieved (best vector score {ans.best_score:.3f}, {ans.retrieval_ms:.0f} ms):")
    for h in ans.hits:
        print(f"  {h.score:>8.3f}  {h.id:<26} {h.metadata.get('section', '')}")
    print(f"\nQ: {question}\nA: {ans.answer}")
    print(f"citations: {', '.join(ans.citations) or '-'}  ({ans.reason})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the policy bot")
    parser.add_argument("question", nargs="+")
    parser.add_argument("--config", default="v1", choices=list(CONFIGS))
    args = parser.parse_args()
    try:
        asyncio.run(ask(" ".join(args.question), args.config))
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None


if __name__ == "__main__":
    main()
