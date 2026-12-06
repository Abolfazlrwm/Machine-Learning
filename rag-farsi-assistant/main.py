"""Command line interface for the Persian RAG assistant.

Examples:
    python main.py build
    python main.py ask "بیش‌برازش چیست؟"
    python main.py ask "بیش‌برازش چیست؟" --mode sparse
    python main.py chat
    python main.py info
    python main.py build --if-stale       # no-op when the index matches the config
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import RAGConfig  # noqa: E402
from src.llm import create_provider  # noqa: E402
from src.pipeline import RAGPipeline  # noqa: E402


def make_config(args: argparse.Namespace) -> RAGConfig:
    """RAG_* environment variables, then explicit CLI flags on top.

    The CLI used to start from ``RAGConfig()`` and ignore the environment the
    README and ``.env.example`` document — the API and the CLI disagreed.
    """
    config = RAGConfig.from_env()
    if args.backend:
        config.embedding_backend = args.backend
    if args.provider:
        config.provider = args.provider
    if args.top_k is not None:
        config.top_k = args.top_k
    if getattr(args, "mode", None):
        config.retrieval_mode = args.mode
    if getattr(args, "reranker", None):
        config.reranker = args.reranker
    return config.validate()


def make_pipeline(args: argparse.Namespace, with_llm: bool = True) -> RAGPipeline:
    """Build the pipeline; an LLM provider only when the command generates.

    ``build`` and ``info`` never call the LLM, so they no longer fail when,
    e.g., the OpenAI provider is selected without an API key.
    """
    config = make_config(args)
    llm = None
    if with_llm and not args.no_llm:
        llm = create_provider(config)
        print(f"[llm] provider={llm.name}")
    return RAGPipeline(config, llm=llm)


def cmd_build(args: argparse.Namespace) -> None:
    pipeline = make_pipeline(args, with_llm=False)
    status, reason = pipeline.index_status()
    if args.if_stale and status == "ok":
        print(f"[index] up to date at {pipeline.config.index_dir} — nothing to do")
        return
    if status == "stale":
        print(f"[index] rebuilding: {reason}")
    stats = pipeline.build_index()
    print(f"[index] documents={stats['documents']} chunks={stats['chunks']}")
    print(f"[index] saved to {pipeline.config.index_dir}")


def cmd_ask(args: argparse.Namespace) -> None:
    pipeline = make_pipeline(args)
    pipeline.ensure_index()
    result = pipeline.answer(args.question)
    print(f"\nQ: {result.question}\n")
    print(f"A: {result.answer}\n")
    print("Sources:")
    for i, src in enumerate(result.sources, start=1):
        print(f"  [{i}] {src.title} (score={src.score}) :: {src.snippet[:80]}…")


def cmd_chat(args: argparse.Namespace) -> None:
    pipeline = make_pipeline(args)
    pipeline.ensure_index()
    print("دستیار فارسی RAG — برای خروج exit یا quit را بنویس.\n")
    while True:
        try:
            question = input("سؤال: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nخداحافظ!")
            break
        if question.lower() in {"exit", "quit", "خروج"}:
            print("خداحافظ!")
            break
        if not question:
            continue
        try:
            result = pipeline.answer(question)
        except Exception as exc:  # noqa: BLE001 - keep the chat loop alive
            print(f"\n[خطا] پاسخ تولید نشد: {exc}\n")
            continue
        print(f"\n{result.answer}\n")
        print("منابع: " + ", ".join(f"{s.title} ({s.score})" for s in result.sources) + "\n")


def cmd_info(args: argparse.Namespace) -> None:
    pipeline = make_pipeline(args, with_llm=False)
    status, reason = pipeline.index_status()
    if status == "missing":
        print("هیچ ایندکس ذخیره‌شده‌ای نیست؛ اول `python main.py build` را اجرا کن.")
        return
    if status == "stale":
        print(f"ایندکس ذخیره‌شده کهنه است ({reason})؛ `python main.py build` را اجرا کن.")
        return
    pipeline.load_index()
    print(pipeline.dump_stats())


def main() -> None:
    parser = argparse.ArgumentParser(description="Persian RAG assistant CLI")
    parser.add_argument("--provider", choices=["ollama", "openai"], default=None)
    parser.add_argument("--backend", choices=["sentence-transformers", "fake"], default=None)
    parser.add_argument("--top-k", type=int, default=None,
                        help="chunks to retrieve (default: RAG_TOP_K or the config default)")
    parser.add_argument("--mode", choices=["dense", "sparse", "hybrid"], default=None,
                        help="retrieval mode: dense embeddings, BM25, or RRF hybrid (default from config = hybrid)")
    parser.add_argument("--reranker", choices=["none", "noop", "lexical", "cross-encoder"],
                        default=None,
                        help="optional re-ranking: lexical (offline) or cross-encoder "
                             "(needs sentence-transformers)")
    parser.add_argument("--no-llm", action="store_true",
                        help="retrieval only, skip answer generation")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="build and save the vector index")
    build.add_argument("--if-stale", action="store_true",
                       help="skip the rebuild when the stored index is up to date")
    build.set_defaults(func=cmd_build)
    ask = sub.add_parser("ask", help="answer a single question")
    ask.add_argument("question")
    ask.set_defaults(func=cmd_ask)
    sub.add_parser("chat", help="interactive chat loop").set_defaults(func=cmd_chat)
    sub.add_parser("info", help="show index stats").set_defaults(func=cmd_info)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
