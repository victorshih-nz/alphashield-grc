"""One-command launcher for AlphaShield GRC AI Agent MVP (single port 8000)."""

from __future__ import annotations

import argparse
import os
import threading
import time
import webbrowser

import uvicorn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch AlphaShield GRC AI Agent MVP (LangGraph + MCP + Hybrid/Rerank RAG)"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--llm",
        choices=("fake", "ollama", "openai_compatible"),
        default=os.environ.get("LLM_PROVIDER", "fake"),
        help="LLM provider backend (default: fake)",
    )
    parser.add_argument(
        "--ollama-model",
        default=os.environ.get("OLLAMA_MODEL", "qwen3:8b"),
        help="Ollama model name when --llm ollama (default: qwen3:8b)",
    )
    parser.add_argument(
        "--no-seed",
        action="store_true",
        help="Start with an empty database instead of auto-seeding synthetic FinTech corpus",
    )
    parser.add_argument(
        "--open",
        dest="open_browser",
        action="store_true",
        help="Automatically open the UI in your default browser",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["LLM_PROVIDER"] = args.llm
    os.environ["OLLAMA_MODEL"] = args.ollama_model

    from src.api import create_app
    from src.config import Settings

    cfg = Settings(llm_provider=args.llm, ollama_model=args.ollama_model)
    app = create_app(settings=cfg, auto_seed=not args.no_seed)
    counts = app.state.db.counts()

    url = f"http://{args.host}:{args.port}/"
    print("=" * 74)
    print("  AlphaShield GRC — AI Agent MVP (LangGraph + MCP + Hybrid/Rerank RAG)")
    print("=" * 74)
    print(f"  Audit Studio UI : {url}")
    print(f"  Swagger OpenAPI : {url}api/docs")
    print(f"  MCP JSON-RPC    : {url}mcp")
    print(f"  LLM Provider    : {cfg.llm_provider} ({cfg.effective_model})")
    print(f"  SQLite DB       : {cfg.sqlite_path}")
    print(
        f"  Indexed Corpus  : {counts['documents']} docs · "
        f"{counts['chunks']} chunks · {counts['controls']} controls"
    )
    print("  Press Ctrl+C to stop.")
    print("=" * 74)

    if args.open_browser:
        threading.Thread(
            target=lambda: (time.sleep(1.0), webbrowser.open(url)),
            daemon=True,
        ).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
