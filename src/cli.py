"""User-facing command line for RootCause: ``python -m src.cli``.

The developer input comes from ``--log-file``, ``--query`` or stdin (paste, then Ctrl-D).
The diagnosis is printed as a readable report, or as the raw ``DiagnosisOutput`` with ``--json``.

stdout carries only the result; progress and errors go to stderr.

Exit codes: 0 a result was produced (``INSUFFICIENT_EVIDENCE`` included), 1 the run failed,
2 bad arguments, unreadable input or missing setup, 130 interrupted.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import shutil
import sys
import textwrap
from pathlib import Path
from typing import Any

from src.agent import DEFAULT_TRACE_DIR, MAX_ITERATIONS, PROJECT_ROOT, LLMConfigError, diagnose
from src.prompts import PROMPT_STRATEGIES
from src.schemas import INSUFFICIENT_EVIDENCE, DiagnosisOutput

logger = logging.getLogger("src.cli")

MODEL_TIERS = ("commercial", "base_slm", "finetuned_slm")
INGEST_COMMAND = "python -m src.ingest --dir data/runbooks --mode both"

EXIT_OK, EXIT_FAILED, EXIT_SETUP, EXIT_INTERRUPTED = 0, 1, 2, 130

_CITATION_TAG_RE = re.compile(r"\s*\[(?:RAG|MCP):[^\]]*\]")
# Terminal control characters (ANSI escapes and the like). The text comes from a model that read
# an untrusted log, so it must not be able to drive the terminal.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


class CLIError(Exception):
    """A problem to report to the user as one message, without a traceback."""

    def __init__(self, message: str, exit_code: int = EXIT_SETUP) -> None:
        super().__init__(message)
        self.exit_code = exit_code


# ---------------------------------------------------------------------------
# Arguments and input
# ---------------------------------------------------------------------------


def _positive_int(value: str) -> int:
    if not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number of at least 1, not {value!r}")
    return int(value)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Diagnose a backend error log or symptom. Every claim is cited from a runbook or a tool.",
        epilog=(
            "examples:\n"
            "  python -m src.cli --log-file path/to/error.log\n"
            '  python -m src.cli --query "OrderService returns SQLSTATE 53300 at peak" --model base_slm\n'
            "  python -m src.cli --json < error.log\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--log-file", type=Path, help="read the error log from this file")
    source.add_argument("--query", help="describe the symptom or paste the error as one argument")
    parser.add_argument(
        "--model",
        choices=list(MODEL_TIERS),
        default="commercial",
        help="commercial (API, needs a key), base_slm or finetuned_slm (local Qwen). Default: commercial",
    )
    parser.add_argument(
        "--prompt-strategy",
        choices=list(PROMPT_STRATEGIES),
        help="default: zero_shot for finetuned_slm, few_shot_strict_json otherwise",
    )
    parser.add_argument(
        "--max-iterations",
        type=_positive_int,
        default=MAX_ITERATIONS,
        help=f"model turns allowed, the last one being the final answer (default: {MAX_ITERATIONS})",
    )
    parser.add_argument("--base-url", help="OpenAI-compatible endpoint of the model server")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument("--trace-dir", default=str(DEFAULT_TRACE_DIR), help="where to write the session trace")
    parser.add_argument("--no-trace", action="store_true", help="do not write a session trace")
    parser.add_argument("-v", "--verbose", action="store_true", help="show the agent's logs and tracebacks")
    return parser


def read_input(args: argparse.Namespace) -> str:
    if args.query is not None:
        text = args.query
    elif args.log_file is not None:
        try:
            text = args.log_file.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise CLIError(f"cannot read {args.log_file}: {exc.strerror or exc}") from exc
    else:
        if sys.stdin.isatty():
            print(
                "Paste the error log or describe the symptom, then press Ctrl-D on an empty line "
                "(Ctrl-Z, Enter on Windows):",
                file=sys.stderr,
            )
        text = sys.stdin.read()
    if not text.strip():
        raise CLIError("the input is empty: pass --log-file, --query, or paste text on stdin")
    return text


# ---------------------------------------------------------------------------
# Running the pipeline
# ---------------------------------------------------------------------------


def load_retriever() -> Any:
    """Open the knowledge base before any model call, so a missing index fails fast and clearly."""
    from src.ingest import CHROMA_PERSIST_DIR
    from src.retriever import RetrieverError, get_retriever

    hint = f"Build the index with:\n  {INGEST_COMMAND}"
    try:
        retriever = get_retriever("header", chroma_dir=PROJECT_ROOT / CHROMA_PERSIST_DIR)
        count = retriever.collection.count()
    except RetrieverError as exc:
        reason = str(exc).split("; run `")[0]  # drop the retriever's own hint: ours follows
        raise CLIError(f"the knowledge base is not ready: {reason}.\n{hint}") from exc
    except Exception as exc:  # a damaged or incompatible ChromaDB directory
        raise CLIError(f"cannot open the knowledge base ({type(exc).__name__}: {exc})\n{hint}") from exc
    if count == 0:
        raise CLIError(f"the knowledge base is empty.\n{hint}")
    return retriever


def build_llm(args: argparse.Namespace) -> Any:
    from src.slm_client import build_llm_client

    try:
        return build_llm_client(args.model, base_url=args.base_url)
    except LLMConfigError as exc:
        raise CLIError(f"{exc}\nOr run a local model instead: --model base_slm") from exc


def describe_llm_error(exc: Exception, model_tier: str, llm: Any) -> str | None:
    """A readable message for a model-server failure, or ``None`` if ``exc`` is something else."""
    import openai

    url = getattr(llm, "base_url", None) or getattr(getattr(llm, "_client", None), "base_url", None) or "the API"
    model = getattr(llm, "model", model_tier)
    local = model_tier != "commercial"

    if isinstance(exc, openai.APITimeoutError):
        return f"the model server at {url} did not answer in time."
    if isinstance(exc, openai.APIConnectionError):
        hint = "Is Ollama running? Start it with `ollama serve`." if local else "Check your network connection."
        if model_tier == "finetuned_slm":
            hint = "Start the fine-tuned model server (see data/finetune/README.md)."
        return f"cannot reach the model server at {url}.\n{hint}"
    if isinstance(exc, openai.AuthenticationError):
        return "the API key was rejected. Check OPENAI_API_KEY in your environment or .env file."
    if isinstance(exc, openai.NotFoundError):
        if model_tier == "base_slm":
            hint = f"Download it with `ollama pull {model}`."
        elif model_tier == "finetuned_slm":
            hint = (
                "Start the fine-tuned model server and set ROOTCAUSE_FINETUNED_SLM_BASE_URL "
                "(see data/finetune/README.md)."
            )
        else:
            hint = "Check ROOTCAUSE_LLM_MODEL and ROOTCAUSE_LLM_BASE_URL."
        return f"model {model!r} is not available at {url}.\n{hint}"
    if isinstance(exc, openai.RateLimitError):
        return "the API rate limit or quota is exhausted. Wait and retry, or use --model base_slm."
    if isinstance(exc, openai.APIError):
        return f"the model server returned an error: {exc}"
    return None


def run_diagnosis(args: argparse.Namespace, user_input: str) -> tuple[DiagnosisOutput, str, str]:
    """Run the agent with both guardrails on. Returns ``(output, model name, prompt strategy)``."""
    from src.guardrails import sanitize_and_validate_input, verify_diagnosis_output
    from src.slm_client import default_prompt_strategy

    retriever = load_retriever()
    llm = build_llm(args)
    strategy = args.prompt_strategy or default_prompt_strategy(args.model)
    model = str(getattr(llm, "model", args.model))
    if not args.json:
        print(f"Diagnosing with {model} ...", file=sys.stderr)

    try:
        result = asyncio.run(
            diagnose(
                user_input,
                llm=llm,
                retriever=retriever,
                prompt_strategy=strategy,
                max_iterations=args.max_iterations,
                guardrail=verify_diagnosis_output,
                input_guardrail=sanitize_and_validate_input,
                trace_dir=None if args.no_trace else args.trace_dir,
            )
        )
    except Exception as exc:
        message = describe_llm_error(exc, args.model, llm)
        if message is None:
            raise
        raise CLIError(message, EXIT_FAILED) from exc
    return result.output, model, strategy


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _clean(text: str) -> str:
    return _CONTROL_RE.sub("", text)


def _wrap(text: str, width: int, indent: str = "  ", first: str | None = None) -> list[str]:
    lines = textwrap.wrap(
        " ".join(_clean(text).split()),
        width=width,
        initial_indent=indent if first is None else first,
        subsequent_indent=indent,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return lines or [(indent if first is None else first).rstrip()]


def _split_remediation(steps: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Split steps into ``(allowlisted commands, rejected commands, manual checks)``.

    The output guardrail already blocks rejected commands. They are checked again here so
    that nothing is ever shown as safe to run without passing the allowlist.
    """
    from src.guardrails import _looks_like_command
    from src.mcp_server import validate_remediation_command

    allowed, rejected, manual = [], [], []
    for step in (s.strip() for s in steps):
        if validate_remediation_command(step).allowed:
            allowed.append(step)
        elif _looks_like_command(step):
            rejected.append(step)
        else:
            manual.append(step)
    return allowed, rejected, manual


def render_report(output: DiagnosisOutput, *, model: str, strategy: str, width: int = 100) -> str:
    abstained = output.status == INSUFFICIENT_EVIDENCE
    lines = [f"Status: {output.status}", f"Model:  {_clean(model)} ({strategy})"]

    if abstained:
        lines += ["", "No root cause is claimed: the evidence gathered does not support one."]
    else:
        lines += ["", "Root cause"]
        for number, claim in enumerate(output.proposed_root_cause, start=1):
            text = _CITATION_TAG_RE.sub("", claim.claim)
            lines += _wrap(text, width, indent="     ", first=f"  {number}. ")
            for rag in claim.rag_citations:
                lines.append(_clean(f"     [RAG] {rag.rag_doc_id}#{rag.section_anchor}"))
                lines += _wrap(f'"{rag.quoted_snippet}"', width, indent="           ")
            for tool in claim.tool_citations:
                arguments = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in tool.tool_args.items())
                lines += _wrap(f"{tool.tool_name}({arguments})", width, indent="           ", first="     [MCP] ")
                lines += _wrap(tool.output_summary, width, indent="           ")

    lines += ["", "Confidence", *_wrap(output.confidence_note, width)]

    allowed, rejected, manual = _split_remediation(output.remediation_steps)
    if allowed:
        # Commands are never wrapped: they must stay copy-pasteable.
        lines += ["", "Remediation commands (passed the allowlist; review before running)"]
        lines += [f"  $ {_clean(command)}" for command in allowed]
    if rejected:
        lines += ["", "Rejected by the allowlist - do NOT run"]
        lines += [f"  x {_clean(command)}" for command in rejected]
    if manual:
        lines += ["", "Suggested manual checks" if abstained else "Other steps (commands quoted in this text were not allowlist-checked)"]
        for step in manual:
            lines += _wrap(step, width, indent="    ", first="  - ")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.verbose:
        # Read when the embedding model's libraries are first imported, which happens later.
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.CRITICAL,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    try:
        output, model, strategy = run_diagnosis(args, read_input(args))
    except CLIError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    except Exception as exc:
        if args.verbose:
            logger.exception("diagnosis failed")
        print(f"error: {type(exc).__name__}: {exc}\nRun again with --verbose for details.", file=sys.stderr)
        return EXIT_FAILED

    if args.json:
        print(output.model_dump_json(indent=2))
    else:
        width = min(shutil.get_terminal_size((100, 24)).columns, 100)
        print(render_report(output, model=model, strategy=strategy, width=width))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
