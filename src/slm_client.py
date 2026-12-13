"""Unified OpenAI-compatible SLM client for Qwen-2.5-7B-Instruct (RC-19).

Connects ``src.agent.RootCauseAgent`` to a 4-bit quantized ``Qwen-2.5-7B-Instruct``
model served via local Ollama (``http://localhost:11434/v1``) or a remote Google
Colab vLLM / Ollama tunnel (``ROOTCAUSE_SLM_BASE_URL``).

Key capabilities:
- Native OpenAI ``tool_calls`` and Qwen/Hermes ``<tool_call>`` XML normalization
  into the ReAct ``{"thought": ..., "actions": [...]}`` contract expected by
  ``src.agent``.
- Balanced-brace fallback JSON extraction and trailing-comma repair when small
  models wrap JSON in markdown or conversational prose.
- Configurable retry loop on malformed JSON with per-step telemetry logging
  (prompt/completion/total tokens, latency, parse failures, extraction mode)
  for Experiment 3 analysis.
- ``build_llm_client()`` factory enabling single-flag model swapping
  (``--model commercial`` vs ``--model base_slm`` vs ``--model finetuned_slm``).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from src.prompts import DEFAULT_PROMPT_STRATEGY, ZERO_SHOT

logger = logging.getLogger("src.slm_client")

DEFAULT_SLM_BASE_URL = "http://localhost:11434/v1"
DEFAULT_SLM_MODEL = "qwen2.5:7b-instruct-q4_K_M"
DEFAULT_FINETUNED_SLM_MODEL = "rootcause-qwen2.5-7b-ft"
DEFAULT_SLM_API_KEY = "ollama"
DEFAULT_SLM_TIMEOUT = 120.0
DEFAULT_MAX_JSON_RETRIES = 2
# Output cap per reply. Without it Qwen in JSON mode can generate until the request times out;
# normal ReAct replies stay under ~1000 tokens.
DEFAULT_SLM_MAX_TOKENS = 1536

_XML_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL | re.IGNORECASE,
)
_FENCED_BLOCK_RE = re.compile(
    r"```(?:json)?\s*(.*?)\s*```",
    re.DOTALL | re.IGNORECASE,
)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")

_JSON_REPAIR_PROMPT = (
    "Your previous reply was not valid JSON. Reply with ONLY a single valid JSON object "
    'matching either {"thought": "...", "actions": [{"tool": "<name>", "arguments": {...}}]} '
    'or {"thought": "...", "final": {...}}. Do not include markdown or extra commentary.'
)


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SLMStepMetrics:
    """Telemetry captured for one ReAct step (``SLMClient.complete`` call)."""

    step: int
    model: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    json_parse_failures: int
    retries_used: int
    extraction_mode: str  # direct_json | native_tool_calls | xml_tool_calls | fallback_json | raw_unparsed
    raw_reply_chars: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


# ---------------------------------------------------------------------------
# Tool formatting & JSON / tool-call extraction
# ---------------------------------------------------------------------------


def format_openai_tools(specs: Sequence[Any]) -> list[dict[str, Any]]:
    """Convert ``src.agent.ToolSpec`` objects (or dicts) to OpenAI ``tools`` schema."""
    formatted: list[dict[str, Any]] = []
    for spec in specs:
        if isinstance(spec, dict):
            name = spec["name"]
            description = spec.get("description", "")
            schema = spec.get("input_schema") or spec.get("parameters") or {"type": "object", "properties": {}}
        else:
            name = spec.name
            description = getattr(spec, "description", "")
            schema = dict(getattr(spec, "input_schema", None) or {})
        params = dict(schema)
        params.setdefault("type", "object")
        params.setdefault("properties", {})
        formatted.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": params,
                },
            }
        )
    return formatted


def _loads_dict(raw: str) -> dict[str, Any] | None:
    """Parse ``raw`` as a JSON object, repairing simple trailing commas if needed."""
    candidate = (raw or "").strip()
    if not candidate:
        return None
    for text in (candidate, _TRAILING_COMMA_RE.sub(r"\1", candidate)):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _extract_balanced_json_object(text: str) -> dict[str, Any] | None:
    """Scan ``text`` for the first balanced ``{...}`` block that parses as a JSON dict."""
    n = len(text)
    pos = 0
    while pos < n:
        start = text.find("{", pos)
        if start == -1:
            return None
        depth = 0
        in_string = False
        escape = False
        end = -1
        for i in range(start, n):
            ch = text[i]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = i
                        break
        if end == -1:
            return None
        parsed = _loads_dict(text[start : end + 1])
        if parsed is not None:
            return parsed
        pos = start + 1
    return None


def _normalize_react_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize common small-model JSON variants into the ReAct turn schema."""
    if "actions" in data or "final" in data:
        return data

    # Bare DiagnosisOutput returned without the {"final": {...}} wrapper
    if data.get("status") in ("DIAGNOSED", "INSUFFICIENT_EVIDENCE") and "proposed_root_cause" in data:
        return {"thought": "", "final": data}

    # Single action shorthand: {"tool": "lookup_error_code", "arguments": {...}}
    if isinstance(data.get("tool"), str):
        args = data.get("arguments", {})
        return {
            "thought": str(data.get("thought", "")),
            "actions": [{"tool": data["tool"], "arguments": args if isinstance(args, dict) else {}}],
        }

    # OpenAI/Qwen function-call shorthand: {"name": "lookup_error_code", "arguments": {...}}
    if isinstance(data.get("name"), str) and isinstance(data.get("arguments"), dict):
        return {
            "thought": str(data.get("thought", "")),
            "actions": [{"tool": data["name"], "arguments": data["arguments"]}],
        }

    return data


def _parse_tool_call_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        parsed = _loads_dict(raw_args)
        if parsed is not None:
            return parsed
    return {}


def _extract_native_tool_calls(tool_calls: Any, content: str) -> str | None:
    if not tool_calls:
        return None
    actions: list[dict[str, Any]] = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
        if fn is None:
            continue
        name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
        raw_args = fn.get("arguments") if isinstance(fn, dict) else getattr(fn, "arguments", {})
        if not isinstance(name, str) or not name.strip():
            continue
        actions.append({"tool": name.strip(), "arguments": _parse_tool_call_arguments(raw_args)})
    if not actions:
        return None
    return json.dumps({"thought": (content or "").strip(), "actions": actions}, ensure_ascii=False)


def _extract_xml_tool_calls(content: str) -> str | None:
    matches = list(_XML_TOOL_CALL_RE.finditer(content or ""))
    if not matches:
        return None
    actions: list[dict[str, Any]] = []
    for match in matches:
        payload = _loads_dict(match.group(1))
        if payload is None:
            continue
        name = payload.get("name") or payload.get("tool")
        if not isinstance(name, str) or not name.strip():
            continue
        actions.append(
            {
                "tool": name.strip(),
                "arguments": _parse_tool_call_arguments(payload.get("arguments", {})),
            }
        )
    if not actions:
        return None
    thought = _XML_TOOL_CALL_RE.sub("", content or "").strip()
    return json.dumps({"thought": thought, "actions": actions}, ensure_ascii=False)


def extract_react_json(content: str | None, tool_calls: Any = None) -> tuple[str | None, str]:
    """Extract a clean ReAct JSON string from an SLM response.

    Returns ``(json_string_or_None, extraction_mode)``.
    """
    text = (content or "").strip()

    # 1. Native OpenAI-style tool_calls
    if native := _extract_native_tool_calls(tool_calls, text):
        return native, "native_tool_calls"

    # 2. Qwen / Hermes XML <tool_call>{...}</tool_call> blocks
    if xml_calls := _extract_xml_tool_calls(text):
        return xml_calls, "xml_tool_calls"

    # 3. Direct JSON object
    if text.startswith("{") and text.endswith("}"):
        if direct := _loads_dict(text):
            return json.dumps(_normalize_react_dict(direct), ensure_ascii=False), "direct_json"

    # 4. Fallback: fenced JSON block or balanced braces inside surrounding prose
    for fence in _FENCED_BLOCK_RE.finditer(text):
        fenced_obj = _loads_dict(fence.group(1)) or _extract_balanced_json_object(fence.group(1))
        if fenced_obj is not None:
            return json.dumps(_normalize_react_dict(fenced_obj), ensure_ascii=False), "fallback_json"

    if fallback_obj := _extract_balanced_json_object(text):
        return json.dumps(_normalize_react_dict(fallback_obj), ensure_ascii=False), "fallback_json"

    return None, "raw_unparsed"


# ---------------------------------------------------------------------------
# SLMClient
# ---------------------------------------------------------------------------


def _extract_usage(response: Any) -> tuple[int, int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0
    if isinstance(usage, dict):
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or (prompt + completion))
        return prompt, completion, total
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    total = int(getattr(usage, "total_tokens", 0) or (prompt + completion))
    return prompt, completion, total


class SLMClient:
    """OpenAI-compatible client for local Ollama or remote Colab Qwen-2.5-7B-Instruct.

    Implements ``src.agent.LLMClient`` (``complete(messages) -> str``).
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout: float = DEFAULT_SLM_TIMEOUT,
        max_json_retries: int = DEFAULT_MAX_JSON_RETRIES,
        json_mode: bool = True,
        tools: Sequence[Any] | None = None,
        client: Any | None = None,
        load_env: bool = True,
    ) -> None:
        if max_json_retries < 0:
            raise ValueError("max_json_retries must be >= 0")
        if load_env:
            from dotenv import load_dotenv

            load_dotenv()

        self.model = model or os.getenv("ROOTCAUSE_SLM_MODEL") or DEFAULT_SLM_MODEL
        self.base_url = base_url or os.getenv("ROOTCAUSE_SLM_BASE_URL") or DEFAULT_SLM_BASE_URL
        self.temperature = temperature
        self.timeout = timeout
        self.max_json_retries = max_json_retries
        self.json_mode = json_mode
        self._openai_tools = format_openai_tools(tools) if tools else None
        self.metrics: list[SLMStepMetrics] = []

        if client is not None:
            self._client = client
            return

        from openai import OpenAI

        resolved_key = api_key or os.getenv("ROOTCAUSE_SLM_API_KEY") or DEFAULT_SLM_API_KEY
        self._client = OpenAI(api_key=resolved_key, base_url=self.base_url, timeout=timeout)

    def _invoke_chat(self, messages: list[dict[str, str]]) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": DEFAULT_SLM_MAX_TOKENS,
        }
        if self._openai_tools:
            kwargs["tools"] = self._openai_tools
        elif self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            return self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            # Some Ollama/vLLM builds or Colab proxies reject response_format={"type": "json_object"}
            if "response_format" in kwargs and "response_format" in str(exc).lower():
                logger.warning(
                    "SLM endpoint rejected response_format=json_object (%s); retrying without it.",
                    exc,
                )
                kwargs.pop("response_format", None)
                return self._client.chat.completions.create(**kwargs)
            raise

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Execute one ReAct LLM step with fallback extraction, retry, and telemetry logging."""
        step_num = len(self.metrics) + 1
        started = time.perf_counter()
        conversation = [dict(m) for m in messages]

        total_prompt = 0
        total_completion = 0
        total_tokens = 0
        parse_failures = 0
        retries_used = 0
        last_raw = ""
        extraction_mode = "raw_unparsed"
        extracted: str | None = None

        for attempt in range(self.max_json_retries + 1):
            response = self._invoke_chat(conversation)
            p_tok, c_tok, t_tok = _extract_usage(response)
            total_prompt += p_tok
            total_completion += c_tok
            total_tokens += t_tok

            message = response.choices[0].message
            raw_content = getattr(message, "content", None) or ""
            tool_calls = getattr(message, "tool_calls", None)
            last_raw = raw_content

            extracted, extraction_mode = extract_react_json(raw_content, tool_calls)
            if extracted is not None:
                break

            parse_failures += 1
            logger.warning(
                "[slm step=%d attempt=%d/%d] JSON parse failure (chars=%d): %r",
                step_num,
                attempt + 1,
                self.max_json_retries + 1,
                len(raw_content),
                raw_content[:120],
            )
            if attempt < self.max_json_retries:
                retries_used += 1
                conversation.append({"role": "assistant", "content": raw_content})
                conversation.append({"role": "user", "content": _JSON_REPAIR_PROMPT})

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        step_metrics = SLMStepMetrics(
            step=step_num,
            model=self.model,
            latency_ms=latency_ms,
            prompt_tokens=total_prompt,
            completion_tokens=total_completion,
            total_tokens=total_tokens,
            json_parse_failures=parse_failures,
            retries_used=retries_used,
            extraction_mode=extraction_mode,
            raw_reply_chars=len(last_raw),
        )
        self.metrics.append(step_metrics)
        logger.info(
            "[slm step=%d] model=%s mode=%s latency_ms=%.1f tokens=%d (prompt=%d, completion=%d) "
            "parse_failures=%d retries=%d",
            step_metrics.step,
            step_metrics.model,
            step_metrics.extraction_mode,
            step_metrics.latency_ms,
            step_metrics.total_tokens,
            step_metrics.prompt_tokens,
            step_metrics.completion_tokens,
            step_metrics.json_parse_failures,
            step_metrics.retries_used,
        )
        return extracted if extracted is not None else last_raw

    def summary(self) -> dict[str, Any]:
        """Aggregate telemetry across all recorded ReAct steps for Experiment 3."""
        n = len(self.metrics)
        latencies = [m.latency_ms for m in self.metrics]
        valid_steps = sum(1 for m in self.metrics if m.extraction_mode != "raw_unparsed")
        return {
            "model": self.model,
            "base_url": self.base_url,
            "steps": n,
            "total_prompt_tokens": sum(m.prompt_tokens for m in self.metrics),
            "total_completion_tokens": sum(m.completion_tokens for m in self.metrics),
            "total_tokens": sum(m.total_tokens for m in self.metrics),
            "avg_latency_ms": round(sum(latencies) / n, 2) if n else 0.0,
            "p95_latency_ms": _percentile(latencies, 95.0),
            "total_json_parse_failures": sum(m.json_parse_failures for m in self.metrics),
            "total_retries": sum(m.retries_used for m in self.metrics),
            "json_validity_rate": round(valid_steps / n, 4) if n else None,
            "step_metrics": [m.to_dict() for m in self.metrics],
        }

    def reset_metrics(self) -> None:
        self.metrics.clear()


# ---------------------------------------------------------------------------
# Unified model factory (commercial vs base_slm vs finetuned_slm)
# ---------------------------------------------------------------------------


def default_prompt_strategy(model: str | None) -> str:
    """Prompt strategy to use when the caller does not choose one.

    The fine-tuning traces (RC-23) were generated with the ``zero_shot`` system prompt, so
    ``finetuned_slm`` defaults to it; every other tier keeps the project default.
    """
    return ZERO_SHOT if (model or "").strip().lower() == "finetuned_slm" else DEFAULT_PROMPT_STRATEGY


def build_llm_client(
    model: str | None = None,
    *,
    base_url: str | None = None,
    temperature: float = 0.0,
    load_env: bool = True,
) -> Any:
    """Create the appropriate ``LLMClient`` from a tier alias or explicit model name.

    Supported aliases:
    - ``None`` or ``"commercial"`` -> ``OpenAIChatClient`` (reads ``ROOTCAUSE_LLM_MODEL`` / ``OPENAI_API_KEY``)
    - ``"base_slm"`` -> ``SLMClient`` (``qwen2.5:7b-instruct-q4_K_M`` via Ollama/Colab)
    - ``"finetuned_slm"`` -> ``SLMClient`` (``ROOTCAUSE_FINETUNED_SLM_MODEL``)
    - Any other string -> ``OpenAIChatClient(model, base_url=base_url)``
    """
    from src.agent import OpenAIChatClient

    alias = (model or "").strip().lower()
    if not alias or alias == "commercial":
        return OpenAIChatClient(None, base_url=base_url, temperature=temperature, load_env=load_env)
    if alias == "base_slm":
        return SLMClient(base_url=base_url, temperature=temperature, load_env=load_env)
    if alias == "finetuned_slm":
        if load_env:
            from dotenv import load_dotenv

            load_dotenv()
        ft_model = os.getenv("ROOTCAUSE_FINETUNED_SLM_MODEL") or DEFAULT_FINETUNED_SLM_MODEL
        ft_url = base_url or os.getenv("ROOTCAUSE_FINETUNED_SLM_BASE_URL")
        return SLMClient(model=ft_model, base_url=ft_url, temperature=temperature, load_env=load_env)
    return OpenAIChatClient(model, base_url=base_url, temperature=temperature, load_env=load_env)