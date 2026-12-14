from __future__ import annotations

import asyncio
import base64
import json
import math
import mimetypes
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import httpx
from pydantic import BaseModel, Field

from .video_jobs import VideoJob, video_meter

from ..schemas import ToolExecutorType


from PIL import Image
import io


_THINK_BLOCK_RE = re.compile(r"<think>([\s\S]*?)</think>", flags=re.IGNORECASE)
_QWEN_TOOL_CALL_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", flags=re.IGNORECASE)


def strip_thinking_tags(raw_text: str) -> Tuple[str, str]:
    """Strip Qwen 3 / Qwen 3.5 / CFM `<think>...</think>` reasoning blocks cleanly.

    Returns `(clean_content, extracted_reasoning)` so JSON extraction and downstream
    text deliverables are never polluted by internal chain-of-thought text.
    """
    text = raw_text or ""
    thoughts: List[str] = []

    def _collect(m: re.Match[str]) -> str:
        t = (m.group(1) or "").strip()
        if t:
            thoughts.append(t)
        return ""

    cleaned = _THINK_BLOCK_RE.sub(_collect, text)
    # Handle truncated unclosed `<think>...` if max_tokens cut off mid-thought
    lower_clean = cleaned.lower()
    open_idx = lower_clean.find("<think>")
    if open_idx != -1:
        tail = cleaned[open_idx + len("<think>") :].strip()
        if tail:
            thoughts.append(tail)
        cleaned = cleaned[:open_idx]
    return cleaned.strip(), "\n\n".join(thoughts).strip()


def _normalize_openai_tool_calls(raw_tool_calls: Any) -> List[Dict[str, Any]]:
    """Normalize provider tool_calls into strict OpenAI Chat Completions format."""
    if not isinstance(raw_tool_calls, list):
        return []
    out: List[Dict[str, Any]] = []
    for tc in raw_tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(fn.get("name") or tc.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments", "{}")
        if isinstance(raw_args, str):
            args_str = raw_args.strip() or "{}"
        else:
            args_str = json.dumps(raw_args if raw_args is not None else {}, ensure_ascii=False)
        out.append(
            {
                "id": str(tc.get("id") or f"call_{uuid4().hex[:12]}"),
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )
    return out


def parse_qwen_tool_calls(raw_text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Fallback parser for Qwen `<tool_call>{"name": ..., "arguments": ...}</tool_call>` XML tags.

    Used automatically when an internal vLLM/SGLang Qwen 3.5 (`cfm`) server returns tool calls
    inline in `message.content` instead of structured `message.tool_calls`.
    """
    text = raw_text or ""
    if "<tool_call>" not in text.lower():
        return text, []
    found: List[Dict[str, Any]] = []

    def _extract(m: re.Match[str]) -> str:
        body = (m.group(1) or "").strip()
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            try:
                obj = extract_json_object(body)
            except Exception:
                return m.group(0)
        if isinstance(obj, dict) and obj.get("name"):
            args = obj.get("arguments", {})
            args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            found.append(
                {
                    "id": str(obj.get("id") or f"call_{uuid4().hex[:12]}"),
                    "type": "function",
                    "function": {"name": str(obj["name"]).strip(), "arguments": args_str},
                }
            )
            return ""
        return m.group(0)

    cleaned = _QWEN_TOOL_CALL_RE.sub(_extract, text).strip()
    return cleaned, found


def encode_image_data_uri(
    image_path: str | Path,
    max_dim: Optional[int] = None,
    as_jpeg: bool = False,
    jpeg_quality: int = 88,
) -> str:
    p = Path(image_path).expanduser().resolve()
    if max_dim or as_jpeg:
        img = Image.open(p).convert("RGB")
        if max_dim:
            img.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_quality)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    mime, _ = mimetypes.guess_type(str(p))
    mime = mime or "image/jpeg"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Robustly extract a JSON object from LLM output (handles Qwen `<think>` tags, fenced ```json blocks & trailing prose)."""
    text, _ = strip_thinking_tags(raw_text or "")
    decoder = json.JSONDecoder()

    # 1. Try fenced ```json ... ``` blocks first (non-greedy so multiple blocks don't merge)
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE):
        block = m.group(1).strip()
        brace_idx = block.find("{")
        if brace_idx != -1:
            try:
                obj, _ = decoder.raw_decode(block, brace_idx)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue

    # 2. Scan raw text for the first valid JSON object
    pos = 0
    while True:
        brace_idx = text.find("{", pos)
        if brace_idx == -1:
            break
        try:
            obj, _ = decoder.raw_decode(text, brace_idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        pos = brace_idx + 1

    return json.loads(text)


def _chat_completions_url(base_url: str) -> str:
    """Normalize an OpenAI-compatible base URL into its `/chat/completions` endpoint."""
    cleaned = (base_url or "").strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1") or re.search(r"/v\d+(?:beta\d*)?$", cleaned):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


def _parse_optional_bool_env(name: str) -> Optional[bool]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return None


class OpenAIProviderEndpoint(BaseModel):
    """Configuration for an OpenAI-compatible LLM/VLM provider (e.g. internal Qwen 3.5 `cfm` API)."""

    name: str
    base_url: str
    api_key: str = ""
    default_model: Optional[str] = None
    api_model_name: Optional[str] = Field(
        default=None,
        description="Optional wire-level model name sent in HTTP payload (e.g. vLLM --served-model-name).",
    )
    model_aliases: List[str] = Field(default_factory=list)
    model_prefixes: List[str] = Field(default_factory=list)
    supports_response_format: bool = True
    supports_tools: bool = True
    supports_vision: bool = False
    enable_thinking: Optional[bool] = Field(
        default=None,
        description="Optional Qwen 3 / 3.5 thinking mode toggle sent via `chat_template_kwargs.enable_thinking`.",
    )
    extra_body: Dict[str, Any] = Field(default_factory=dict)
    extra_headers: Dict[str, str] = Field(default_factory=dict)
    timeout_sec: Optional[float] = None

    def matches_model(self, model_id: str) -> bool:
        mid = (model_id or "").strip()
        if not mid:
            return False
        mid_l = mid.lower()
        if self.default_model and mid_l == self.default_model.strip().lower():
            return True
        if any(mid_l == a.strip().lower() for a in self.model_aliases if a.strip()):
            return True
        if any(mid_l.startswith(p.strip().lower()) for p in self.model_prefixes if p.strip()):
            return True
        return False


class _VideoJobFailed(RuntimeError):
    """Provider explicitly reported a terminal failure, so fallback is safe."""


class VideoDeliveryError(RuntimeError):
    """The provider completed the job, but no usable file was delivered."""

    def __init__(self, model: str, task_id: str) -> None:
        super().__init__(f"Video task {task_id} ({model}) completed but delivery failed")
        self.model = model
        self.task_id = task_id


class MediaToolSpec(BaseModel):
    tool_id: str
    category: str
    executor: ToolExecutorType
    model_id: str = ""
    fallback_models: List[str] = Field(default_factory=list)
    endpoint: str = ""
    description: str = ""


class OpenLuxClient:
    """Unified OpenAI-Compatible Multimodal Client (OpenLux + Internal Qwen 3.5 `cfm` + Custom OpenAI Providers).

    Supports:
    - OpenAI-compatible LLM/VLM (`/v1/chat/completions`) with native `tools`/`tool_calls`, `response_format`,
      per-model provider routing (e.g. routing `cfm` to internal Qwen 3.5 API while keeping image/video on OpenLux),
      and Qwen 3.5 `<think>` / `<tool_call>` / `chat_template_kwargs.enable_thinking` compatibility.
    - OpenAI-compatible image edit & generation (`/v1/images/edits`, `/v1/images/generations`) & Gemini `/v1beta`
    - Volcengine Ark Seedance 2.5 & Alibaba Bailian Wan 2.6 I2V video tasks
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_sec: float = 180.0,
        providers: Optional[List[OpenAIProviderEndpoint]] = None,
    ) -> None:
        self.base_url = (base_url or os.getenv("OPENLUX_BASE_URL") or "https://api.openlux.ai").rstrip("/")
        self.api_key = api_key if api_key is not None else (os.getenv("OPENLUX_API_KEY") or os.getenv("OPENAI_API_KEY") or "")
        self.timeout = httpx.Timeout(timeout_sec, connect=20.0)
        self._providers: Dict[str, OpenAIProviderEndpoint] = {}

        # Auto-register internal Qwen 3.5 `cfm` endpoint from env when CFM_BASE_URL is configured
        cfm_base = (os.getenv("CFM_BASE_URL") or "").strip()
        if cfm_base:
            cfm_model = (os.getenv("CFM_MODEL") or "cfm").strip() or "cfm"
            cfm_served = (os.getenv("CFM_SERVED_MODEL") or "").strip() or None
            cfm_extra_raw = (os.getenv("CFM_EXTRA_BODY") or "").strip()
            cfm_extra: Dict[str, Any] = {}
            if cfm_extra_raw:
                try:
                    parsed_ex = json.loads(cfm_extra_raw)
                    if isinstance(parsed_ex, dict):
                        cfm_extra = parsed_ex
                except json.JSONDecodeError:
                    cfm_extra = {}
            supp_rf = _parse_optional_bool_env("CFM_SUPPORTS_RESPONSE_FORMAT")
            supp_vis = _parse_optional_bool_env("CFM_SUPPORTS_VISION")
            self.register_cfm_provider(
                base_url=cfm_base,
                api_key=(os.getenv("CFM_API_KEY") or "").strip(),
                model_name=cfm_model,
                served_model=cfm_served,
                enable_thinking=_parse_optional_bool_env("CFM_ENABLE_THINKING"),
                supports_response_format=True if supp_rf is None else supp_rf,
                supports_vision=bool(supp_vis) if supp_vis is not None else False,
                extra_body=cfm_extra,
            )

        for ep in providers or []:
            self.register_provider(ep)

        if not self.api_key and not self._providers:
            raise ValueError(
                "No LLM/API credentials configured. Set OPENLUX_API_KEY (or CFM_BASE_URL / providers) in .env or environment."
            )

    def register_provider(self, endpoint: OpenAIProviderEndpoint) -> None:
        """Register a custom OpenAI-compatible provider endpoint (routed by model alias/prefix)."""
        self._providers[endpoint.name] = endpoint

    def register_cfm_provider(
        self,
        base_url: str,
        *,
        api_key: str = "",
        model_name: str = "cfm",
        served_model: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
        supports_response_format: bool = True,
        supports_tools: bool = True,
        supports_vision: bool = False,
        extra_body: Optional[Dict[str, Any]] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        timeout_sec: Optional[float] = None,
    ) -> OpenAIProviderEndpoint:
        """Convenience helper to register the internal Qwen 3.5-based `cfm` OpenAI-compatible API."""
        aliases = list(dict.fromkeys([model_name, "cfm"]))
        ep = OpenAIProviderEndpoint(
            name="cfm",
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            default_model=model_name,
            api_model_name=served_model or model_name,
            model_aliases=aliases,
            model_prefixes=["cfm/", "cfm-"],
            supports_response_format=supports_response_format,
            supports_tools=supports_tools,
            supports_vision=supports_vision,
            enable_thinking=enable_thinking,
            extra_body=dict(extra_body or {}),
            extra_headers=dict(extra_headers or {}),
            timeout_sec=timeout_sec,
        )
        self.register_provider(ep)
        return ep

    def list_providers(self) -> List[OpenAIProviderEndpoint]:
        return list(self._providers.values())

    def resolve_chat_endpoint(
        self, model_id: str
    ) -> Tuple[str, Dict[str, str], str, Optional[OpenAIProviderEndpoint]]:
        """Resolve `(chat_completions_url, headers, wire_model_name, provider)` for a given `model_id`."""
        for ep in self._providers.values():
            if ep.matches_model(model_id):
                headers: Dict[str, str] = {"Content-Type": "application/json", **ep.extra_headers}
                if ep.api_key:
                    headers["Authorization"] = f"Bearer {ep.api_key}"
                wire_model = ep.api_model_name if (ep.api_model_name and model_id.lower() in {a.lower() for a in ([ep.default_model or ""] + ep.model_aliases)}) else model_id
                return _chat_completions_url(ep.base_url), headers, wire_model, ep

        return _chat_completions_url(self.base_url), self._headers(json_content=True), model_id, None

    def _headers(self, json_content: bool = True) -> Dict[str, str]:
        h: Dict[str, str] = {}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        if json_content:
            h["Content-Type"] = "application/json"
        return h

    def _default_chat_fallbacks(self, primary: str, is_vision: bool) -> List[str]:
        env_fb = os.getenv("LLM_FALLBACK_MODELS")
        if env_fb is not None:
            return [m.strip() for m in env_fb.split(",") if m.strip() and m.strip() != primary]
        # If primary routes to a dedicated internal provider (e.g. `cfm`) and no OPENLUX_API_KEY is set,
        # do NOT attempt unauthenticated fallback to external cloud models.
        _, _, _, provider = self.resolve_chat_endpoint(primary)
        if provider is not None and not self.api_key:
            return []
        if is_vision:
            return ["claude-sonnet-5-5", "gemini-3.8-flash:stable"]
        return ["gpt-5.4", "claude-sonnet-5-5"]

    async def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        model: Optional[str] = None,
        fallback_models: Optional[List[str]] = None,
        temperature: float = 0.2,
        response_json: bool = False,
        response_format: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        parallel_tool_calls: Optional[bool] = None,
        max_tokens: Optional[int] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        is_vision = any(
            isinstance(m.get("content"), list)
            and any(isinstance(part, dict) and part.get("type") == "image_url" for part in m["content"])
            for m in messages
        )
        if model:
            primary = model
            fallbacks = list(fallback_models if fallback_models is not None else self._default_chat_fallbacks(primary, is_vision))
        elif is_vision:
            cfm_ep = self._providers.get("cfm")
            primary = (
                os.getenv("DEFAULT_VLM_MODEL")
                or (cfm_ep.default_model if (cfm_ep is not None and cfm_ep.supports_vision and not self.api_key) else None)
                or "gpt-5.4"
            )
            fallbacks = list(fallback_models if fallback_models is not None else self._default_chat_fallbacks(primary, True))
        else:
            primary = (
                os.getenv("DEFAULT_LLM_MODEL")
                or (self._providers["cfm"].default_model if "cfm" in self._providers and not self.api_key else None)
                or "gemini-3.8-flash:stable"
            )
            fallbacks = list(fallback_models if fallback_models is not None else self._default_chat_fallbacks(primary, False))

        candidates: List[str] = []
        for c in [primary] + fallbacks:
            if c and c not in candidates:
                candidates.append(c)
        last_err: Optional[Exception] = None
        default_chat_timeout = min(float(self.timeout.read or 60.0), 60.0)

        for candidate in candidates:
            url, headers, wire_model, provider = self.resolve_chat_endpoint(candidate)
            cand_timeout_val = (
                float(provider.timeout_sec)
                if (provider is not None and provider.timeout_sec is not None)
                else default_chat_timeout
            )
            chat_timeout = httpx.Timeout(cand_timeout_val, connect=15.0)

            payload: Dict[str, Any] = {
                "model": wire_model,
                "messages": messages,
                "temperature": temperature,
            }
            if max_tokens is not None:
                payload["max_tokens"] = int(max_tokens)

            # Effective response_format (OpenAI standard; gracefully skipped/downgraded if provider rejects it)
            eff_rf: Optional[Dict[str, Any]] = response_format
            if eff_rf is None and response_json:
                eff_rf = {"type": "json_object"}
            if eff_rf is not None and (provider is None or provider.supports_response_format):
                payload["response_format"] = eff_rf

            # OpenAI standard function/tool calling fields
            if tools and (provider is None or provider.supports_tools):
                payload["tools"] = tools
                if tool_choice is not None:
                    payload["tool_choice"] = tool_choice
                if parallel_tool_calls is not None:
                    payload["parallel_tool_calls"] = bool(parallel_tool_calls)

            # Qwen 3 / 3.5 / CFM extra_body & `chat_template_kwargs.enable_thinking`
            merged_extra: Dict[str, Any] = {}
            if provider is not None:
                if provider.extra_body:
                    merged_extra.update(provider.extra_body)
                if provider.enable_thinking is not None:
                    ctk = dict(merged_extra.get("chat_template_kwargs") or {})
                    ctk.setdefault("enable_thinking", bool(provider.enable_thinking))
                    merged_extra["chat_template_kwargs"] = ctk
            if extra_body:
                merged_extra.update(extra_body)
            for k, v in merged_extra.items():
                payload.setdefault(k, v)

            async with httpx.AsyncClient(timeout=chat_timeout) as client:
                active_payload = dict(payload)
                for attempt in range(2):
                    try:
                        resp = await client.post(url, headers=headers, json=active_payload)
                        # Progressive graceful downgrade on HTTP 400/422 for internal vLLM/SGLang/Qwen 3.5 quirks:
                        # 1) Drop `response_format` if unsupported
                        if resp.status_code in (400, 422) and "response_format" in active_payload:
                            active_payload = {k: v for k, v in active_payload.items() if k != "response_format"}
                            resp = await client.post(url, headers=headers, json=active_payload)
                        # 2) Downgrade named object `tool_choice` -> "auto" if server rejects forced function choice
                        if resp.status_code in (400, 422) and isinstance(active_payload.get("tool_choice"), dict):
                            active_payload = {**active_payload, "tool_choice": "auto"}
                            resp = await client.post(url, headers=headers, json=active_payload)
                        # 3) Drop `tools`/`tool_choice`/`parallel_tool_calls` if server has no tool parser enabled
                        if resp.status_code in (400, 422) and "tools" in active_payload:
                            active_payload = {
                                k: v
                                for k, v in active_payload.items()
                                if k not in ("tools", "tool_choice", "parallel_tool_calls")
                            }
                            resp = await client.post(url, headers=headers, json=active_payload)
                        resp.raise_for_status()
                        data = resp.json()
                        choice = (data.get("choices") or [{}])[0]
                        msg = choice.get("message") or {}
                        raw_content = msg.get("content")
                        if isinstance(raw_content, list):
                            raw_text = "".join(
                                str(part.get("text", ""))
                                for part in raw_content
                                if isinstance(part, dict) and part.get("type") in ("text", "output_text", None)
                            )
                        else:
                            raw_text = str(raw_content or "")

                        # Strip Qwen 3.5 `<think>...</think>` reasoning blocks cleanly
                        clean_content, think_tag_reasoning = strip_thinking_tags(raw_text)
                        api_reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
                        reasoning_content = "\n\n".join(x for x in (api_reasoning, think_tag_reasoning) if x).strip()

                        # Normalize OpenAI `tool_calls` (with Qwen `<tool_call>` XML fallback if needed)
                        tool_calls = _normalize_openai_tool_calls(msg.get("tool_calls"))
                        if not tool_calls and tools and clean_content:
                            clean_content, parsed_qwen_tcs = parse_qwen_tool_calls(clean_content)
                            tool_calls = parsed_qwen_tcs

                        assistant_message: Dict[str, Any] = {
                            "role": "assistant",
                            "content": clean_content if clean_content else (None if tool_calls else ""),
                        }
                        if tool_calls:
                            assistant_message["tool_calls"] = tool_calls

                        return {
                            "model": candidate,
                            "wire_model": wire_model,
                            "content": clean_content,
                            "reasoning_content": reasoning_content,
                            "tool_calls": tool_calls,
                            "finish_reason": choice.get("finish_reason"),
                            "message": assistant_message,
                            "usage": data.get("usage", {}),
                        }
                    except Exception as exc:
                        last_err = exc
                        if attempt == 0 and isinstance(exc, (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.RemoteProtocolError)):
                            await asyncio.sleep(1.0)
                            continue
                        break
        raise RuntimeError(f"All chat models failed ({candidates}): {type(last_err).__name__}: {last_err}")

    async def chat_json(
        self,
        messages: List[Dict[str, Any]],
        model: Optional[str] = None,
        fallback_models: Optional[List[str]] = None,
        temperature: float = 0.2,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        max_tokens: Optional[int] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        res = await self.chat_completion(
            messages=messages,
            model=model,
            fallback_models=fallback_models,
            temperature=temperature,
            response_json=not bool(tools),
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            extra_body=extra_body,
        )
        tcs = res.get("tool_calls") or []
        if tcs:
            raw_args = (tcs[0].get("function") or {}).get("arguments") or "{}"
            parsed = extract_json_object(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        else:
            parsed = extract_json_object(res["content"])
        return {
            "model": res["model"],
            "data": parsed,
            "usage": res["usage"],
            "reasoning_content": res.get("reasoning_content", ""),
            "tool_calls": tcs,
        }

    @staticmethod
    def _is_gemini_native_image_model(model_id: str) -> bool:
        ml = (model_id or "").lower()
        return ml.startswith("gemini-") and ("image" in ml or "banana" in ml)

    @staticmethod
    def _size_to_aspect_ratio(size: str = "1024x1024", aspect_ratio: Optional[str] = None) -> str:
        if aspect_ratio and ":" in aspect_ratio:
            return aspect_ratio.strip()
        s = (size or "1024x1024").lower().strip()
        if s in ("1:1", "3:4", "4:3", "9:16", "16:9", "4:5", "5:4"):
            return s
        if "x" in s:
            parts = s.split("x", 1)
            if parts[0].strip().isdigit() and parts[1].strip().isdigit():
                w, h = int(parts[0].strip()), int(parts[1].strip())
                if w > 0 and h > 0:
                    if w == h:
                        return "1:1"
                    ratio = w / float(h)
                    if ratio < 0.65:
                        return "9:16"
                    if ratio < 0.85:
                        return "3:4"
                    if ratio > 1.5:
                        return "16:9"
                    if ratio > 1.15:
                        return "4:3"
        return "1:1"

    @staticmethod
    def _aspect_ratio_to_openai_size(aspect_ratio: str, fallback_size: str = "1024x1024") -> str:
        """Map an aspect_ratio (e.g. '16:9', '9:16', '3:4') to OpenAI-compatible WxH size."""
        ar = (aspect_ratio or "1:1").strip()
        if ar == "1:1":
            return fallback_size if "x" in fallback_size else "1024x1024"
        mapping = {
            "16:9": "1536x1024",
            "4:3": "1536x1024",
            "3:2": "1536x1024",
            "9:16": "1024x1536",
            "3:4": "1024x1536",
            "2:3": "1024x1536",
            "4:5": "1024x1536",
        }
        return mapping.get(ar, fallback_size if "x" in fallback_size else "1024x1024")

    async def _call_gemini_native_image(
        self,
        client: httpx.AsyncClient,
        model_id: str,
        prompt: str,
        out_path: Path,
        reference_paths: Optional[List[Path]] = None,
        aspect_ratio: str = "1:1",
    ) -> Dict[str, Any]:
        """Call OpenLux Gemini native image endpoint (/v1beta/models/{model}:generateContent).

        Natively supports 0, 1, or N multi-reference images (product + model + style/layout)
        as inline_data parts with explicit aspectRatio lock.
        """
        parts: List[Dict[str, Any]] = [{"text": prompt}]
        refs = list(reference_paths or [])
        for rp in refs:
            if not rp.is_file():
                continue
            img = Image.open(rp).convert("RGB")
            img.thumbnail((1280, 1280))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=92)
            b64_ref = base64.b64encode(buf.getvalue()).decode("ascii")
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64_ref}})

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "imageConfig": {"aspectRatio": aspect_ratio},
            },
        }
        resp = await client.post(
            f"{self.base_url}/v1beta/models/{model_id}:generateContent",
            headers=self._headers(json_content=True),
            json=payload,
        )
        if resp.status_code >= 400:
            # Graceful fallback if a specific Gemini variant doesn't support imageConfig
            resp = await client.post(
                f"{self.base_url}/v1beta/models/{model_id}:generateContent",
                headers=self._headers(json_content=True),
                json={
                    "contents": [{"role": "user", "parts": parts}],
                    "generationConfig": {"responseModalities": ["IMAGE"]},
                },
            )
        resp.raise_for_status()
        body = resp.json()
        for cand in body.get("candidates") or []:
            for part in (cand.get("content") or {}).get("parts") or []:
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    raw_bytes = base64.b64decode(inline["data"])
                    if out_path.suffix.lower() == ".png":
                        Image.open(io.BytesIO(raw_bytes)).convert("RGB").save(out_path, format="PNG")
                    else:
                        out_path.write_bytes(raw_bytes)
                    return {
                        "model": model_id,
                        "output_path": str(out_path),
                        "mode": "t2i" if not refs else ("i2i_multi" if len(refs) > 1 else "i2i"),
                        "ref_count": len(refs),
                        "aspect_ratio": aspect_ratio,
                        "protocol": "gemini_v1beta",
                    }
        raise ValueError(f"No inlineData image returned from Gemini native model '{model_id}'")

    async def generate_image(
        self,
        prompt: str,
        output_path: str | Path,
        model: Optional[str] = None,
        fallback_models: Optional[List[str]] = None,
        size: str = "1024x1024",
        aspect_ratio: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Pure Text-to-Image (T2I) via OpenLux (/v1/images/generations or Gemini /v1beta native)."""
        primary = model or os.getenv("DEFAULT_IMAGE_MODEL") or "gpt-image-2.5-sunburst"
        fb_list = (
            fallback_models
            if fallback_models is not None
            else ["gemini-3.1-flash-image", "gpt-image-2.6-sunburst", "gpt-image-1.5"]
        )
        candidates = [primary] + [m for m in fb_list if m != primary]
        out_path = Path(output_path).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ar = self._size_to_aspect_ratio(size, aspect_ratio)
        eff_size = self._aspect_ratio_to_openai_size(ar, fallback_size=size) if aspect_ratio else size

        last_err: Optional[Exception] = None
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for candidate in candidates:
                try:
                    if self._is_gemini_native_image_model(candidate):
                        return await self._call_gemini_native_image(
                            client=client,
                            model_id=candidate,
                            prompt=prompt,
                            out_path=out_path,
                            reference_paths=[],
                            aspect_ratio=ar,
                        )
                    resp = await client.post(
                        f"{self.base_url}/v1/images/generations",
                        headers=self._headers(json_content=True),
                        json={
                            "model": candidate,
                            "prompt": prompt,
                            "n": 1,
                            "size": eff_size,
                            "response_format": "b64_json",
                        },
                    )
                    if resp.status_code >= 400:
                        resp = await client.post(
                            f"{self.base_url}/v1/images/generations",
                            headers=self._headers(json_content=True),
                            json={
                                "model": candidate,
                                "prompt": prompt,
                                "n": 1,
                                "size": eff_size,
                            },
                        )
                    resp.raise_for_status()
                    body = resp.json()
                    item = body["data"][0]
                    if item.get("b64_json"):
                        out_path.write_bytes(base64.b64decode(item["b64_json"]))
                    elif item.get("url"):
                        img_resp = await client.get(item["url"])
                        img_resp.raise_for_status()
                        out_path.write_bytes(img_resp.content)
                    else:
                        raise ValueError(f"Unexpected T2I image response payload: {list(item.keys())}")
                    return {"model": candidate, "output_path": str(out_path), "mode": "t2i", "aspect_ratio": ar}
                except Exception as exc:
                    last_err = exc
                    continue
        raise RuntimeError(f"All OpenLux T2I image models failed: {last_err}")

    async def edit_image(
        self,
        prompt: str,
        reference_image_path: str | Path,
        output_path: str | Path,
        model: Optional[str] = None,
        fallback_models: Optional[List[str]] = None,
        size: str = "1024x1024",
        extra_reference_image_paths: Optional[List[str | Path]] = None,
        aspect_ratio: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate/edit an image anchored on 1..N reference images via OpenLux (/v1/images/edits or Gemini /v1beta)."""
        primary = model or os.getenv("DEFAULT_IMAGE_MODEL") or "gpt-image-2.5-sunburst"
        fb_list = (
            fallback_models
            if fallback_models is not None
            else ["gemini-3.1-flash-image", "gpt-image-2.6-sunburst", "gpt-image-1.5"]
        )
        candidates = [primary] + [m for m in fb_list if m != primary]
        all_refs = [Path(reference_image_path).expanduser().resolve()]
        for ep in extra_reference_image_paths or []:
            ep_str = str(ep or "").strip()
            if not ep_str:
                continue
            p = Path(ep_str).expanduser().resolve()
            if p.is_file() and p not in all_refs:
                all_refs.append(p)
        ref_path = all_refs[0]
        out_path = Path(output_path).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mime, _ = mimetypes.guess_type(str(ref_path))
        mime = mime or "image/jpeg"
        ar = self._size_to_aspect_ratio(size, aspect_ratio)
        eff_size = self._aspect_ratio_to_openai_size(ar, fallback_size=size) if aspect_ratio else size

        last_err: Optional[Exception] = None
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for candidate in candidates:
                try:
                    if self._is_gemini_native_image_model(candidate):
                        return await self._call_gemini_native_image(
                            client=client,
                            model_id=candidate,
                            prompt=prompt,
                            out_path=out_path,
                            reference_paths=all_refs,
                            aspect_ratio=ar,
                        )
                    if len(all_refs) == 1:
                        files: Any = {"image": (ref_path.name, ref_path.read_bytes(), mime)}
                    else:
                        files = []
                        for rp in all_refs:
                            rm, _ = mimetypes.guess_type(str(rp))
                            files.append(("image[]", (rp.name, rp.read_bytes(), rm or "image/jpeg")))
                    form = {
                        "model": candidate,
                        "prompt": prompt,
                        "n": "1",
                        "size": eff_size,
                    }
                    resp = await client.post(
                        f"{self.base_url}/v1/images/edits",
                        headers=self._headers(json_content=False),
                        data=form,
                        files=files,
                    )
                    if resp.status_code >= 400 and len(all_refs) > 1:
                        resp = await client.post(
                            f"{self.base_url}/v1/images/edits",
                            headers=self._headers(json_content=False),
                            data=form,
                            files={"image": (ref_path.name, ref_path.read_bytes(), mime)},
                        )
                    if resp.status_code >= 400:
                        data_uri = encode_image_data_uri(ref_path)
                        resp = await client.post(
                            f"{self.base_url}/v1/images/edits",
                            headers=self._headers(json_content=True),
                            json={
                                "model": candidate,
                                "prompt": prompt,
                                "image": data_uri,
                                "n": 1,
                                "size": eff_size,
                                "output_format": "png",
                                "response_format": "b64_json",
                            },
                        )
                    resp.raise_for_status()
                    body = resp.json()
                    item = body["data"][0]
                    if item.get("b64_json"):
                        out_path.write_bytes(base64.b64decode(item["b64_json"]))
                    elif item.get("url"):
                        img_resp = await client.get(item["url"])
                        img_resp.raise_for_status()
                        out_path.write_bytes(img_resp.content)
                    else:
                        raise ValueError(f"Unexpected image response payload: {list(item.keys())}")
                    return {
                        "model": candidate,
                        "output_path": str(out_path),
                        "mode": "i2i_multi" if len(all_refs) > 1 else "i2i",
                        "ref_count": len(all_refs),
                        "aspect_ratio": ar,
                    }
                except Exception as exc:
                    last_err = exc
                    continue
        raise RuntimeError(f"All OpenLux image edit models failed: {last_err}")

    async def _run_video_job(
        self, payload: Dict[str, Any], output_path: str | Path,
        poll_interval_sec: float, max_wait_sec: float, *, wan: bool,
    ) -> Dict[str, Any]:
        if not all(math.isfinite(t) and t > 0 for t in (poll_interval_sec, max_wait_sec)):
            raise ValueError("Video poll interval and timeout must be finite and positive")
        model = payload["model"]
        if wan:
            submit_path = "/alibailian/api/v1/services/aigc/video-generation/video-synthesis"
            poll_path = "/alibailian/tasks"
        else:
            submit_path = poll_path = "/api/v3/contents/generations/tasks"

        job = VideoJob(output_path)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            url = f"{self.base_url}{submit_path}"
            task_id = job.reserve(url, payload)
            if task_id is None:
                try:
                    resp = await client.post(url, headers=self._headers(json_content=True), json=payload)
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
                    job.clear(None)  # No request reached the provider.
                    raise
                if resp.status_code in (400, 401, 403, 404, 422, 429):
                    job.clear(None)
                resp.raise_for_status()
                created = resp.json()
                if not isinstance(created, dict):
                    raise ValueError(f"Invalid {model} response; submission status unknown")
                nested = created.get("output") if wan else None
                nested_id = nested.get("task_id") if isinstance(nested, dict) else None
                task_id = (nested_id or created.get("task_id") or created.get("id")) if wan else (
                    created.get("id") or created.get("task_id")
                )
                if not task_id or not isinstance(task_id, (str, int)) or isinstance(task_id, bool):
                    raise ValueError(f"No task_id in {model} response; submission status unknown")
                task_id = str(task_id)
                job.accepted(task_id)
            elif video_meter.get() is not None and job.can_postprocess(task_id):
                # A prior attempt downloaded this exact job but failed in local postprocessing.
                return {"model": model, "task_id": task_id, "output_path": str(job.output),
                        "recorded_video_cost": 0.0}

            async def poll_until_done() -> Dict[str, Any]:
                # A short deadline should still allow one status check.
                if poll_interval_sec < max_wait_sec:
                    await asyncio.sleep(poll_interval_sec)
                while True:
                    poll = await client.get(
                        f"{self.base_url}{poll_path}/{task_id}", headers=self._headers(json_content=False),
                    )
                    poll.raise_for_status()
                    data = poll.json()
                    if not isinstance(data, dict) or (wan and data.get("output") and not isinstance(data["output"], dict)):
                        raise ValueError("Invalid video status response")
                    result = (data.get("output") or data) if wan else data
                    status = str((result.get("task_status") if wan else None) or result.get("status") or "").lower()
                    if status in ("succeeded", "completed", "success"):
                        return result
                    if status in ("failed", "cancelled", "canceled", "error"):
                        job.failed(task_id)
                        raise _VideoJobFailed(f"Video task {task_id} ({model}) ended with status {status}")
                    await asyncio.sleep(poll_interval_sec)

            # Bound both sleep and in-flight GET time. Timeout does not cancel the remote job.
            try:
                result = await asyncio.wait_for(poll_until_done(), timeout=max_wait_sec)
            except asyncio.TimeoutError as exc:
                raise TimeoutError(f"Video task {task_id} ({model}) timed out after {max_wait_sec}s") from exc
            except (httpx.HTTPError, ValueError) as exc:
                raise RuntimeError(f"Video task {task_id} ({model}) status unknown") from exc

            # Meter before the first delivery await, including caller cancellation.
            first_completion = job.completed(task_id)
            meter = video_meter.get()
            cost = meter(model) if first_completion and meter is not None else 0.0
            try:
                if wan:
                    video_url = result.get("video_url") or (result.get("results") or [{}])[0].get("url")
                else:
                    video_url = (
                        (result.get("content") or {}).get("video_url")
                        or result.get("video_url")
                        or (result.get("output") or {}).get("video_url")
                    )
                if not video_url:
                    raise ValueError("Completed video has no URL")
                video = await client.get(video_url)
                video.raise_for_status()
                if not video.content:
                    raise ValueError("Empty video download")
                out = job.output
                out.write_bytes(video.content)
                if meter is None:
                    job.clear(task_id)
                else:
                    job.downloaded(task_id, video.content)
            except Exception as exc:
                raise VideoDeliveryError(model, task_id) from exc
            return {"model": model, "task_id": task_id, "output_path": str(out), "video_url": video_url,
                    "recorded_video_cost": cost}

    async def generate_video_seedance(
        self,
        prompt: str,
        start_frame_path: str | Path,
        output_path: str | Path,
        model: Optional[str] = None,
        start_frame_url: Optional[str] = None,
        duration_sec: int = 5,
        size: str = "720p",
        poll_interval_sec: float = 5.0,
        max_wait_sec: float = 240.0,
    ) -> Dict[str, Any]:
        """Submit & poll Seedance 2.5 I2V task on OpenLux (/api/v3/contents/generations/tasks).

        Prefers a public/OSS HTTPS `start_frame_url` when available; otherwise sends a compact
        768px JPEG data URI to avoid relay timeouts on large PNGs.
        """
        model_id = model or os.getenv("DEFAULT_VIDEO_MODEL") or "doubao-seedance-2-5-flash-261115"
        frame_ref = start_frame_url or encode_image_data_uri(start_frame_path, max_dim=768, as_jpeg=True)
        payload = {
            "model": model_id,
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": frame_ref}, "role": "first_frame"},
            ],
            "size": size,
            "duration": duration_sec,
        }
        return await self._run_video_job(payload, output_path, poll_interval_sec, max_wait_sec, wan=False)

    async def generate_video_wan_i2v(
        self,
        prompt: str,
        start_frame_path: str | Path,
        output_path: str | Path,
        model: str = "wan2.6-i2v",
        start_frame_url: Optional[str] = None,
        duration_sec: int = 5,
        resolution: str = "720P",
        poll_interval_sec: float = 5.0,
        max_wait_sec: float = 240.0,
    ) -> Dict[str, Any]:
        """Submit & poll Alibaba Bailian Wan I2V task on OpenLux (strictly I2V model)."""
        frame_ref = start_frame_url or encode_image_data_uri(start_frame_path, max_dim=768, as_jpeg=True)
        payload = {
            "model": model,
            "input": {"prompt": prompt, "img_url": frame_ref},
            "parameters": {
                "resolution": resolution,
                "duration": duration_sec,
                "watermark": False,
            },
        }
        return await self._run_video_job(payload, output_path, poll_interval_sec, max_wait_sec, wan=True)

    async def generate_video_with_fallback(
        self,
        prompt: str,
        start_frame_path: str | Path,
        output_path: str | Path,
        primary_model: Optional[str] = None,
        start_frame_url: Optional[str] = None,
        duration_sec: int = 5,
        size: str = "720p",
    ) -> Dict[str, Any]:
        """Strict I2V-only fallback chain: Seedance 2.5 Flash -> Seedance 2.5 -> Wan 2.6 I2V.

        Never silently falls back to T2V-only models (e.g., wan3.0-video) because T2V ignores
        the product start frame and causes product identity hallucination.
        """
        primary = primary_model or os.getenv("DEFAULT_VIDEO_MODEL") or "doubao-seedance-2-5-flash-261115"
        primary_kind = "wan_i2v" if "wan" in primary.lower() else "seedance"
        attempts = [
            (primary_kind, primary),
            ("seedance", "doubao-seedance-2-5-flash-261115"),
            ("seedance", "doubao-seedance-2-5-260628"),
            ("wan_i2v", "wan2.6-i2v"),
        ]
        pending = VideoJob(output_path).pending_model()
        if pending:
            # Resume the accepted fallback, not the previously rejected primary.
            index = next((i for i, (_, model) in enumerate(attempts) if model == pending), None)
            if index is None:
                raise RuntimeError("Unresolved video job uses a different model; reconcile the original task first")
            attempts = attempts[index:]
        last_err: Optional[Exception] = None
        seen = set()
        for kind, mid in attempts:
            if (kind, mid) in seen:
                continue
            seen.add((kind, mid))
            try:
                if kind == "seedance":
                    return await self.generate_video_seedance(
                        prompt=prompt,
                        start_frame_path=start_frame_path,
                        output_path=output_path,
                        model=mid,
                        start_frame_url=start_frame_url,
                        duration_sec=duration_sec,
                        size=size,
                    )
                return await self.generate_video_wan_i2v(
                    prompt=prompt,
                    start_frame_path=start_frame_path,
                    output_path=output_path,
                    model=mid,
                    start_frame_url=start_frame_url,
                    duration_sec=duration_sec,
                    resolution=size.upper(),
                )
            except _VideoJobFailed as exc:
                last_err = exc
            except httpx.HTTPStatusError as exc:
                # Only a rejected submission is safe to replace. Never replay an
                # ambiguous POST, a failed status check or a completed generation.
                if exc.request.method != "POST" or exc.response.status_code not in (400, 404, 422):
                    raise
                last_err = exc
        raise RuntimeError(f"All OpenLux I2V video models failed: {last_err}") from last_err


class SmallModelExecutor:
    """Pluggable adapter for lightweight local/remote CV microservices (BiRefNet, DINOv2, OCR, SAM2)."""

    def __init__(self, base_url: Optional[str] = None) -> None:
        self.base_url = (base_url or os.getenv("SMALL_MODEL_SVC_URL") or "http://127.0.0.1:8200").rstrip("/")

    async def invoke(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(f"{self.base_url}/{endpoint.lstrip('/')}", json=payload)
            resp.raise_for_status()
            return resp.json()


class ComfyUIWorkflowExecutor:
    """Pluggable ComfyUI workflow executor (submits /prompt, polls /history, downloads /view outputs)."""

    def __init__(self, base_url: Optional[str] = None, workflows_dir: Optional[str | Path] = None) -> None:
        self.base_url = (base_url or os.getenv("COMFYUI_BASE_URL") or "http://127.0.0.1:8188").rstrip("/")
        self.workflows_dir = Path(workflows_dir) if workflows_dir else None

    @staticmethod
    def _substitute_params(obj: Any, params: Dict[str, Any]) -> Any:
        """JSON-safe recursive {{key}} substitution (preserves types & prevents quote/newline JSON breaks)."""
        if isinstance(obj, str):
            stripped = obj.strip()
            for k, v in params.items():
                token = f"{{{{{k}}}}}"
                if stripped == token:
                    return v
            out = obj
            for k, v in params.items():
                token = f"{{{{{k}}}}}"
                if token in out:
                    out = out.replace(token, str(v))
            return out
        if isinstance(obj, list):
            return [ComfyUIWorkflowExecutor._substitute_params(x, params) for x in obj]
        if isinstance(obj, dict):
            return {k: ComfyUIWorkflowExecutor._substitute_params(v, params) for k, v in obj.items()}
        return obj

    async def run_workflow(
        self,
        workflow_name: str,
        params: Dict[str, Any],
        *,
        output_dir: Optional[str | Path] = None,
        wait: bool = True,
        poll_interval_sec: float = 1.0,
        max_wait_sec: float = 180.0,
    ) -> Dict[str, Any]:
        if not self.workflows_dir:
            raise RuntimeError("ComfyUI workflows_dir is not configured.")
        wf_clean = (workflow_name or "").strip()
        if not wf_clean or "/" in wf_clean or "\\" in wf_clean or ".." in wf_clean:
            raise ValueError(f"Unsafe ComfyUI workflow_name: {workflow_name!r}")
        wf_root = self.workflows_dir.expanduser().resolve()
        wf_path = (wf_root / f"{wf_clean}.json").resolve()
        if wf_path.parent != wf_root:
            raise ValueError(f"Unsafe ComfyUI workflow_name outside workflows_dir: {workflow_name!r}")
        if not wf_path.is_file():
            raise FileNotFoundError(f"ComfyUI workflow template not found: {wf_path}")
        raw_graph = json.loads(wf_path.read_text(encoding="utf-8"))
        workflow_graph = self._substitute_params(raw_graph, params)

        async with httpx.AsyncClient(timeout=180.0) as client:
            resp = await client.post(f"{self.base_url}/prompt", json={"prompt": workflow_graph})
            resp.raise_for_status()
            submit_data: Dict[str, Any] = resp.json()
            prompt_id = submit_data.get("prompt_id")
            if not wait or not prompt_id:
                return submit_data

            elapsed = 0.0
            while elapsed < max_wait_sec:
                hist_resp = await client.get(f"{self.base_url}/history/{prompt_id}")
                hist_resp.raise_for_status()
                hist_body = hist_resp.json()
                entry = hist_body.get(prompt_id) if isinstance(hist_body, dict) else None
                if isinstance(entry, dict):
                    status_obj = entry.get("status") or {}
                    status_str = str(status_obj.get("status_str") or "").lower()
                    if status_str == "error":
                        raise RuntimeError(f"ComfyUI workflow '{workflow_name}' ({prompt_id}) failed: {status_obj}")
                    outputs = entry.get("outputs") or {}
                    if outputs or status_obj.get("completed") is True:
                        saved_paths: List[str] = []
                        if output_dir is not None:
                            out_root = Path(output_dir).expanduser().resolve()
                            out_root.mkdir(parents=True, exist_ok=True)
                            for node_out in outputs.values():
                                if not isinstance(node_out, dict):
                                    continue
                                for img_meta in node_out.get("images") or []:
                                    fname = img_meta.get("filename")
                                    if not fname:
                                        continue
                                    view_resp = await client.get(
                                        f"{self.base_url}/view",
                                        params={
                                            "filename": fname,
                                            "subfolder": img_meta.get("subfolder", ""),
                                            "type": img_meta.get("type", "output"),
                                        },
                                    )
                                    view_resp.raise_for_status()
                                    dst = out_root / f"{workflow_name}_{Path(str(fname)).name}"
                                    dst.write_bytes(view_resp.content)
                                    saved_paths.append(str(dst))
                        return {
                            "prompt_id": prompt_id,
                            "workflow": workflow_name,
                            "status": "completed",
                            "path": saved_paths[0] if saved_paths else "",
                            "output_paths": saved_paths,
                            "outputs": outputs,
                        }
                await asyncio.sleep(poll_interval_sec)
                elapsed += poll_interval_sec
        raise TimeoutError(f"ComfyUI workflow '{workflow_name}' ({prompt_id}) timed out after {max_wait_sec}s")
