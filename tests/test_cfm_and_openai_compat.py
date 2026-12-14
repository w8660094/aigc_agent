from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from public_agent.memory import LongTermMemoryStore, WorkingMemory
from public_agent.orchestrator import DAGReActOrchestrator
from public_agent.schemas import EvidenceFactSheet, ForbiddenClaims
from public_agent.sop.skill_engine import ProgressiveSkillRouter, SkillPolicyGuard, SkillRegistry
from public_agent.tools.media_gateway import (
    OpenLuxClient,
    extract_json_object,
    parse_qwen_tool_calls,
    strip_thinking_tags,
)
from public_agent.tools.model_router import ModelCatalogRouter
from public_agent.tools.registry import UnifiedToolRegistry, normalize_openai_parameters_schema


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg"


class _LocalOpenAIServer:
    """Real local HTTP server implementing OpenAI `/v1/chat/completions` for zero-mock testing."""

    def __init__(self, handler_fn: Callable[[str, Dict[str, Any], Dict[str, str]], Tuple[int, Dict[str, Any]]]) -> None:
        self.requests: List[Dict[str, Any]] = []
        self._handler_fn = handler_fn

        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                body = json.loads(raw)
                headers_dict = {k.lower(): v for k, v in self.headers.items()}
                outer.requests.append({"path": self.path, "headers": headers_dict, "body": body})
                status, resp_obj = outer._handler_fn(self.path, body, headers_dict)
                encoded = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_LocalOpenAIServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


def test_qwen35_cfm_thinking_tags_and_tool_call_parsers() -> None:
    """Verify Qwen 3.5 `<think>` stripping does not leak braces into JSON extraction,
    and inline `<tool_call>` XML tags normalize cleanly to OpenAI `tool_calls`."""
    raw_json_with_think = (
        '<think>Consider candidate {"wrong": true} first, then output final answer.</think>\n'
        '```json\n{"title": "무광 블랙 집게핀 4종 세트", "ok": true}\n```'
    )
    clean, reasoning = strip_thinking_tags(raw_json_with_think)
    assert "Consider candidate" in reasoning
    assert "<think>" not in clean
    parsed = extract_json_object(raw_json_with_think)
    assert parsed == {"title": "무광 블랙 집게핀 4종 세트", "ok": True}

    qwen_xml = (
        'Calling tool now.\n'
        '<tool_call>{"name": "kb_search", "arguments": {"query": "coupang"}}</tool_call>'
    )
    clean2, tcs = parse_qwen_tool_calls(qwen_xml)
    assert clean2 == "Calling tool now."
    assert len(tcs) == 1
    assert tcs[0]["type"] == "function"
    assert tcs[0]["function"]["name"] == "kb_search"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"query": "coupang"}


def test_cfm_provider_env_config_url_normalization_rf_downgrade_and_qwen_tool_calls(
    monkeypatch: Any,
) -> None:
    """CFM_BASE_URL works without OPENLUX_API_KEY, normalizes `/v1`, sends `chat_template_kwargs.enable_thinking`,
    downgrades `response_format` on HTTP 400, and handles both native OpenAI & Qwen XML tool_calls."""

    def _handle(path: str, body: Dict[str, Any], headers: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        assert path == "/v1/chat/completions"
        # Simulate internal vLLM rejecting response_format=json_object on first try
        if "response_format" in body:
            return 400, {"error": {"message": "response_format not supported"}}
        if body.get("tools"):
            # Simulate Qwen 3.5 returning inline <tool_call> XML without server parser enabled
            return 200, {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": (
                                "<think>Need to search catalog.</think>\n"
                                '<tool_call>{"name": "lookup_sku", "arguments": {"sku": "6561756988"}}</tool_call>'
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 42, "completion_tokens": 18},
            }
        return 200, {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Internal server reasoning.",
                        "content": '<think>Double check {"bad": 1}</think>\n{"status": "ok", "model_kind": "cfm"}',
                    },
                }
            ],
            "usage": {"prompt_tokens": 30, "completion_tokens": 15},
        }

    with _LocalOpenAIServer(_handle) as srv:
        monkeypatch.delenv("OPENLUX_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("CFM_BASE_URL", srv.base_url)
        monkeypatch.setenv("CFM_API_KEY", "internal-cfm-token")
        monkeypatch.setenv("CFM_MODEL", "cfm")
        monkeypatch.setenv("CFM_SERVED_MODEL", "cfm-qwen3.5-72b")
        monkeypatch.setenv("CFM_ENABLE_THINKING", "false")
        monkeypatch.setenv("PLANNER_MODEL", "cfm")
        monkeypatch.setenv("TEXT_LLM_MODEL", "cfm")

        client = OpenLuxClient()
        router = ModelCatalogRouter()
        assert router.select_llm_model("planner").selected_model == "cfm"
        assert router.select_llm_model("text").selected_model == "cfm"

        async def _run() -> None:
            # 1. JSON mode with automatic 400 response_format downgrade + thinking strip
            res_json = await client.chat_json(
                model="cfm",
                messages=[{"role": "user", "content": "Return JSON"}],
            )
            assert res_json["model"] == "cfm"
            assert res_json["data"] == {"status": "ok", "model_kind": "cfm"}
            assert "Internal server reasoning." in res_json["reasoning_content"]
            assert "Double check" in res_json["reasoning_content"]

            # Verify wire payload sent served model name, auth header, and enable_thinking=false
            first_req = srv.requests[0]
            assert first_req["headers"].get("authorization") == "Bearer internal-cfm-token"
            assert first_req["body"]["model"] == "cfm-qwen3.5-72b"
            assert first_req["body"]["chat_template_kwargs"] == {"enable_thinking": False}
            # Second request retried cleanly without response_format
            assert "response_format" not in srv.requests[1]["body"]

            # 2. Tool call request with Qwen XML fallback parsing
            res_tc = await client.chat_completion(
                model="cfm",
                messages=[{"role": "user", "content": "Lookup SKU"}],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup_sku",
                            "description": "Lookup SKU details",
                            "parameters": {
                                "type": "object",
                                "properties": {"sku": {"type": "string"}},
                                "required": ["sku"],
                            },
                        },
                    }
                ],
            )
            assert len(res_tc["tool_calls"]) == 1
            assert res_tc["tool_calls"][0]["function"]["name"] == "lookup_sku"
            assert json.loads(res_tc["tool_calls"][0]["function"]["arguments"]) == {"sku": "6561756988"}

        asyncio.run(_run())


def test_openai_format_skill_and_tool_registration_export_and_tool_loop(tmp_path: Path) -> None:
    """Skills and Tools both support OpenAI Chat Completions registration, schema export,
    policy-enforced dispatch, and multi-turn `run_openai_tool_loop` over `cfm`."""
    round_state = {"calls": 0}

    def _handle(path: str, body: Dict[str, Any], headers: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        round_state["calls"] += 1
        if round_state["calls"] == 1:
            # Round 1: CFM calls both `load_skill` (OpenAI skill loader) and custom OpenAI-registered tool
            return 200, {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_skill_1",
                                    "type": "function",
                                    "function": {
                                        "name": "load_skill",
                                        "arguments": json.dumps({"skill_name": "kr-seo-tag-skill"}),
                                    },
                                },
                                {
                                    "id": "call_tool_2",
                                    "type": "function",
                                    "function": {
                                        "name": "calc_discount_badge",
                                        "arguments": json.dumps({"base_price": 10000, "sale_price": 8000}),
                                    },
                                },
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 25},
            }
        # Round 2: Verify OpenAI role='tool' messages were appended cleanly and return final response
        tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
        assert len(tool_msgs) == 2
        assert {m["tool_call_id"] for m in tool_msgs} == {"call_skill_1", "call_tool_2"}
        return 200, {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "Loaded kr-seo-tag-skill and computed 20% discount cleanly.",
                    },
                }
            ],
            "usage": {"prompt_tokens": 90, "completion_tokens": 20},
        }

    with _LocalOpenAIServer(_handle) as srv:
        client = OpenLuxClient(api_key="dummy-openlux")
        client.register_cfm_provider(srv.base_url, model_name="cfm", enable_thinking=False)

        skill_reg = SkillRegistry(REPO_ROOT / "skills")
        # 1. Register a Skill using standard OpenAI tool/function format!
        registered_skill = skill_reg.register_openai_skill(
            {
                "type": "function",
                "function": {
                    "name": "kr-seo-tag-skill",
                    "description": "Generate compliant Korean Coupang SEO search tags.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "category": {"type": "string", "description": "Product category"},
                            "max_tags": {"type": "integer", "description": "Maximum number of tags"},
                        },
                        "required": ["category"],
                    },
                },
            },
            markdown_body="## Korean SEO Tag SOP\nReturn at most 10 factual Korean search tags.",
            kind="workflow",
        )
        assert registered_skill.name == "kr-seo-tag-skill"

        # Verify OpenAI skill export formats
        loader_tool = skill_reg.get_openai_skill_loader_tool()
        assert loader_tool["type"] == "function"
        assert loader_tool["function"]["name"] == "load_skill"
        assert "kr-seo-tag-skill" in loader_tool["function"]["parameters"]["properties"]["skill_name"]["enum"]

        skill_tools = skill_reg.list_openai_skill_tools()
        assert any(t["function"]["name"] == "use_skill_kr-seo-tag-skill" for t in skill_tools)

        # 2. Verify legacy shorthand -> strict OpenAI JSON Schema normalization
        norm = normalize_openai_parameters_schema(
            {
                "query": "str",
                "namespace": "optional 'data_catalog'|'compliance'",
                "top_k": "optional int (default 3)",
                "tags": "optional list[str]",
            }
        )
        assert norm["type"] == "object"
        assert norm["required"] == ["query"]
        assert norm["properties"]["namespace"]["enum"] == ["data_catalog", "compliance"]
        assert norm["properties"]["top_k"]["type"] == "integer"
        assert norm["properties"]["tags"] == {"type": "array", "items": {"type": "string"}, "description": "optional list[str]"}

        # 3. Register a custom Tool using standard OpenAI tool schema!
        base_skill = skill_reg.get("kr-coupang-hair-accessories").model_copy(deep=True)
        base_skill.tool_policy.allowed_tools = list(base_skill.tool_policy.allowed_tools) + ["calc_discount_badge"]
        policy = SkillPolicyGuard(base_skill)
        wm = WorkingMemory(
            fact_sheet=EvidenceFactSheet(
                product_key="coupang:test",
                platform="coupang",
                product_id="test",
                title_raw="무광 블랙 집게핀 4종 세트",
                category_path=["뷰티", "헤어액세서리"],
                category_leaf="헤어액세서리",
                coverage_status="complete",
                forbidden_claims=ForbiddenClaims(),
            )
        )
        registry = UnifiedToolRegistry(
            client=client,
            skill_registry=skill_reg,
            policy_guard=policy,
            working_memory=wm,
            output_dir=tmp_path,
            source_image_path=None,
            source_one_id="src_1",
            lineage=[],
            semantic_memories=[],
            episodic_cases={"positive": [], "negative": []},
            text_model="cfm",
        )

        async def _calc_discount(params: Dict[str, Any]) -> Dict[str, Any]:
            base_p = float(params["base_price"])
            sale_p = float(params["sale_price"])
            pct = round((base_p - sale_p) / base_p * 100.0, 1)
            return {"discount_percent": pct}

        registry.register_openai_tool(
            {
                "type": "function",
                "function": {
                    "name": "calc_discount_badge",
                    "description": "Compute exact integer/decimal discount percentage.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "base_price": {"type": "number"},
                            "sale_price": {"type": "number"},
                        },
                        "required": ["base_price", "sale_price"],
                    },
                },
            },
            _calc_discount,
        )

        # Verify all exported OpenAI tools conform to OpenAI schema
        exported = registry.list_openai_tools(include_skill_loader=True, include_skill_tools=True)
        for t in exported:
            assert t["type"] == "function"
            assert t["function"]["name"]
            assert t["function"]["parameters"]["type"] == "object"
            assert isinstance(t["function"]["parameters"]["properties"], dict)
            assert isinstance(t["function"]["parameters"]["required"], list)

        async def _run() -> None:
            # Disallowed tool call returns structured error payload rather than crashing
            blocked_msg = await registry.execute_openai_tool_call(
                {
                    "id": "call_blocked",
                    "type": "function",
                    "function": {"name": "unauthorized_shell_exec", "arguments": "{}"},
                }
            )
            assert blocked_msg["role"] == "tool"
            assert "ToolPolicyViolation" in blocked_msg["content"]

            # Full multi-turn OpenAI tool-calling loop over internal `cfm` server
            loop_res = await registry.run_openai_tool_loop(
                messages=[{"role": "user", "content": "Load kr-seo-tag-skill and compute discount from 10000 to 8000"}],
                model="cfm",
                include_skill_loader=True,
            )
            assert loop_res["model"] == "cfm"
            assert loop_res["rounds"] == 2
            assert len(loop_res["tool_history"]) == 2
            assert "20%" in loop_res["content"]
            # Confirm tool_history captured real skill instructions & computed discount
            skill_out = json.loads(loop_res["tool_history"][0]["tool_message"]["content"])
            assert "Korean SEO Tag SOP" in skill_out["instructions"]
            tool_out = json.loads(loop_res["tool_history"][1]["tool_message"]["content"])
            assert tool_out["discount_percent"] == 20.0

        asyncio.run(_run())


def test_orchestrator_end_to_end_with_cfm_planner_text_and_openai_tool_calling(tmp_path: Path) -> None:
    """End-to-end DAGReActOrchestrator using internal `cfm` for Skill Router, DynamicTaskPlanner
    (via OpenAI `submit_execution_plan` tool call), text generation (`generate_text_artifact`), and TextAutoJudge."""

    def _handle(path: str, body: Dict[str, Any], headers: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        assert body["model"] == "cfm"
        tools = body.get("tools") or []
        tool_names = [t["function"]["name"] for t in tools if isinstance(t, dict) and isinstance(t.get("function"), dict)]
        sys_msg = str((body.get("messages") or [{}])[0].get("content") or "")

        # 1. ProgressiveSkillRouter via OpenAI native `select_skills` tool call
        if "select_skills" in tool_names:
            return 200, {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_route_1",
                                    "type": "function",
                                    "function": {
                                        "name": "select_skills",
                                        "arguments": json.dumps(
                                            {
                                                "primary_skill": "kr-coupang-hair-accessories",
                                                "secondary_skills": [],
                                                "reasoning": "Coupang hair clip product",
                                                "skipped_skills": [],
                                            }
                                        ),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40},
            }

        # 2. DynamicTaskPlanner via OpenAI native `submit_execution_plan` tool call
        if "submit_execution_plan" in tool_names:
            # Verify planner system prompt received OpenAI-formatted tools!
            assert '"type": "function"' in sys_msg
            plan_payload = {
                "plan_summary": "Generate Coupang Korean title via CFM",
                "uses_shared_anchor": False,
                "reasoning": "Text-only title generation",
                "tasks": [
                    {
                        "task_id": "gen_title",
                        "title": "Generate Korean Title",
                        "tool_name": "generate_text_artifact",
                        "depends_on": [],
                        "goal": "Generate compliant Korean title",
                        "params": {"task_type": "title", "output_format": "string"},
                    }
                ],
            }
            return 200, {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_plan_1",
                                    "type": "function",
                                    "function": {
                                        "name": "submit_execution_plan",
                                        "arguments": json.dumps(plan_payload, ensure_ascii=False),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 80},
            }

        # 3. TextAutoJudgeEngine via CFM
        if "Text Auto-Judge" in sys_msg:
            return 200, {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "rubric": {
                                        "fact_grounding": 5,
                                        "sop_adherence": 5,
                                        "distinctiveness_and_info_density": 5,
                                        "tone_and_fluency": 5,
                                        "conciseness_and_clarity": 5,
                                    },
                                    "issues": [],
                                    "suggested_fix": "",
                                }
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 50},
            }

        # 4. Text output generation via CFM (with Qwen 3.5 <think> tag!)
        return 200, {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '<think>Checking Coupang SOP rules...</think>\n{"content": "무광 블랙 플라스틱 집게핀 4종 데일리 세트"}',
                    },
                }
            ],
            "usage": {"prompt_tokens": 140, "completion_tokens": 45},
        }

    with _LocalOpenAIServer(_handle) as srv:
        # Instantiate OpenLuxClient with ONLY CFM registered (no OPENLUX_API_KEY required!)
        from public_agent.tools.media_gateway import OpenAIProviderEndpoint

        client = OpenLuxClient(
            api_key="",
            providers=[
                OpenAIProviderEndpoint(
                    name="cfm",
                    base_url=srv.base_url,
                    default_model="cfm",
                    api_model_name="cfm",
                    model_aliases=["cfm"],
                    enable_thinking=False,
                )
            ],
        )

        orch = DAGReActOrchestrator(
            client=client,
            skill_registry=SkillRegistry(REPO_ROOT / "skills"),
            memory_store=LongTermMemoryStore(tmp_path / "memory.db"),
            planner_model="cfm",
            text_model="cfm",
            use_openai_tool_calling=True,
        )

        async def _run() -> None:
            res = await orch.execute_complex_prompt(
                user_prompt="请生成符合Coupang SOP的韩语商品标题",
                product_json_path=SAMPLE_JSON,
                main_image_path=SAMPLE_IMG,
                output_dir=tmp_path / "out",
                enable_progressive_routing=True,
            )
            assert res["needs_human_review"] is False
            title_out = res["task_outputs"]["gen_title"]
            assert title_out["model"] == "cfm"
            assert title_out["content"] == "무광 블랙 플라스틱 집게핀 4종 데일리 세트"
            # Verify all 4 LLM phases (skill router, planner, text gen, text judge) hit CFM server
            assert len(srv.requests) == 4
            assert all(r["body"]["model"] == "cfm" for r in srv.requests)

        asyncio.run(_run())


def test_openai_schema_inlining_and_progressive_tool_choice_downgrade() -> None:
    """Pydantic `$defs`/`$ref` & `anyOf: [T, null]` inline cleanly for OpenAI/vLLM/Qwen 3.5,
    and `chat_completion` gracefully downgrades named `tool_choice` -> 'auto' -> no-tools on HTTP 400."""
    from public_agent.planner import ExecutionPlan
    from public_agent.tools.registry import inline_openai_json_schema

    inlined = inline_openai_json_schema(ExecutionPlan.model_json_schema())
    dumped = json.dumps(inlined)
    assert '"$defs"' not in dumped
    assert '"$ref"' not in dumped
    assert '"anyOf"' not in dumped
    assert inlined["properties"]["tasks"]["items"]["type"] == "object"
    assert "task_id" in inlined["properties"]["tasks"]["items"]["properties"]

    # Simulate an internal vLLM/Qwen 3.5 server that rejects named tool_choice AND tools with HTTP 400
    def _handle(path: str, body: Dict[str, Any], headers: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        if isinstance(body.get("tool_choice"), dict):
            return 400, {"error": {"message": "named tool_choice unsupported"}}
        if "tools" in body:
            return 400, {"error": {"message": "tools parser not enabled"}}
        return 200, {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '{"primary_skill": "kr-coupang-hair-accessories", "secondary_skills": []}',
                    },
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 12},
        }

    with _LocalOpenAIServer(_handle) as srv:
        from public_agent.tools.media_gateway import OpenAIProviderEndpoint

        client = OpenLuxClient(
            api_key="",
            providers=[
                OpenAIProviderEndpoint(
                    name="cfm",
                    base_url=srv.base_url,
                    default_model="cfm",
                    api_model_name="cfm",
                    model_aliases=["cfm"],
                )
            ],
        )

        async def _run() -> None:
            res = await client.chat_json(
                model="cfm",
                messages=[{"role": "user", "content": "select skill"}],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "select_skills",
                            "description": "select skill",
                            "parameters": {"type": "object", "properties": {}, "required": []},
                        },
                    }
                ],
                tool_choice={"type": "function", "function": {"name": "select_skills"}},
            )
            assert res["data"]["primary_skill"] == "kr-coupang-hair-accessories"
            # Verify progressive 3-step downgrade sequence: named dict -> "auto" -> dropped tools
            assert len(srv.requests) == 3
            assert isinstance(srv.requests[0]["body"].get("tool_choice"), dict)
            assert srv.requests[1]["body"].get("tool_choice") == "auto"
            assert "tools" not in srv.requests[2]["body"]

        asyncio.run(_run())


def test_item_agent_text_fallback_and_standalone_cfm_env_defaults(tmp_path: Path, monkeypatch: Any) -> None:
    """1) ItemUnderstandingAgent falls back cleanly from unavailable VLM to text-only `cfm` instead of deterministic stub.
    2) Standalone SOPCompiler, TextAutoJudgeEngine, MetaHarnessRSIProposer, ModelCatalogRouter(CFM_SUPPORTS_VISION),
       and DAGReActOrchestrator(USE_OPENAI_TOOL_CALLING) all honor CFM env vars automatically."""
    from public_agent.agents.item_agent import ItemUnderstandingAgent
    from public_agent.harness.genome import HarnessArchive
    from public_agent.harness.rsi_proposer import MetaHarnessRSIProposer
    from public_agent.judge.text_judge import TextAutoJudgeEngine
    from public_agent.sop.compiler import DEFAULT_SOP_TOOLS, SOPCompiler

    def _handle(path: str, body: Dict[str, Any], headers: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        # Reject image_url messages to simulate text-only CFM server
        for m in body.get("messages") or []:
            if isinstance(m.get("content"), list):
                return 400, {"error": {"message": "vision not supported on text-only cfm"}}
        return 200, {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "product_key": "coupang:6561756988",
                                "core_positioning": "데일리 무광 블랙 집게핀 4종 세트",
                                "verified_selling_angles": ["4종 세트 구성", "무광 블랙 마감"],
                                "visual_style_dna": ["미니멀"],
                                "risk_and_compliance_gaps": [],
                                "candidate_audiences": [
                                    {
                                        "segment_id": "office_commuter",
                                        "label": "직장인 데일리 헤어 정리",
                                        "demographics_hint": "20-30대 여성",
                                        "core_scenarios": ["출근", "오피스"],
                                        "key_decision_drivers": ["무광 블랙", "4종 세트"],
                                        "preferred_copy_tone": "간결한 해요체",
                                        "preferred_visual_style": "깨끗한 스튜디오",
                                        "priority_rank": 1,
                                        "grounding_evidence": ["4종 세트"],
                                    }
                                ],
                            },
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 40},
        }

    with _LocalOpenAIServer(_handle) as srv:
        monkeypatch.delenv("OPENLUX_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("CFM_BASE_URL", srv.base_url)
        monkeypatch.setenv("CFM_MODEL", "cfm")
        monkeypatch.setenv("CFM_SUPPORTS_VISION", "true")
        monkeypatch.setenv("PLANNER_MODEL", "cfm")
        monkeypatch.setenv("TEXT_LLM_MODEL", "cfm")
        monkeypatch.setenv("TEXT_JUDGE_MODEL", "cfm")
        monkeypatch.setenv("USE_OPENAI_TOOL_CALLING", "true")

        client = OpenLuxClient()
        router = ModelCatalogRouter()
        assert "vlm" in router._catalog["cfm"].modalities

        compiler = SOPCompiler(client)
        assert compiler.llm_model == "cfm"
        assert "load_skill" in DEFAULT_SOP_TOOLS

        text_judge = TextAutoJudgeEngine(client)
        assert text_judge.llm_model == "cfm"

        proposer = MetaHarnessRSIProposer(
            client=client,
            archive=HarnessArchive(tmp_path / "archive"),
            skills_root=REPO_ROOT / "skills",
            sample_product_json=SAMPLE_JSON,
            sample_image=SAMPLE_IMG,
        )
        assert proposer.llm_model == "cfm"

        orch = DAGReActOrchestrator(
            client=client,
            skill_registry=SkillRegistry(REPO_ROOT / "skills"),
            memory_store=LongTermMemoryStore(tmp_path / "memory.db"),
        )
        assert orch.planner_model == "cfm"
        assert orch.text_model == "cfm"
        assert orch.use_openai_tool_calling is True

        # Verify ItemUnderstandingAgent falls back cleanly from failed vision call to text-only `cfm`
        fs = EvidenceFactSheet(
            product_key="coupang:6561756988",
            platform="coupang",
            product_id="6561756988",
            title_raw="무광 블랙 집게핀 4종 세트",
            category_path=["뷰티", "헤어액세서리"],
            category_leaf="헤어액세서리",
            attributes={"color": "무광 블랙", "pack": "4종 세트"},
            coverage_status="complete",
            forbidden_claims=ForbiddenClaims(),
        )
        item_agent = ItemUnderstandingAgent(client=client, llm_model="cfm", vlm_model="cfm")

        async def _run() -> None:
            res = await item_agent.analyze(fs, reference_image_path=SAMPLE_IMG)
            assert res.model_id == "cfm"
            assert res.candidate_audiences[0].segment_id == "office_commuter"

        asyncio.run(_run())
