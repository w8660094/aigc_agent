from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from ..schemas import EvidenceFactSheet, ReferenceLedgerItem, RunTraceEvent, utc_now_iso


class ClarificationQuestion(BaseModel):
    question_id: str
    question: str
    options: List[str] = Field(default_factory=list)
    allow_free_text: bool = True


class AskHumanRequest(BaseModel):
    """Structured clarification card (Lovart `ask_human` parity: up to 3 questions + free-text)."""

    request_id: str = Field(default_factory=lambda: f"ask_{uuid4().hex[:10]}")
    reason: str
    questions: List[ClarificationQuestion] = Field(min_length=1, max_length=3)
    created_at: str = Field(default_factory=utc_now_iso)


class ThreadAssetRecord(BaseModel):
    one_id: str
    alias: str
    turn_index: int
    kind: str
    path: str
    model_id: str = ""
    summary: str = ""


class ThreadTurnRecord(BaseModel):
    turn_index: int
    user_prompt: str
    status: Literal["running", "awaiting_human", "incomplete", "completed", "failed"] = "running"
    active_skills: List[str] = Field(default_factory=list)
    plan_summary: str = ""
    blocked_tasks: Dict[str, List[str]] = Field(default_factory=dict)
    produced_assets: List[ThreadAssetRecord] = Field(default_factory=list)
    ask_human_request: Optional[AskHumanRequest] = None
    human_answers: Optional[Dict[str, str]] = None
    needs_human_review: bool = False
    elapsed_sec: float = 0.0
    cost_usd: float = 0.0
    output_dir: str = ""
    started_at: str = Field(default_factory=utc_now_iso)
    completed_at: Optional[str] = None


class ThreadSessionState(BaseModel):
    """Persistent multi-turn conversation & asset thread (Lovart /v1/canda/thread parity)."""

    thread_id: str = Field(default_factory=lambda: f"thr_{uuid4().hex[:12]}")
    status: Literal["idle", "running", "awaiting_human", "incomplete", "completed", "failed"] = "idle"
    product_json_path: Optional[str] = None
    main_image_path: Optional[str] = None
    extra_reference_images: List[Dict[str, str]] = Field(default_factory=list)
    project_ids: List[str] = Field(default_factory=list)
    # None inherits the most specific project. An explicit empty list stays read-only.
    write_project_ids: Optional[List[str]] = None
    product_key: str = ""
    fact_sheet: Optional[EvidenceFactSheet] = None
    reference_ledger: List[ReferenceLedgerItem] = Field(default_factory=list)
    user_overrides: List[str] = Field(
        default_factory=list,
        description="Explicit user instructions that take precedence over cached Reference Ledger rules",
    )
    asset_registry: Dict[str, ThreadAssetRecord] = Field(
        default_factory=dict,
        description="Lookup map of both one_id and readable alias -> ThreadAssetRecord across all turns",
    )
    turns: List[ThreadTurnRecord] = Field(default_factory=list)
    pending_ask_human: Optional[AskHumanRequest] = None
    pending_turn_prompt: Optional[str] = None
    total_cost_usd: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)

    def register_asset(self, record: ThreadAssetRecord) -> None:
        self.asset_registry[record.one_id] = record
        self.asset_registry[record.alias] = record
        self.asset_registry[f"turn{record.turn_index}_{record.alias}"] = record

    def build_multi_turn_context(self) -> str:
        """Compact multi-turn memory block fed into DynamicTaskPlanner on Turn 2+."""
        if not self.turns:
            return ""
        completed = sum(t.status == "completed" for t in self.turns)
        lines = [
            f"=== MULTI-TURN THREAD CONTEXT (thread_id={self.thread_id}, completed_turns={completed}) ==="
        ]
        for t in self.turns[-5:]:
            assets_str = ", ".join(
                f"{a.alias} (one_id={a.one_id}, path={a.path}, model={a.model_id})"
                for a in t.produced_assets
            ) or "(none)"
            lines.append(
                f"- Turn {t.turn_index} [{t.status}]: prompt='{t.user_prompt[:140]}' | assets: {assets_str}"
            )
            if t.blocked_tasks:
                lines.append(f"  Unfinished tasks (blocked by): {json.dumps(t.blocked_tasks, ensure_ascii=False)}")
            if t.human_answers:
                lines.append(f"  Human Clarification Answers: {json.dumps(t.human_answers, ensure_ascii=False)}")
        if self.user_overrides:
            lines.append("USER OVERRIDES (HIGHEST PRIORITY OVER REFERENCE LEDGER):")
            for ov in self.user_overrides[-5:]:
                lines.append(f"  * {ov}")
        lines.append(
            "IMPORTANT FOR MULTI-TURN FOLLOW-UPS: You may directly reference any prior turn asset's exact `path` "
            "in `edit_image`, `touch_edit`, `semantic_ocr_text_edit`, or `render_vector_overlay` without regenerating from scratch!"
        )
        return "\n".join(lines)


class ThreadSessionStore:
    """File-backed persistence for ThreadSessionState under <root>/<thread_id>/thread_state.json."""

    _SAFE_THREAD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _validated_dir(self, thread_id: str) -> Path:
        tid = (thread_id or "").strip()
        if not self._SAFE_THREAD_ID_RE.match(tid) or ".." in tid:
            raise ValueError(f"Invalid thread_id: {thread_id!r}")
        cand = (self.root / tid).resolve()
        if os.path.commonpath([str(self.root), str(cand)]) != str(self.root) or cand == self.root:
            raise ValueError(f"Unsafe thread_id path outside root: {thread_id!r}")
        return cand

    def thread_dir(self, thread_id: str) -> Path:
        d = self._validated_dir(thread_id)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def state_path(self, thread_id: str) -> Path:
        return self._validated_dir(thread_id) / "thread_state.json"

    def save(self, state: ThreadSessionState) -> Path:
        state.updated_at = utc_now_iso()
        p = self.thread_dir(state.thread_id) / "thread_state.json"
        p.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        return p

    def load(self, thread_id: str) -> ThreadSessionState:
        try:
            p = self.state_path(thread_id)
        except ValueError as exc:
            raise FileNotFoundError(str(exc)) from exc
        if not p.is_file():
            raise FileNotFoundError(f"Thread session not found: {thread_id}")
        return ThreadSessionState.model_validate_json(p.read_text(encoding="utf-8"))

    def exists(self, thread_id: str) -> bool:
        try:
            return self.state_path(thread_id).is_file()
        except ValueError:
            return False

    def list_threads(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for p in sorted(self.root.glob("*/thread_state.json")):
            try:
                st = ThreadSessionState.model_validate_json(p.read_text(encoding="utf-8"))
                out.append(
                    {
                        "thread_id": st.thread_id,
                        "status": st.status,
                        "product_key": st.product_key,
                        "turns_count": len(st.turns),
                        "total_cost_usd": st.total_cost_usd,
                        "updated_at": st.updated_at,
                    }
                )
            except Exception:
                continue
        return out


class SessionEventBus:
    """Real-time async pub/sub event bus with Server-Sent Events (SSE) formatting."""

    def __init__(self, max_history: int = 2000) -> None:
        self.max_history = max(50, int(max_history))
        self.history: List[Dict[str, Any]] = []
        self._subscribers: List[asyncio.Queue[Optional[Dict[str, Any]]]] = []

    def publish_trace(self, event: RunTraceEvent, thread_id: str = "", turn_index: int = 1) -> None:
        payload = {
            "thread_id": thread_id,
            "turn_index": turn_index,
            "step": event.step,
            "phase": event.phase,
            "event_type": event.event_type,
            "detail": event.detail,
            "timestamp": event.timestamp,
        }
        self.publish_raw(event.event_type, payload)

    def publish_raw(self, event_name: str, data: Dict[str, Any]) -> None:
        envelope = {"event": event_name, "data": data}
        self.history.append(envelope)
        if len(self.history) > self.max_history:
            del self.history[: len(self.history) - self.max_history]
        for q in list(self._subscribers):
            try:
                q.put_nowait(envelope)
            except asyncio.QueueFull:
                pass

    def close(self) -> None:
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(None)
            except asyncio.QueueFull:
                pass

    @staticmethod
    def format_sse(envelope: Dict[str, Any]) -> str:
        ev = envelope.get("event", "message")
        data_json = json.dumps(envelope.get("data", {}), ensure_ascii=False)
        return f"event: {ev}\ndata: {data_json}\n\n"

    async def subscribe_sse(self, replay_history: bool = True) -> AsyncIterator[str]:
        q: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue(maxsize=500)
        self._subscribers.append(q)
        try:
            if replay_history:
                for past in list(self.history):
                    yield self.format_sse(past)
            while True:
                item = await q.get()
                if item is None:
                    break
                yield self.format_sse(item)
        finally:
            if q in self._subscribers:
                self._subscribers.remove(q)
