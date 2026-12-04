from __future__ import annotations

import contextvars
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator, Optional

from pydantic import PrivateAttr

from llama_index.core.instrumentation import get_dispatcher
from llama_index.core.instrumentation.event_handlers import BaseEventHandler
from llama_index.core.instrumentation.events import BaseEvent
from llama_index.core.instrumentation.events.llm import LLMChatEndEvent
from llama_index.core.instrumentation.span import SimpleSpan
from llama_index.core.instrumentation.span_handlers import BaseSpanHandler

_ctx: contextvars.ContextVar[dict] = contextvars.ContextVar("raindrop_llamaindex_ctx", default={})


@contextmanager
def raindrop_context(*, user_id: str | None = None, convo_id: str | None = None,
                     event: str | None = None, properties: dict | None = None) -> Iterator[None]:
    """Attach the end user, conversation and extra properties to runs started inside."""
    token = _ctx.set({**_ctx.get(), **{k: v for k, v in dict(
        user_id=user_id, convo_id=convo_id, event=event, properties=properties).items() if v is not None}})
    try:
        yield
    finally:
        _ctx.reset(token)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _text(msg: Any) -> str:
    if msg is None:
        return ""
    if isinstance(msg, str):
        return msg
    content = getattr(msg, "content", None)
    if content is not None:
        return str(content)
    return str(msg)


@dataclass
class _Run:
    span_id: str
    started_at: datetime
    context: dict
    input: str = ""
    output: str = ""
    model: Optional[str] = None
    tool_calls: list[dict] = field(default_factory=list)
    open_tools: dict[str, dict] = field(default_factory=dict)
    agents: list[str] = field(default_factory=list)
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


def _usage(response: Any) -> tuple[int, int]:
    raw = getattr(response, "raw", None)
    usage = None
    if isinstance(raw, dict):
        usage = raw.get("usage")
    elif raw is not None:
        usage = getattr(raw, "usage", None)
    if usage is None:
        return 0, 0
    get = usage.get if isinstance(usage, dict) else (lambda k, d=0: getattr(usage, k, d))
    i = get("input_tokens", 0) or get("prompt_tokens", 0) or 0
    o = get("output_tokens", 0) or get("completion_tokens", 0) or 0
    return int(i or 0), int(o or 0)


class RaindropLlamaIndex:
    """Collects one Raindrop event per top-level LlamaIndex run.

    Register with `instrument(client)`, which wires a span handler and an
    event handler on LlamaIndex's root dispatcher to this object.
    """

    def __init__(self, client: Any, default_user_id: str = "anonymous", default_event: str = "agent_run"):
        self.client = client
        self.default_user_id = default_user_id
        self.default_event = default_event
        self.default_convo_id: str | None = None
        self._runs: dict[str, _Run] = {}
        self._root_of: dict[str, str] = {}
        self._lock = threading.Lock()
        self.span_handler = _SpanHandler()
        self.span_handler._t = self
        self.event_handler = _EventHandler()
        self.event_handler._t = self

    # ---- spans -------------------------------------------------------
    def on_enter(self, id_: str, bound_args: Any, instance: Optional[Any] = None,
                 parent_span_id: Optional[str] = None, tags: Optional[dict] = None, **kw: Any) -> None:
        with self._lock:
            root = self._root_of.get(parent_span_id) if parent_span_id else None
            if root is None and parent_span_id is None and id_.split("-")[0].endswith(".run"):
                root = id_
                run = _Run(span_id=id_, started_at=_now(), context=dict(_ctx.get()))
                start = bound_args.arguments.get("start_event")
                kwargs = bound_args.arguments.get("kwargs") or {}
                user_msg = getattr(start, "user_msg", None) if start is not None else kwargs.get("user_msg")
                run.input = _text(user_msg)
                self._runs[id_] = run
            if root is not None:
                self._root_of[id_] = root
                run = self._runs.get(root)
                name = id_.split("-")[0]
                if run is not None:
                    if instance is not None and hasattr(instance, "metadata") and name.endswith("chat"):
                        model = getattr(getattr(instance, "metadata", None), "model_name", None)
                        run.model = model or run.model
                    if name.endswith(".call_tool"):
                        ev = bound_args.arguments.get("ev")
                        if ev is not None and hasattr(ev, "tool_name"):
                            run.open_tools[id_] = {
                                "name": ev.tool_name,
                                "arguments": getattr(ev, "tool_kwargs", None),
                                "call_id": getattr(ev, "tool_id", None) or None,
                                "started_at": _now(),
                            }
        return None

    def _close(self, id_: str, result: Any, err: Optional[BaseException]) -> None:
        with self._lock:
            # keep the span -> run mapping until the run ends: streaming LLM
            # spans exit before their end event fires
            root = self._root_of.get(id_)
            run = self._runs.get(root) if root else None
            if run is None:
                return
            call = run.open_tools.pop(id_, None)
            if call is not None:
                out = getattr(result, "tool_output", None)
                is_error = err is not None or bool(getattr(out, "is_error", False))
                content = _text(out) if out is not None else None
                call.update(ended_at=_now(), result=content, status="error" if is_error else "ok",
                            error=(str(err) if err else content) if is_error else None)
                run.tool_calls.append(call)
                return
            if id_ != root:
                return
            del self._runs[root]
            for k in [k for k, v in self._root_of.items() if v == root]:
                del self._root_of[k]
        # root closed: build and send outside the lock
        stop_result = getattr(result, "result", result)
        response = getattr(stop_result, "response", stop_result)
        agent = getattr(stop_result, "current_agent_name", None)
        if agent and agent not in run.agents:
            run.agents.append(agent)
        run.output = _text(response) if err is None else ""
        self._send(run, err)

    # ---- events ------------------------------------------------------
    def on_event(self, event: BaseEvent) -> None:
        if not isinstance(event, LLMChatEndEvent):
            return
        with self._lock:
            root = self._root_of.get(event.span_id or "")
            run = self._runs.get(root) if root else None
            if run is None:
                return
            run.llm_calls += 1
            i, o = _usage(event.response)
            run.input_tokens += i
            run.output_tokens += o

    # ---- send --------------------------------------------------------
    def _send(self, run: _Run, err: Optional[BaseException]) -> None:
        ctx = run.context
        props: dict[str, Any] = {
            "framework": "llamaindex",
            "llm_calls": run.llm_calls,
            "tool_calls": len(run.tool_calls),
            "tool_errors": sum(1 for c in run.tool_calls if c["status"] == "error"),
            "duration_ms": int((_now() - run.started_at).total_seconds() * 1000),
        }
        if run.input_tokens or run.output_tokens:
            props.update(input_tokens=run.input_tokens, output_tokens=run.output_tokens)
        if run.agents:
            props["agent"] = ",".join(run.agents)
        if err is not None:
            props["error"] = f"{type(err).__name__}: {err}"[:500]
        props.update(ctx.get("properties") or {})
        self.client.track_ai(
            user_id=ctx.get("user_id") or self.default_user_id,
            event=ctx.get("event") or self.default_event,
            event_id=str(uuid.uuid4()),
            model=run.model,
            input=run.input,
            output=run.output,
            convo_id=ctx.get("convo_id") or self.default_convo_id,
            properties=props,
            timestamp=run.started_at.isoformat(),
            tool_calls=run.tool_calls or None,
        )

    def flush(self) -> Any:
        return self.client.flush() if hasattr(self.client, "flush") else None

    def shutdown(self) -> Any:
        return self.client.shutdown() if hasattr(self.client, "shutdown") else None


class _SpanHandler(BaseSpanHandler[SimpleSpan]):
    _t: Any = PrivateAttr(default=None)

    @classmethod
    def class_name(cls) -> str:
        return "RaindropSpanHandler"

    def new_span(self, id_: str, bound_args: Any, instance: Optional[Any] = None,
                 parent_span_id: Optional[str] = None, tags: Optional[dict] = None, **kw: Any) -> Optional[SimpleSpan]:
        try:
            self._t.on_enter(id_, bound_args, instance, parent_span_id, tags)
        except Exception:  # never break the user's agent
            pass
        return SimpleSpan(id_=id_, parent_id=parent_span_id, tags=tags or {})

    def prepare_to_exit_span(self, id_: str, bound_args: Any, instance: Optional[Any] = None,
                             result: Optional[Any] = None, **kw: Any) -> None:
        try:
            self._t._close(id_, result=result, err=None)
        except Exception:
            pass
        return None

    def prepare_to_drop_span(self, id_: str, bound_args: Any, instance: Optional[Any] = None,
                             err: Optional[BaseException] = None, **kw: Any) -> None:
        try:
            self._t._close(id_, result=None, err=err)
        except Exception:
            pass
        return None


class _EventHandler(BaseEventHandler):
    _t: Any = PrivateAttr(default=None)

    @classmethod
    def class_name(cls) -> str:
        return "RaindropEventHandler"

    def handle(self, event: BaseEvent, **kw: Any) -> None:
        try:
            self._t.on_event(event)
        except Exception:
            pass


def instrument(client: Any, *, default_user_id: str = "anonymous", default_event: str = "agent_run") -> RaindropLlamaIndex:
    """Register the handler on LlamaIndex's root dispatcher. Safe to call once per process."""
    handler = RaindropLlamaIndex(client, default_user_id=default_user_id, default_event=default_event)
    d = get_dispatcher()
    d.add_span_handler(handler.span_handler)
    d.add_event_handler(handler.event_handler)
    return handler


def setup_llamaindex(api_key: str | None = None, *, user_id: str | None = None, convo_id: str | None = None,
                     project_id: str | None = None, event: str = "agent_run", client: Any = None) -> RaindropLlamaIndex:
    """One-call setup in the style of Raindrop's other framework integrations.

    Creates a Raindrop client (write key from ``api_key`` or RAINDROP_WRITE_KEY)
    unless ``client`` is given, and instruments LlamaIndex. ``user_id`` and
    ``convo_id`` are defaults; ``raindrop_context`` overrides them per request.
    Call ``.shutdown()`` on the returned object before the process exits.
    """
    if client is None:
        import os

        from raindrop import Raindrop

        client = Raindrop(api_key=api_key or os.environ["RAINDROP_WRITE_KEY"], project_id=project_id)
    handler = instrument(client, default_user_id=user_id or "anonymous", default_event=event)
    handler.default_convo_id = convo_id
    return handler
