import asyncio

import pytest
from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent
from llama_index.core.base.llms.types import ChatMessage, MessageRole, ToolCallBlock
from llama_index.core.instrumentation import get_dispatcher
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.tools import FunctionTool

from raindrop_llamaindex import instrument, raindrop_context


class FakeRaindrop:
    def __init__(self):
        self.events = []

    def track_ai(self, **kw):
        self.events.append(kw)
        return kw["event_id"]


@pytest.fixture
def rd():
    client = FakeRaindrop()
    h = instrument(client)
    yield client
    d = get_dispatcher()
    d.span_handlers.remove(h.span_handler)
    d.event_handlers.remove(h.event_handler)


def scripted(calls):
    """LLM that makes the given tool calls in order, then answers."""
    def gen(messages, **kw):
        n = sum(1 for m in messages if m.role == MessageRole.TOOL)
        if n < len(calls):
            name, args = calls[n]
            return ChatMessage(role="assistant", blocks=[ToolCallBlock(tool_call_id=f"t{n}", tool_name=name, tool_kwargs=args)])
        return ChatMessage(role="assistant", content=f"answer after {n} tools")
    return MockFunctionCallingLLM(response_generator=gen, is_chat_model=True)


def lookup(q: str) -> str:
    """Look up a package."""
    if q == "missing":
        raise ValueError("package not found")
    return f"found {q}"


TOOLS = [FunctionTool.from_defaults(lookup)]


def run(agent, msg, **ctx):
    async def go():
        with raindrop_context(**ctx):
            return await agent.run(user_msg=msg)
    return asyncio.run(go())


def test_one_event_per_run_with_tools(rd):
    agent = FunctionAgent(tools=TOOLS, llm=scripted([("lookup", {"q": "a"}), ("lookup", {"q": "b"})]))
    run(agent, "find a and b", user_id="u_1", convo_id="c_1")
    assert len(rd.events) == 1
    e = rd.events[0]
    assert e["user_id"] == "u_1" and e["convo_id"] == "c_1"
    assert e["input"] == "find a and b"
    assert e["output"] == "answer after 2 tools"
    assert [c["name"] for c in e["tool_calls"]] == ["lookup", "lookup"]
    assert [c["arguments"] for c in e["tool_calls"]] == [{"q": "a"}, {"q": "b"}]
    assert all(c["status"] == "ok" for c in e["tool_calls"])
    assert e["tool_calls"][0]["result"] == "found a"
    assert e["tool_calls"][0]["started_at"] <= e["tool_calls"][0]["ended_at"]
    assert e["properties"]["llm_calls"] == 3
    assert e["properties"]["framework"] == "llamaindex"


def test_tool_error_is_marked(rd):
    agent = FunctionAgent(tools=TOOLS, llm=scripted([("lookup", {"q": "missing"})]))
    run(agent, "find missing")
    c = rd.events[0]["tool_calls"][0]
    assert c["status"] == "error"
    assert "package not found" in c["error"]
    assert rd.events[0]["properties"]["tool_errors"] == 1
    assert rd.events[0]["user_id"] == "anonymous"


def test_no_tools_no_tool_calls(rd):
    agent = FunctionAgent(tools=TOOLS, llm=scripted([]))
    run(agent, "hello")
    assert rd.events[0]["tool_calls"] is None
    assert rd.events[0]["output"] == "answer after 0 tools"


def test_concurrent_runs_stay_separate(rd):
    a1 = FunctionAgent(tools=TOOLS, llm=scripted([("lookup", {"q": "x"})]))
    a2 = FunctionAgent(tools=TOOLS, llm=scripted([("lookup", {"q": "y"}), ("lookup", {"q": "z"})]))

    async def go():
        async def one(agent, msg, uid):
            with raindrop_context(user_id=uid):
                return await agent.run(user_msg=msg)
        await asyncio.gather(one(a1, "x?", "u_x"), one(a2, "yz?", "u_y"))
    asyncio.run(go())
    by_user = {e["user_id"]: e for e in rd.events}
    assert len(by_user["u_x"]["tool_calls"]) == 1
    assert len(by_user["u_y"]["tool_calls"]) == 2
    assert by_user["u_y"]["input"] == "yz?"


def test_multi_agent_records_agent_name(rd):
    agent = FunctionAgent(name="support", description="support agent", tools=TOOLS, llm=scripted([("lookup", {"q": "a"})]))
    wf = AgentWorkflow(agents=[agent], root_agent="support")
    run(wf, "find a")
    assert rd.events[0]["properties"]["agent"] == "support"
    assert rd.events[0]["output"] == "answer after 1 tools"


def test_context_properties_merge(rd):
    agent = FunctionAgent(tools=TOOLS, llm=scripted([]))
    run(agent, "hi", properties={"plan": "pro"}, event="support_chat")
    assert rd.events[0]["event"] == "support_chat"
    assert rd.events[0]["properties"]["plan"] == "pro"


def test_payload_validates_against_real_sdk(monkeypatch):
    """Our kwargs pass the Raindrop SDK's own event model; nothing leaves the process."""
    import raindrop.analytics as an
    from raindrop import Raindrop

    queued = []
    monkeypatch.setattr(an, "save_to_buffer", lambda ev, state=None: queued.append(ev))
    client = Raindrop(api_key="test-key")
    h = instrument(client)
    try:
        agent = FunctionAgent(tools=TOOLS, llm=scripted([("lookup", {"q": "a"}), ("lookup", {"q": "missing"})]))
        run(agent, "find", user_id="u_9", convo_id="c_9")
    finally:
        d = get_dispatcher()
        d.span_handlers.remove(h.span_handler)
        d.event_handlers.remove(h.event_handler)
    assert len(queued) == 1
    data = queued[0]["data"]
    assert data["user_id"] == "u_9" and data["event"] == "agent_run"
    tc = data["ai_data"]["tool_calls"]
    assert [t["status"] for t in tc] == ["ok", "error"]
    assert data["ai_data"]["convo_id"] == "c_9"


def test_setup_defaults_and_shutdown():
    from raindrop_llamaindex import setup_llamaindex

    class C(FakeRaindrop):
        closed = False

        def shutdown(self):
            self.closed = True

    client = C()
    h = setup_llamaindex(client=client, user_id="acct_7", convo_id="thread_1", event="support")
    try:
        run(FunctionAgent(tools=TOOLS, llm=scripted([])), "hi")
        run(FunctionAgent(tools=TOOLS, llm=scripted([])), "hi again", user_id="u_override")
    finally:
        h.shutdown()
        d = get_dispatcher()
        d.span_handlers.remove(h.span_handler)
        d.event_handlers.remove(h.event_handler)
    a, b = client.events
    assert (a["user_id"], a["convo_id"], a["event"]) == ("acct_7", "thread_1", "support")
    assert b["user_id"] == "u_override"
    assert client.closed
