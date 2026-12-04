# raindrop-llamaindex

Demo page: https://pranavgudise.dev/raindrop-llamaindex/

Send LlamaIndex agent and workflow runs to Raindrop, the monitoring platform for AI agents. One setup call turns every `agent.run(...)` into one Raindrop event with the user's message, the final answer, the model, every tool call (arguments, result, error, timing), token counts, and the agent that answered.

```python
from raindrop_llamaindex import setup_llamaindex, raindrop_context

rd = setup_llamaindex()  # reads RAINDROP_WRITE_KEY

with raindrop_context(user_id="u_123", convo_id="chat_42"):
    response = await agent.run(user_msg="Is httpx safe to upgrade?")

rd.shutdown()  # before the process exits
```

Already have a `raindrop.Raindrop` client? Pass it: `setup_llamaindex(client=rd_client)`, or call `instrument(rd_client)`.

It hooks LlamaIndex's `instrumentation` dispatcher (the API LlamaIndex recommends for observability since 0.10.20), so agent runs are captured without changing agent code. The tests cover `FunctionAgent` and multi-agent `AgentWorkflow`; other agent types built on LlamaIndex workflows should work the same way but are not tested yet. Tool failures show up as tool errors in Raindrop. A failure inside the handler never breaks the agent.

## What each event carries

| Raindrop field | From LlamaIndex |
|---|---|
| `input` | `user_msg` passed to `.run()` |
| `output` | the final `AgentOutput` response |
| `model` | the LLM's `metadata.model_name` |
| `tool_calls[]` | each `call_tool` step: name, kwargs, output, `is_error`, start and end time |
| `user_id`, `convo_id`, `event`, extra properties | `raindrop_context(...)` |
| `properties` | `llm_calls`, `tool_calls`, `tool_errors`, `input_tokens`, `output_tokens`, `duration_ms`, `agent`, `error` |

## Status

Work in progress. Tests run against LlamaIndex's mock function-calling LLM and the real Raindrop SDK's event model in CI.
