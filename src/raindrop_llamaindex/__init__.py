"""Send LlamaIndex agent runs to Raindrop.

    from raindrop import Raindrop
    from raindrop_llamaindex import instrument, raindrop_context

    instrument(Raindrop(api_key=...))
    with raindrop_context(user_id="u_123", convo_id="chat_42"):
        response = await agent.run(user_msg="...")

Each top-level agent or workflow run becomes one Raindrop event: the user's
message, the final answer, the model, every tool call (arguments, result,
error, timing), token counts, and which agent answered in a multi-agent
workflow.
"""
from .handler import RaindropLlamaIndex, instrument, raindrop_context, setup_llamaindex

__all__ = ["RaindropLlamaIndex", "instrument", "raindrop_context", "setup_llamaindex"]
__version__ = "0.1.0"
