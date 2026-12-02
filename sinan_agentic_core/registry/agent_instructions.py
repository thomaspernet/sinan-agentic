"""An agent's instructions, resolved against its definition.

``AgentDefinition.instructions`` is either fixed text or a callable taking
``(context, agent_def)`` — the shape :meth:`InstructionBuilder.callable`
returns, whose default sections read fields such as ``knowledge_text`` off the
definition. This module holds the one resolution of that callable both agent
builders share — :meth:`BaseAgentRunner.create_agent` and
:func:`create_agent_from_registry` — so an agent's instructions are built from
its definition whichever path builds it.

The runner resolves the instructions once, when it builds the agent for a run.
The factory builds an agent before any run exists, so it hands the SDK a
callable that resolves them when the SDK asks for the system prompt.
"""

import inspect
from collections.abc import Awaitable, Callable
from typing import Any

from agents import Agent, RunContextWrapper

from .agent_registry import AgentDefinition

SdkInstructions = Callable[[RunContextWrapper[Any], Agent[Any]], Awaitable[str]]


async def resolve_instructions(
    agent_def: AgentDefinition, ctx_wrapper: RunContextWrapper[Any]
) -> str:
    """Resolve *agent_def*'s instructions to the text the model receives.

    A callable is invoked once with ``(ctx_wrapper, agent_def)`` and its result
    awaited when awaitable — the SDK's await-by-result rule — so an ``async
    def`` builder, or a builder object with an async ``__call__``, resolves to
    its text instead of leaking a coroutine repr into the system prompt.

    Args:
        agent_def: The definition whose instructions are resolved, and the
            second argument a callable receives.
        ctx_wrapper: The run context, the first argument a callable receives.

    Returns:
        The instructions as text.
    """
    instructions = agent_def.instructions
    if callable(instructions):
        result = instructions(ctx_wrapper, agent_def)
        instructions = await result if inspect.isawaitable(result) else result
    return str(instructions)


def bind_instructions(agent_def: AgentDefinition) -> str | SdkInstructions:
    """The ``Agent(instructions=...)`` value for an agent built ahead of its run.

    Fixed text passes through. A callable is bound to *agent_def*: the SDK
    calls the returned function with ``(run_context, agent)``, and it resolves
    the instructions through :func:`resolve_instructions` with the definition
    in place of the SDK ``Agent``, which carries none of its fields.
    """
    if not callable(agent_def.instructions):
        return str(agent_def.instructions)

    async def _instructions(run_context: RunContextWrapper[Any], _agent: Agent[Any]) -> str:
        return await resolve_instructions(agent_def, run_context)

    return _instructions
