"""Agents an agent calls as tools.

An agent's ``tools`` list names two kinds of thing: registered function tools,
and registered agents the agent calls as a sub-agent through the SDK's
``Agent.as_tool()``. This module holds the one resolution of that list both
agent builders share — :meth:`BaseAgentRunner.create_agent` and
:func:`create_agent_from_registry` — so a sub-agent named in ``tools`` reaches
the agent whichever path builds it, wrapped on the same terms.

Each builder builds the sub-agent its own way and adds what only it can carry:
the runner runs a declared ``as_tool_turn_budget`` as a per-run capability,
which a factory-built agent has no run to hold. Both pass the wrapped tool to
:func:`call_on_own_turn_budget`, so neither shows a sub-agent its parent's budget.
"""

import logging
from collections.abc import Mapping
from typing import Any

from agents import FunctionTool
from agents.tool_context import ToolContext

from ..core.errors import structured_tool_error
from ..core.turn_budget import TurnBudget
from ..utils.turn_budget_context import sub_agent_turn_budget_scope
from .agent_registry import AgentDefinition, AgentRegistry

logger = logging.getLogger(__name__)


def resolve_agent_tools(
    tool_names: list[str],
    function_tools: Mapping[str, Any],
    agent_registry: AgentRegistry,
) -> list[Any]:
    """Resolve an agent's declared ``tools`` into function tools and sub-agents.

    Args:
        tool_names: Tool names from an agent definition.
        function_tools: The registered function tools, by name. A name found
            here is a function tool even when an agent shares it.
        agent_registry: Where a name that is not a function tool is looked up
            as a sub-agent.

    Returns:
        One entry per resolvable name, in declared order: the function tool
        itself, or the :class:`AgentDefinition` of the sub-agent to wrap. Names
        neither registry holds are logged and skipped so one bad reference does
        not break agent creation.
    """
    resolved: list[Any] = []
    for name in tool_names:
        if name in function_tools:
            resolved.append(function_tools[name])
            continue
        sub_agent = agent_registry.get(name)
        if sub_agent is None:
            logger.warning("Tool '%s' not found in tool or agent registry", name)
            continue
        resolved.append(sub_agent)
    return resolved


def sub_agent_tool_kwargs(sub_agent: AgentDefinition) -> dict[str, Any]:
    """The ``Agent.as_tool()`` arguments a sub-agent's definition declares.

    The tool is named after the sub-agent and described by its
    ``description``; a failed call answers the parent with
    :func:`structured_tool_error`; a declared ``as_tool_parameters`` becomes
    its input schema. The turn cap is ``as_tool_turn_budget.absolute_max`` when
    a budget is declared — the hard ceiling the budget negotiates under —
    and ``as_tool_max_turns`` otherwise.

    Args:
        sub_agent: Definition of the agent being wrapped as a tool.

    Returns:
        Keyword arguments for ``as_tool()``. A builder adds the run config and
        hooks it builds for the sub-agent's own run.
    """
    kwargs: dict[str, Any] = {
        "tool_name": sub_agent.name,
        "tool_description": sub_agent.description,
        "failure_error_function": structured_tool_error,
    }
    if sub_agent.as_tool_parameters is not None:
        kwargs["parameters"] = sub_agent.as_tool_parameters

    budget = sub_agent.as_tool_turn_budget
    if budget:
        kwargs["max_turns"] = budget.absolute_max
    elif sub_agent.as_tool_max_turns is not None:
        kwargs["max_turns"] = sub_agent.as_tool_max_turns
    return kwargs


def call_on_own_turn_budget(tool: FunctionTool, budget: TurnBudget | None) -> None:
    """Have each call of a sub-agent's *tool* see *budget*, or none, not its parent's."""
    invoke = tool.on_invoke_tool

    # The SDK reads this annotation to decide which context it passes: typed as a plain
    # RunContextWrapper, the sub-agent's run would lose the tool call it answers.
    async def invoke_on_own_budget(ctx: ToolContext[Any], arguments: str) -> Any:
        with sub_agent_turn_budget_scope(ctx.context, budget):
            return await invoke(ctx, arguments)

    tool.on_invoke_tool = invoke_on_own_budget
