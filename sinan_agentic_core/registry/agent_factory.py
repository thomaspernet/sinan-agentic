"""Agent Factory - Build Agent instances from the registry.

Resolves an AgentDefinition + its registered tools and guardrails into a
ready-to-use OpenAI Agents SDK ``Agent`` instance.

Usage:
    from sinan_agentic_core import (
        build_error_handlers,
        build_run_config,
        create_agent_from_registry,
    )
    from agents import Runner

    agent = create_agent_from_registry("weather_assistant")
    result = await Runner.run(
        agent,
        "What's the weather?",
        run_config=build_run_config(agent),
        error_handlers=build_error_handlers(agent),
    )
"""

from typing import Any

from agents import Agent, Tool

from ..core.code_interpreter import request_code_interpreter_outputs
from ..core.model_settings import apply_declared_model_settings
from ..core.run_config import build_run_config
from .agent_instructions import bind_instructions
from .agent_registry import AgentDefinition, get_agent_registry
from .guardrail_registry import attach_tool_input_guardrails, get_guardrail_registry
from .hosted_tools import resolve_hosted_tools
from .sub_agent_tools import (
    call_on_own_turn_budget,
    resolve_agent_tools,
    sub_agent_tool_kwargs,
)
from .tool_registry import get_tool_registry


def create_agent_from_registry(
    agent_name: str,
    model_override: str | None = None,
) -> Agent:
    """Build an Agent instance from registry definitions.

    Looks up the AgentDefinition by name, binds its instructions through
    :func:`bind_instructions` — a callable is resolved against the definition,
    as ``BaseAgentRunner`` resolves it, each time the SDK asks for the system
    prompt — resolves its tool references through
    :func:`resolve_agent_tools` — a registered agent named in ``tools`` built
    here too and wrapped with ``as_tool()`` on the terms
    :func:`sub_agent_tool_kwargs` reads off its definition — its hosted tools
    (declared in ``agents.yaml`` or built in Python) through
    :func:`resolve_hosted_tools`, its handoffs through
    :meth:`AgentRegistry.resolve_handoffs` — each handed-off agent built here
    too, on its own declared model — and its guardrail references through the
    GuardrailRegistry, and returns a fully configured Agent. Each guardrail lands in the SDK slot
    its category maps to: ``input`` and ``output`` on the agent, ``tool_input``
    on the agent's local function tools. A declared ``model_retry`` policy, a
    declared ``model_timeout`` and a declared ``effort``, ``verbosity`` and
    ``reasoning_summary`` all ride on the agent's model settings, so transient
    model-API failures retry inside the SDK instead of failing the run, no
    single attempt hangs past the declared bound, and the model reasons and
    answers as declared. An agent carrying a code interpreter also asks for the
    call's outputs, so its logs and images come back on the call.

    A sub-agent declaring ``as_tool_turn_budget`` is capped at the budget's hard
    ceiling here, but the soft budget itself — its steering, its
    ``request_extension`` tool and its turn counting — is a per-run capability,
    so it runs only under ``BaseAgentRunner``. A sub-agent built here is
    therefore shown no budget, not even its parent's when the caller runs the
    parent with one.

    NOTE: run-level settings are not wired here — they belong to the run, not
    the agent, so a caller driving ``Runner`` themselves passes them in.
    ``build_run_config(agent)`` carries them — its own docstring is where the
    set is enumerated. Three are worth naming here because they are silent when
    missed. The ``pre_approval_tool_input_guardrails`` setting: declared
    tool-input guardrails still run before their tool executes, but without it
    they run after the SDK emits a pending human-approval interruption rather
    than before it (``openai-agents`` 0.20.0,
    ``agents.run_internal.tool_execution``). The ``input_guardrail_input_format``
    setting: without it a declared input guardrail receives a plain string
    whenever the run is started on one, instead of the list of messages it
    receives everywhere else. And a declared
    ``tool_output_trim``, which it reads off the definition registered under
    the agent's name, since the SDK installs the trimming filter through
    ``RunConfig`` and there is no slot for it on the agent. A caller running
    capabilities passes them to ``build_run_config`` as well, so their
    fragments reach the model the way the runner's own paths deliver them.
    ``build_error_handlers(agent)`` carries the ``invalid_final_output``
    handler, which re-parses a structured payload the model wrapped in prose or
    a code fence instead of failing the run. It reads the decision from two
    places: ``Agent.output_type``, which this factory does not set from the
    definition's ``output_dataclass``, so it returns ``None`` until the caller
    gives the agent an output type; and a declared ``invalid_output_recovery:
    false``, which it reads off the definition registered under the agent's
    name, since the flag has no slot on the agent either. Both return ``None``
    when nothing differs from the SDK defaults, which ``Runner.run()`` accepts.
    Consumers that do not drive ``Runner`` themselves need neither call:
    ``BaseAgentRunner.execute()`` and the chat service set both automatically.

    Args:
        agent_name: Name of a previously registered agent.
        model_override: Use a different model than the one in the definition.

    Returns:
        A configured ``Agent`` ready for ``Runner.run()``.

    Raises:
        ValueError: If the agent name is not found in the registry.

    Example::

        from sinan_agentic_core import (
            build_error_handlers,
            build_run_config,
            create_agent_from_registry,
        )
        from agents import Runner

        agent = create_agent_from_registry("my_agent")
        result = await Runner.run(
            agent,
            "Hello!",
            run_config=build_run_config(agent),
            error_handlers=build_error_handlers(agent),
        )
    """
    agent_registry = get_agent_registry()
    tool_registry = get_tool_registry()
    guardrail_registry = get_guardrail_registry()

    agent_def = agent_registry.get(agent_name)
    if not agent_def:
        available = agent_registry.list_all()
        raise ValueError(f"Agent '{agent_name}' not found. Available: {available}")

    guardrails = guardrail_registry.resolve(agent_def.guardrails)
    tools = attach_tool_input_guardrails(
        [
            *(
                _wrap_sub_agent(entry) if isinstance(entry, AgentDefinition) else entry
                for entry in resolve_agent_tools(
                    agent_def.tools, tool_registry.get_all_functions(), agent_registry
                )
            ),
            *resolve_hosted_tools(agent_def.hosted_tools),
        ],
        guardrails.tool_input_guardrails,
    )

    agent_kwargs: dict[str, Any] = {
        "name": agent_def.name,
        "instructions": bind_instructions(agent_def),
        "model": model_override or agent_def.model,
        "tools": tools,
        "input_guardrails": guardrails.input_guardrails,
        "output_guardrails": guardrails.output_guardrails,
        "handoffs": [
            create_agent_from_registry(handoff_name)
            for handoff_name in agent_registry.resolve_handoffs(agent_def.handoffs)
        ],
    }

    model_settings = apply_declared_model_settings(
        model_retry=agent_def.model_retry,
        model_timeout=agent_def.model_timeout,
        effort=agent_def.effort,
        verbosity=agent_def.verbosity,
        reasoning_summary=agent_def.reasoning_summary,
    )
    model_settings = request_code_interpreter_outputs(model_settings, tools)
    if model_settings is not None:
        agent_kwargs["model_settings"] = model_settings

    return Agent(**agent_kwargs)


def _wrap_sub_agent(sub_agent: AgentDefinition) -> Tool:
    """Build *sub_agent* here and wrap it as a tool its parent can call.

    The sub-agent runs on the arguments :func:`sub_agent_tool_kwargs` reads off
    its definition and on the run config :func:`build_run_config` derives for
    it, so its own guardrails and tool-output trimming apply inside the call.
    A sub-agent that has a run config runs on it in place of its parent's.
    It runs no soft turn budget, so each call hides its parent's from it.
    """
    as_tool_kwargs = sub_agent_tool_kwargs(sub_agent)
    tool_agent = create_agent_from_registry(sub_agent.name)
    run_config = build_run_config(tool_agent)
    if run_config is not None:
        as_tool_kwargs["run_config"] = run_config
    tool = tool_agent.as_tool(**as_tool_kwargs)
    call_on_own_turn_budget(tool, None)
    return tool
