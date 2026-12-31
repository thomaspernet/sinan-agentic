"""Tests that an input guardrail receives one input format on every path.

The SDK hands an input guardrail the run input as it was prepared. A run given a
session or a conversation history prepares a list of messages, while a
sub-agent called as a tool is started on the plain string its parent wrote. One
registered guardrail therefore saw two shapes: a check written as
``"BLOCK" in value`` worked on a sub-agent and let everything through on a direct
run, and one that walks messages failed the other way.

``RunConfig.input_guardrail_input_format`` (openai-agents 0.30.0,
openai/openai-agents-python#6951) settles the format, and both run-config
builders ask for a list of messages. These tests drive the real SDK loop through
every path that starts an agent and read back what the guardrail was handed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import pytest
from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    Runner,
    input_guardrail,
)
from agents.testing import ScriptedModel, assistant_message, function_call

from sinan_agentic_core.core.base_runner import BaseAgentRunner
from sinan_agentic_core.core.run_config import build_run_config
from sinan_agentic_core.registry.agent_factory import create_agent_from_registry
from sinan_agentic_core.registry.agent_registry import AgentDefinition, AgentRegistry
from sinan_agentic_core.registry.guardrail_registry import (
    GuardrailCategory,
    GuardrailDefinition,
    GuardrailRegistry,
    get_guardrail_registry,
    register_guardrail,
)
from sinan_agentic_core.registry.tool_registry import ToolRegistry
from sinan_agentic_core.services.chat import chat, chat_streamed, chat_with_hooks
from tests.conftest import docstring_example, scripted_run
from tests.examples.conftest import isolate_registries

GUARDED_AGENT = "guarded"
PARENT_AGENT = "assistant"
GUARDRAIL_NAME = "records_input"

USER_INPUT = "weather in Paris?"
FINAL_TEXT = "It is sunny in Paris."

AS_MESSAGES = [{"role": "user", "content": USER_INPUT}]

ANSWER = [assistant_message(FINAL_TEXT)]
# The parent hands its sub-agent the very text a direct run would receive, so
# both kinds of path are held to the same expectation.
SUB_AGENT_CALL = [function_call(GUARDED_AGENT, {"input": USER_INPUT}, call_id="call-guarded")]


@pytest.fixture
def received() -> list[Any]:
    """Every input the guardrail was handed, in order."""
    return []


@pytest.fixture
def registries(received: list[Any]) -> tuple[AgentRegistry, GuardrailRegistry]:
    """A guarded agent, and a parent with no guardrail that calls it as a tool."""

    @input_guardrail
    async def records_input(ctx: Any, agent: Any, data: Any) -> GuardrailFunctionOutput:
        received.append(data)
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

    guardrails = GuardrailRegistry()
    guardrails.register(
        GuardrailDefinition(
            name=GUARDRAIL_NAME,
            description="records what it is handed",
            function=records_input,
            category=GuardrailCategory.INPUT,
        )
    )

    agents = AgentRegistry()
    agents.register(
        AgentDefinition(
            name=GUARDED_AGENT,
            description="answers questions",
            instructions="You answer questions.",
            guardrails=[GUARDRAIL_NAME],
        )
    )
    agents.register(
        AgentDefinition(
            name=PARENT_AGENT,
            description="delegates",
            instructions="You delegate.",
            tools=[GUARDED_AGENT],
        )
    )
    return agents, guardrails


@pytest.fixture
def runner(registries) -> BaseAgentRunner:
    agents, guardrails = registries
    module = "sinan_agentic_core.core.base_runner"
    with (
        patch(f"{module}.get_agent_registry", return_value=agents),
        patch(f"{module}.get_tool_registry", return_value=ToolRegistry()),
        patch(f"{module}.get_guardrail_registry", return_value=guardrails),
    ):
        return BaseAgentRunner()


@pytest.fixture
def build_scripted(registries) -> Callable[..., Any]:
    """Build an agent with the factory, its sub-agents included, on a scripted model."""
    agents, guardrails = registries
    module = "sinan_agentic_core.registry.agent_factory"

    def _build(agent_name: str, *steps: Any) -> Any:
        model = ScriptedModel(steps)

        def _create(name: str, model_override: str | None = None) -> Any:
            agent = create_agent_from_registry(name, model_override)
            agent.model = model
            return agent

        with (
            patch(f"{module}.get_agent_registry", return_value=agents),
            patch(f"{module}.get_tool_registry", return_value=ToolRegistry()),
            patch(f"{module}.get_guardrail_registry", return_value=guardrails),
            patch(f"{module}.create_agent_from_registry", _create),
        ):
            return _create(agent_name)

    return _build


# How ``execute()`` is asked for each of its three modes.
EXECUTE_MODES = [
    pytest.param({}, id="basic"),
    pytest.param({"fallback_on_overflow": True}, id="fallback"),
    pytest.param({"streaming": True}, id="streamed"),
]


class TestThroughTheRunner:
    @pytest.mark.parametrize("mode", EXECUTE_MODES)
    async def test_a_direct_run_hands_over_messages(
        self, runner, received, context, session, mode
    ) -> None:
        with scripted_run(runner, ANSWER):
            await runner.execute(GUARDED_AGENT, context, session, input_text=USER_INPUT, **mode)

        assert received == [AS_MESSAGES]

    @pytest.mark.parametrize("mode", EXECUTE_MODES)
    async def test_a_sub_agent_hands_over_messages(
        self, runner, received, context, session, mode
    ) -> None:
        with scripted_run(runner, SUB_AGENT_CALL, ANSWER, ANSWER):
            await runner.execute(PARENT_AGENT, context, session, input_text=USER_INPUT, **mode)

        assert received == [AS_MESSAGES]

    async def test_run_agent_hands_over_messages(self, runner, received, context, session) -> None:
        with scripted_run(runner, ANSWER):
            await runner.run_agent(GUARDED_AGENT, session, context, input_message=USER_INPUT)

        assert received == [AS_MESSAGES]


async def _chat(agent: Any, session: Any) -> None:
    await chat(USER_INPUT, agent=agent, session=session)


async def _chat_with_hooks(agent: Any, session: Any) -> None:
    async for _ in chat_with_hooks(USER_INPUT, agent=agent, session=session):
        pass


async def _chat_streamed(agent: Any, session: Any) -> None:
    async for _ in chat_streamed(USER_INPUT, agent=agent, session=session):
        pass


class TestThroughTheFactory:
    async def test_a_string_input_hands_over_messages(self, build_scripted, received) -> None:
        """A caller driving ``Runner`` may pass a string and no session."""
        agent = build_scripted(GUARDED_AGENT, ANSWER)

        await Runner.run(agent, USER_INPUT, run_config=build_run_config(agent))

        assert received == [AS_MESSAGES]

    async def test_a_sub_agent_hands_over_messages(self, build_scripted, received) -> None:
        agent = build_scripted(PARENT_AGENT, SUB_AGENT_CALL, ANSWER, ANSWER)

        await Runner.run(agent, USER_INPUT, run_config=build_run_config(agent))

        assert received == [AS_MESSAGES]

    @pytest.mark.parametrize("chat_turn", [_chat, _chat_with_hooks, _chat_streamed])
    @pytest.mark.parametrize(
        ("agent_name", "steps"),
        [
            pytest.param(GUARDED_AGENT, [ANSWER], id="direct"),
            pytest.param(PARENT_AGENT, [SUB_AGENT_CALL, ANSWER, ANSWER], id="sub_agent"),
        ],
    )
    async def test_a_chat_turn_hands_over_messages(
        self, build_scripted, received, session, chat_turn, agent_name, steps
    ) -> None:
        await chat_turn(build_scripted(agent_name, *steps), session)

        assert received == [AS_MESSAGES]


class TestTheDocstringExample:
    """The example an editor shows for ``register_guardrail`` runs when copied."""

    @pytest.fixture
    def agent(self, monkeypatch) -> Agent:
        """An agent guarded by the example, executed exactly as it is published."""
        isolate_registries(monkeypatch)
        exec(docstring_example(register_guardrail, "Usage:"), {})

        registry = get_guardrail_registry()
        guardrails = registry.resolve(registry.list_names()).input_guardrails
        assert len(guardrails) == 1
        return Agent(name=GUARDED_AGENT, model=ScriptedModel([ANSWER]), input_guardrails=guardrails)

    async def test_it_lets_a_question_through(self, agent) -> None:
        result = await Runner.run(agent, USER_INPUT, run_config=build_run_config(agent))

        assert result.final_output == FINAL_TEXT

    @pytest.mark.parametrize(
        "run_input",
        [
            pytest.param("  ", id="direct"),
            pytest.param([*AS_MESSAGES, {"role": "user", "content": "  "}], id="after_history"),
        ],
    )
    async def test_it_rejects_an_empty_newest_message(self, agent, run_input) -> None:
        with pytest.raises(InputGuardrailTripwireTriggered):
            await Runner.run(agent, run_input, run_config=build_run_config(agent))
