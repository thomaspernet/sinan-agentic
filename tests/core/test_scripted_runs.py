"""End-to-end runs of ``BaseAgentRunner`` against the SDK's scripted model.

Every other runner test replaces ``agents.Runner`` with a mock and asserts
against a result object the test built itself, so the seam this framework owns
— how the runner hands the SDK its agent, hooks, run config, turn ceiling and
error handlers — never executes. These tests keep the real ``Runner`` and swap
only the model, so a kwarg the SDK stopped accepting or a ``RunConfig`` field
that moved fails here instead of passing green.

``ScriptedModel`` records each call at the provider-neutral ``Model`` boundary,
which is what makes the assertions possible: the resolved ``ModelSettings``,
the advertised tools and the assembled input are read back from what the SDK
actually sent, not from a captured kwarg.
"""

import asyncio
import json
import logging
from dataclasses import replace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from agents import (
    Agent,
    MaxTurnsExceeded,
    ModelBehaviorError,
    RunInputQueue,
    Runner,
    function_tool,
)
from agents.testing import (
    ScriptedModel,
    UnconsumedModelSteps,
    assistant_message,
    function_call,
)
from pydantic import BaseModel

from sinan_agentic_core.core.base_runner import BaseAgentRunner
from sinan_agentic_core.core.capabilities.steering import STEERING_ITEM_ROLE
from sinan_agentic_core.core.model_retry import ModelRetryConfig
from sinan_agentic_core.core.run_config import build_run_config
from sinan_agentic_core.core.tool_error_recovery import ToolErrorRecovery
from sinan_agentic_core.core.turn_budget import TurnBudget
from sinan_agentic_core.core.usage import completion_usage_record
from sinan_agentic_core.instructions import InstructionBuilder
from sinan_agentic_core.registry.agent_factory import create_agent_from_registry
from sinan_agentic_core.registry.agent_registry import AgentDefinition, AgentRegistry
from sinan_agentic_core.registry.guardrail_registry import GuardrailRegistry
from sinan_agentic_core.registry.tool_registry import ToolDefinition, ToolRegistry
from sinan_agentic_core.services import chat, chat_streamed, chat_with_hooks
from sinan_agentic_core.session.agent_session import AgentSession
from sinan_agentic_core.utils import get_turn_budget, set_turn_budget
from tests.conftest import make_completion_usage, scripted_run

WEATHER_CALL_ID = "call-weather"
FAILING_CALL_ID = "call-failing"
TOOL_FAILURE = json.dumps({"error": "upstream is down"})
PERSONA = "You answer questions."

EXECUTE_MODES = [
    pytest.param({}, id="basic"),
    pytest.param({"fallback_on_overflow": True}, id="fallback"),
    pytest.param({"streaming": True}, id="streaming"),
]


def _steering_text(call) -> str:
    """The steering item's text from a recorded model call, or "" when absent.

    A call the capabilities had nothing to say on carries no steering item, so a
    test asserting a fragment is *absent* reads an empty string rather than an
    item that is not there.
    """
    trailing = call.input[-1] if call.input else {}
    if trailing.get("role") != STEERING_ITEM_ROLE:
        return ""
    return str(trailing["content"])


async def _rescued_run(runner, context, session):
    """Overflow a real run into a rescue call whose provider reports no usage."""
    completion = Mock(usage=None)
    completion.choices = [Mock()]
    completion.choices[0].message.content = "Rescued answer"

    client = AsyncMock()
    client.chat.completions.create = AsyncMock(return_value=completion)
    client.with_options = Mock(return_value=client)

    with (
        scripted_run(
            runner,
            [function_call("weather", {"city": "Paris"}, call_id=WEATHER_CALL_ID)],
        ),
        patch("sinan_agentic_core.core.base_runner.resolve_openai_client", return_value=client),
    ):
        return await runner.execute(
            "assistant",
            context,
            session,
            fallback_on_overflow=True,
            max_turns=1,
            input_text="weather?",
        )


def _give_tool(runner, body):
    """Replace the ``weather`` tool with one that runs *body* in the middle of a run."""

    @function_tool
    async def delegate() -> str:
        """Hand part of the work over."""
        await body()
        return "delegated"

    runner.tool_map["weather"] = delegate


class BudgetAwareBuilder(InstructionBuilder):
    """Instructions whose default sections include the budget the context carries."""

    def persona(self) -> str:
        return PERSONA


async def _chat_answer(message, **kwargs):
    """Answer one turn with ``chat()``."""
    result = await chat(message, **kwargs)
    assert result["success"], result
    return result["response"]


def _chat_streamed_with_queue(message, **kwargs):
    """Stream one turn with ``chat_streamed()``, open to messages while it runs."""
    return chat_streamed(message, input_queue=RunInputQueue(), **kwargs)


def _read_to_the_end(stream):
    """Answer one turn with the chat generator *stream*."""

    async def answer(message, **kwargs):
        events = [event async for event in stream(message, **kwargs)]
        assert events[-1]["event"] == "answer", events
        return events[-1]["data"]["response"]

    return answer


CHAT_STREAMS = {
    "chat_with_hooks": chat_with_hooks,
    "chat_streamed": chat_streamed,
    "chat_streamed_with_queue": _chat_streamed_with_queue,
}
CHAT_ANSWERS = {
    "chat": _chat_answer,
    **{name: _read_to_the_end(stream) for name, stream in CHAT_STREAMS.items()},
}
# The events a chat generator yields as a tool starts.
TOOL_START_EVENTS = {"tool_start", "tool_call"}

each_chat_stream = pytest.mark.parametrize("stream", CHAT_STREAMS.values(), ids=CHAT_STREAMS)
each_chat_answer = pytest.mark.parametrize("answer", CHAT_ANSWERS.values(), ids=CHAT_ANSWERS)


class Extraction(BaseModel):
    """Structured output for the agents that declare one."""

    answer: str


@function_tool
def weather(city: str) -> str:
    """Report the weather in a city."""
    return f"sunny in {city}"


@function_tool
def failing_lookup(city: str) -> str:
    """Return the error payload the recovery capability tracks."""
    return TOOL_FAILURE


@pytest.fixture
def runner():
    """A runner over agents covering each seam these tests drive."""
    agent_reg = AgentRegistry()
    tool_reg = ToolRegistry()
    guardrail_reg = GuardrailRegistry()

    tool_reg.register(ToolDefinition(name="weather", function=weather, description="weather"))
    tool_reg.register(
        ToolDefinition(name="failing_lookup", function=failing_lookup, description="fails")
    )

    agent_reg.register(
        AgentDefinition(
            name="assistant",
            description="answers questions",
            instructions="You answer questions.",
            tools=["weather", "failing_lookup"],
        )
    )
    agent_reg.register(
        AgentDefinition(
            name="bounded_assistant",
            description="answers under a bound",
            instructions="You answer questions.",
            model_timeout=30.0,
            model_retry=ModelRetryConfig(max_retries=4),
        )
    )
    agent_reg.register(
        AgentDefinition(
            name="extractor",
            description="extracts structured data",
            instructions="You extract data.",
            output_dataclass=Extraction,
        )
    )
    agent_reg.register(
        AgentDefinition(
            name="strict_extractor",
            description="extracts structured data without recovery",
            instructions="You extract data.",
            output_dataclass=Extraction,
            invalid_output_recovery=False,
        )
    )

    with (
        patch("sinan_agentic_core.core.base_runner.get_agent_registry", return_value=agent_reg),
        patch("sinan_agentic_core.core.base_runner.get_tool_registry", return_value=tool_reg),
        patch(
            "sinan_agentic_core.core.base_runner.get_guardrail_registry", return_value=guardrail_reg
        ),
    ):
        return BaseAgentRunner()


# ------------------------------------------------------------------ #
# execute() — basic branch
# ------------------------------------------------------------------ #


class TestBasicBranchRunsForReal:
    async def test_a_tool_calling_run_returns_the_models_final_text(self, runner, context, session):
        """Two model calls, one real tool execution, one real session."""
        with scripted_run(
            runner,
            [function_call("weather", {"city": "Paris"}, call_id=WEATHER_CALL_ID)],
            [assistant_message("It is sunny in Paris.")],
        ):
            result = await runner.execute("assistant", context, session, input_text="weather?")

        assert result == "It is sunny in Paris."

    async def test_the_tool_result_reaches_the_next_model_call(self, runner, context, session):
        """The runner's tools run through the SDK, so their output lands in the input."""
        with scripted_run(
            runner,
            [function_call("weather", {"city": "Paris"}, call_id=WEATHER_CALL_ID)],
            [assistant_message("It is sunny in Paris.")],
        ) as model:
            await runner.execute("assistant", context, session, input_text="weather?")

        outputs = [
            item["output"]
            for item in model.last_call.input
            if isinstance(item, dict) and item.get("type") == "function_call_output"
        ]
        assert outputs == ["sunny in Paris"]

    async def test_the_declared_tools_are_advertised_to_the_model(self, runner, context, session):
        """``_build_tools`` output reaches the model boundary, not just an agent kwarg."""
        with scripted_run(runner, [assistant_message("done")]) as model:
            await runner.execute("assistant", context, session, input_text="hello")

        assert [tool.name for tool in model.first_call.tools] == ["weather", "failing_lookup"]

    async def test_usage_is_aggregated_from_the_real_run(self, runner, context, session):
        with scripted_run(
            runner,
            [function_call("weather", {"city": "Paris"}, call_id=WEATHER_CALL_ID)],
            [assistant_message("It is sunny in Paris.")],
        ):
            await runner.execute("assistant", context, session, input_text="weather?")

        assert runner.last_usage["requests"] == 2

    async def test_a_run_that_stops_early_fails_instead_of_passing(self, runner, context, session):
        """``UnconsumedModelSteps`` is what makes a missing second call visible."""
        with pytest.raises(UnconsumedModelSteps):
            with scripted_run(
                runner,
                [assistant_message("done")],
                [assistant_message("never reached")],
            ):
                await runner.execute("assistant", context, session, input_text="hello")


# ------------------------------------------------------------------ #
# Declared model settings reaching the model boundary
# ------------------------------------------------------------------ #


class TestDeclaredModelSettingsReachTheModel:
    """``model_timeout`` and ``model_retry`` are only real if the model sees them."""

    async def test_the_declared_bound_reaches_the_model_call(self, runner, context, session):
        with scripted_run(runner, [assistant_message("done")]) as model:
            await runner.execute("bounded_assistant", context, session, input_text="hello")

        assert model.last_call.model_settings.timeout == 30.0

    async def test_the_declared_retry_policy_reaches_the_model_call(self, runner, context, session):
        with scripted_run(runner, [assistant_message("done")]) as model:
            await runner.execute("bounded_assistant", context, session, input_text="hello")

        assert model.last_call.model_settings.retry.max_retries == 4

    async def test_an_agent_declaring_neither_leaves_both_unset(self, runner, context, session):
        with scripted_run(runner, [assistant_message("done")]) as model:
            await runner.execute("assistant", context, session, input_text="hello")

        assert model.last_call.model_settings.timeout is None
        assert model.last_call.model_settings.retry is None


# ------------------------------------------------------------------ #
# Turn budget
# ------------------------------------------------------------------ #


class TestTurnBudgetOnARealRun:
    async def test_the_budget_counts_the_turns_the_sdk_actually_ran(self, runner, context, session):
        budget = TurnBudget(default_turns=5, absolute_max=5)

        with scripted_run(
            runner,
            [function_call("weather", {"city": "Paris"}, call_id=WEATHER_CALL_ID)],
            [assistant_message("It is sunny in Paris.")],
        ):
            await runner.execute(
                "assistant", context, session, turn_budget=budget, input_text="weather?"
            )

        assert budget.turns_used == 2

    async def test_the_budget_section_reaches_the_next_model_call(self, runner, context, session):
        """The steering item is rebuilt per call, so the model sees the count."""
        budget = TurnBudget(default_turns=5, absolute_max=5)

        with scripted_run(
            runner,
            [function_call("weather", {"city": "Paris"}, call_id=WEATHER_CALL_ID)],
            [assistant_message("It is sunny in Paris.")],
        ) as model:
            await runner.execute(
                "assistant", context, session, turn_budget=budget, input_text="weather?"
            )

        assert "remaining" in _steering_text(model.last_call)

    async def test_the_absolute_max_is_the_ceiling_the_sdk_enforces(self, runner, context, session):
        """The budget's hardest ceiling becomes the SDK's ``max_turns``."""
        budget = TurnBudget(default_turns=1, absolute_max=1)

        with scripted_run(
            runner,
            [function_call("weather", {"city": "Paris"}, call_id=WEATHER_CALL_ID)],
        ):
            with pytest.raises(MaxTurnsExceeded):
                await runner.execute(
                    "assistant",
                    context,
                    session,
                    turn_budget=budget,
                    max_turns=10,
                    input_text="weather?",
                )


# ------------------------------------------------------------------ #
# Tool error recovery
# ------------------------------------------------------------------ #


class TestToolErrorRecoveryOnARealRun:
    async def test_the_capability_records_an_error_the_sdk_reported(self, runner, context, session):
        """``on_tool_end`` fires through the SDK's own hook chain."""
        recovery = ToolErrorRecovery()

        with scripted_run(
            runner,
            [function_call("failing_lookup", {"city": "Paris"}, call_id=FAILING_CALL_ID)],
            [assistant_message("I could not reach the service.")],
        ):
            await runner.execute(
                "assistant", context, session, error_recovery=recovery, input_text="weather?"
            )

        assert recovery.has_errors

    async def test_the_recovery_section_reaches_the_next_model_call(self, runner, context, session):
        """The point of tracking the error is telling the model about it."""
        recovery = ToolErrorRecovery()

        with scripted_run(
            runner,
            [function_call("failing_lookup", {"city": "Paris"}, call_id=FAILING_CALL_ID)],
            [assistant_message("I could not reach the service.")],
        ) as model:
            await runner.execute(
                "assistant", context, session, error_recovery=recovery, input_text="weather?"
            )

        assert "Tool Error Recovery" in _steering_text(model.last_call)


# ------------------------------------------------------------------ #
# Prompt stability and steering placement
# ------------------------------------------------------------------ #


class TestThePromptStaysStableAcrossAModelCall:
    """The reason the fragments moved: a byte-identical prompt is cacheable.

    A provider reuses only the longest leading span a later request shares with
    an earlier one, and the system prompt is serialized first. These drive the
    real SDK over a run of several tool calls and read back what it actually
    sent, which is the only place the per-call difference would show.
    """

    @staticmethod
    async def _run_with_three_tool_calls(runner, context, session, **execute_kwargs):
        with scripted_run(
            runner,
            [function_call("weather", {"city": "Paris"}, call_id=f"{WEATHER_CALL_ID}-1")],
            [function_call("failing_lookup", {"city": "Rome"}, call_id=FAILING_CALL_ID)],
            [function_call("weather", {"city": "Oslo"}, call_id=f"{WEATHER_CALL_ID}-2")],
            [assistant_message("It is sunny in Paris.")],
        ) as model:
            await runner.execute(
                "assistant", context, session, input_text="weather?", **execute_kwargs
            )
        return model

    async def test_every_call_of_one_run_sends_the_same_instructions(
        self, runner, context, session
    ):
        budget = TurnBudget(default_turns=9, absolute_max=9)
        recovery = ToolErrorRecovery()

        model = await self._run_with_three_tool_calls(
            runner, context, session, turn_budget=budget, error_recovery=recovery
        )

        sent = [call.system_instructions for call in model.calls]
        assert len(sent) == 4
        assert sent == [sent[0]] * len(sent)

    async def test_the_volatile_fragments_ride_in_the_input_instead(self, runner, context, session):
        """Both capabilities report changing state, and neither is in the prompt."""
        budget = TurnBudget(default_turns=9, absolute_max=9)
        recovery = ToolErrorRecovery()

        model = await self._run_with_three_tool_calls(
            runner, context, session, turn_budget=budget, error_recovery=recovery
        )

        assert "Turn budget" not in model.calls[0].system_instructions
        assert "Turn budget" in _steering_text(model.calls[0])
        # The recovery fragment only exists once a tool has failed, which is
        # exactly the kind of mid-run change the prompt must not carry.
        assert "Tool Error Recovery" not in _steering_text(model.calls[1])
        assert "Tool Error Recovery" in _steering_text(model.calls[2])
        assert "Tool Error Recovery" not in model.calls[2].system_instructions

    async def test_the_budget_count_advances_between_calls(self, runner, context, session):
        """A fragment that never changed would pass the stability test for free."""
        budget = TurnBudget(default_turns=9, absolute_max=9)

        model = await self._run_with_three_tool_calls(runner, context, session, turn_budget=budget)

        steering = [_steering_text(call) for call in model.calls]
        assert len(set(steering)) == len(steering)

    async def test_the_steering_item_is_last_and_never_persisted(self, runner, context, session):
        budget = TurnBudget(default_turns=9, absolute_max=9)

        model = await self._run_with_three_tool_calls(runner, context, session, turn_budget=budget)

        assert model.last_call.input[-1]["role"] == STEERING_ITEM_ROLE
        stored = await session.get_items()
        assert not any(item.get("role") == STEERING_ITEM_ROLE for item in stored)


class TestSteeringReachesEveryExecutionBranch:
    """The steering item is installed through the run config, which every
    ``Runner``-calling branch builds — so each branch is asserted, not assumed."""

    async def test_the_streamed_branch_steers(self, runner, context, session):
        budget = TurnBudget(default_turns=5, absolute_max=5)

        with scripted_run(
            runner,
            [function_call("weather", {"city": "Paris"}, call_id=WEATHER_CALL_ID)],
            [assistant_message("It is sunny in Paris.")],
        ) as model:
            await runner.execute(
                "assistant",
                context,
                session,
                streaming=True,
                turn_budget=budget,
                input_text="weather?",
            )

        assert "Turn budget" in _steering_text(model.last_call)

    async def test_the_fallback_branch_steers(self, runner, context, session):
        """The branch that adds an overflow rescue still runs the SDK for the loop."""
        budget = TurnBudget(default_turns=5, absolute_max=5)

        with scripted_run(
            runner,
            [function_call("weather", {"city": "Paris"}, call_id=WEATHER_CALL_ID)],
            [assistant_message("It is sunny in Paris.")],
        ) as model:
            await runner.execute(
                "assistant",
                context,
                session,
                fallback_on_overflow=True,
                turn_budget=budget,
                input_text="weather?",
            )

        assert "Turn budget" in _steering_text(model.last_call)


# ------------------------------------------------------------------ #
# Streaming branch
# ------------------------------------------------------------------ #


class TestStreamedBranchRunsForReal:
    @staticmethod
    async def _stream(runner, context, session):
        """Stream one tool-calling run; return its output and the events it emitted."""
        events = []
        with scripted_run(
            runner,
            [function_call("weather", {"city": "Paris"}, call_id=WEATHER_CALL_ID)],
            [assistant_message("It is sunny in Paris.")],
        ):
            result = await runner.execute(
                "assistant",
                context,
                session,
                streaming=True,
                on_event=events.append,
                input_text="weather?",
            )
        return result, events

    async def test_it_returns_the_models_final_text(self, runner, context, session):
        result, _ = await self._stream(runner, context, session)

        assert result == "It is sunny in Paris."

    async def test_the_events_come_from_real_sdk_stream_items(self, runner, context, session):
        _, events = await self._stream(runner, context, session)

        emitted = {event["event"] for event in events}
        assert {"tool_call", "tool_output", "message_output", "answer"} <= emitted

    async def test_the_tool_event_names_the_tool_the_sdk_ran(self, runner, context, session):
        _, events = await self._stream(runner, context, session)

        tool_calls = [e for e in events if e["event"] == "tool_call"]
        assert [e["data"]["tool"] for e in tool_calls] == ["weather"]

    async def test_the_answer_event_reports_the_runs_own_usage(self, runner, context, session):
        _, events = await self._stream(runner, context, session)

        answer = next(e for e in events if e["event"] == "answer")
        assert answer["data"]["usage"]["requests"] == 2


# ------------------------------------------------------------------ #
# Invalid structured output (error_handlers wiring)
# ------------------------------------------------------------------ #


class TestInvalidOutputRecoveryOnARealRun:
    """``error_handlers`` is a run kwarg, so only a real run proves the SDK calls it."""

    async def test_a_fenced_payload_is_salvaged(self, runner, context, session):
        with scripted_run(runner, [assistant_message('```json\n{"answer": "yes"}\n```')]):
            result = await runner.execute("extractor", context, session, input_text="extract")

        assert result.answer == "yes"

    async def test_an_agent_that_opted_out_still_fails(self, runner, context, session):
        with scripted_run(runner, [assistant_message('```json\n{"answer": "yes"}\n```')]):
            with pytest.raises(ModelBehaviorError):
                await runner.execute("strict_extractor", context, session, input_text="extract")


# ------------------------------------------------------------------ #
# Fallback branch
# ------------------------------------------------------------------ #


class TestFallbackBranchOnARealRun:
    async def test_a_real_max_turns_failure_triggers_the_rescue_call(
        self, runner, context, session
    ):
        """The overflow the branch rescues comes from the SDK, not from a mock."""
        assert await _rescued_run(runner, context, session) == "Rescued answer"


# ------------------------------------------------------------------ #
# run_agent (backward-compatible entry point)
# ------------------------------------------------------------------ #


class TestRunAgentRunsForReal:
    async def test_it_returns_the_output_and_the_runs_usage(self, runner, context):
        with scripted_run(runner, [assistant_message("Answered.")]):
            result = await runner.run_agent(
                "assistant", AgentSession(session_id="run-agent"), context, "hello"
            )

        assert result["output"] == "Answered."
        assert result["usage"]["requests"] == 1


# ------------------------------------------------------------------ #
# The runner's records between runs
# ------------------------------------------------------------------ #


class TestARunStartsWithNoRecordOfTheLastOne:
    """One runner drives many runs, and an application reads its records after each.

    Usage left over from the run before would be counted twice, and reasoning
    left over would be shown against another question.
    """

    EARLIER_REASONING = ["weighing the earlier question"]

    @pytest.fixture
    def used_runner(self, runner):
        """A runner still holding the records of an earlier run."""
        runner.last_usage = completion_usage_record(make_completion_usage())
        runner.last_reasoning = list(self.EARLIER_REASONING)
        return runner

    @staticmethod
    def _assert_no_records(runner):
        assert runner.last_usage is None
        assert runner.last_reasoning == []

    @pytest.mark.parametrize("mode", EXECUTE_MODES)
    async def test_a_failed_run_leaves_no_records(self, used_runner, context, session, mode):
        with scripted_run(used_runner, TimeoutError("model timed out")):
            with pytest.raises(TimeoutError):
                await used_runner.execute(
                    "assistant", context, session, input_text="weather?", **mode
                )

        self._assert_no_records(used_runner)

    async def test_a_run_that_never_reaches_the_model_leaves_no_records(
        self, used_runner, context, session
    ):
        with pytest.raises(ValueError, match="not found in registry"):
            await used_runner.execute("missing", context, session)

        self._assert_no_records(used_runner)

    async def test_a_rescue_whose_provider_reports_no_usage_leaves_no_records(
        self, used_runner, context, session
    ):
        await _rescued_run(used_runner, context, session)

        self._assert_no_records(used_runner)

    async def test_run_agent_leaves_no_records_when_it_succeeds(
        self, used_runner, context, session
    ):
        """It hands its usage to the caller, so the runner holds no record of the run."""
        with scripted_run(used_runner, [assistant_message("Answered.")]):
            await used_runner.run_agent("assistant", session, context, "hello")

        self._assert_no_records(used_runner)

    async def test_run_agent_leaves_no_records_when_it_fails(self, used_runner, context, session):
        with pytest.raises(ValueError, match="not found in registry"):
            await used_runner.run_agent("missing", session, context)

        self._assert_no_records(used_runner)

    async def test_reasoning_a_caller_kept_survives_the_next_run(
        self, used_runner, context, session
    ):
        """The next run starts a new list, so it never empties one already handed out."""
        kept = used_runner.last_reasoning

        with scripted_run(used_runner, TimeoutError("model timed out")):
            with pytest.raises(TimeoutError):
                await used_runner.execute("assistant", context, session, input_text="weather?")

        assert kept == self.EARLIER_REASONING
        assert used_runner.last_reasoning is not kept


# ------------------------------------------------------------------ #
# The turn budget on a context several runs share
# ------------------------------------------------------------------ #


class TestARunShowsNoBudgetButItsOwn:
    """An application reuses one context for several runs, in sequence or nested.

    A budget another run spent would tell this run's agent to cut its answer
    short because of turns it never used.
    """

    @pytest.fixture
    def runner(self, runner):
        runner.agent_registry.register(
            AgentDefinition(
                name="aware_assistant",
                description="reads the budget from the context",
                instructions=BudgetAwareBuilder.callable(),
            )
        )
        return runner

    @pytest.fixture
    async def used_context(self, runner, context, session):
        """A context an earlier run left its spent budget on."""
        budget = TurnBudget(default_turns=1, max_extensions=0)
        with scripted_run(runner, [assistant_message("Answered.")]):
            await runner.execute(
                "aware_assistant", context, session, input_text="hi", turn_budget=budget
            )
        assert get_turn_budget(context) is budget
        assert budget.is_exhausted
        return context

    @staticmethod
    async def _nested_instructions(outer, context, **kwargs):
        """Run the budget-aware agent as a tool would, and return what it was told."""
        inner = BaseAgentRunner()
        inner.agent_registry = outer.agent_registry
        with scripted_run(inner, [assistant_message("Inner answer.")]) as model:
            await inner.execute(
                "aware_assistant", context, AgentSession("inner"), input_text="part", **kwargs
            )
        return model.calls[0].system_instructions

    @staticmethod
    def _chatty(*steps, **kwargs):
        """A budget-aware agent for a chat function, over a scripted model."""
        return Agent(
            name="chatty",
            instructions=BudgetAwareBuilder.callable(),
            model=ScriptedModel(steps),
            **kwargs,
        )

    async def _chat_instructions(self, answer, context):
        """Answer one chat turn that calls a tool, and return what each model call was told."""
        agent = self._chatty(
            [function_call("weather", {"city": "Paris"}, call_id=WEATHER_CALL_ID)],
            [assistant_message("Chat answer.")],
            tools=[weather],
        )

        response = await answer("hi", agent=agent, session=AgentSession("chat"), context=context)

        assert response == "Chat answer."
        return [call.system_instructions for call in agent.model.calls]

    @pytest.mark.parametrize("mode", EXECUTE_MODES)
    async def test_execute_shows_no_earlier_budget(self, runner, used_context, session, mode):
        with scripted_run(runner, [assistant_message("Answered.")]) as model:
            await runner.execute(
                "aware_assistant", used_context, session, input_text="again", **mode
            )

        assert model.calls[0].system_instructions == PERSONA
        assert get_turn_budget(used_context) is None

    async def test_run_agent_shows_no_earlier_budget(self, runner, used_context, session):
        with scripted_run(runner, [assistant_message("Answered.")]) as model:
            await runner.run_agent("aware_assistant", session, used_context, "again")

        assert model.calls[0].system_instructions == PERSONA
        assert get_turn_budget(used_context) is None

    @each_chat_answer
    async def test_a_chat_turn_shows_no_earlier_budget(self, used_context, answer):
        assert await self._chat_instructions(answer, used_context) == [PERSONA, PERSONA]
        assert get_turn_budget(used_context) is None

    async def test_execute_of_an_unknown_agent_clears_the_earlier_budget(
        self, runner, used_context, session
    ):
        with pytest.raises(ValueError, match="not found in registry"):
            await runner.execute("missing", used_context, session)

        assert get_turn_budget(used_context) is None

    async def test_run_agent_of_an_unknown_agent_clears_the_earlier_budget(
        self, runner, used_context, session
    ):
        with pytest.raises(ValueError, match="not found in registry"):
            await runner.run_agent("missing", session, used_context)

        assert get_turn_budget(used_context) is None

    async def test_chat_with_an_unknown_agent_clears_the_earlier_budget(
        self, used_context, session
    ):
        result = await chat("hi", agent_name="missing", session=session, context=used_context)

        assert not result["success"]
        assert get_turn_budget(used_context) is None

    @each_chat_stream
    async def test_a_chat_stream_of_an_unknown_agent_clears_the_earlier_budget(
        self, used_context, session, stream
    ):
        events = stream("hi", agent_name="missing", session=session, context=used_context)

        assert [event["event"] async for event in events][-1] == "error"
        assert get_turn_budget(used_context) is None

    @each_chat_stream
    async def test_another_task_can_close_a_chat_stream_early(self, used_context, session, stream):
        """A context variable set in one task cannot be reset in another."""

        @function_tool
        async def never_returns() -> str:
            """Keep the run going until it is cancelled."""
            await asyncio.Event().wait()
            return "unreachable"

        agent = self._chatty(
            [function_call("never_returns", {}, call_id="call-1")], tools=[never_returns]
        )
        events = stream("hi", agent=agent, session=session, context=used_context)
        async for event in events:
            if event["event"] in TOOL_START_EVENTS:
                break

        async def close():
            await events.aclose()

        await asyncio.create_task(close())

        assert get_turn_budget(used_context) is None

    @pytest.mark.parametrize("bare_context", [None, {}], ids=["none", "dict"])
    async def test_a_context_that_accepts_no_attribute_still_runs(
        self, runner, session, bare_context
    ):
        with scripted_run(runner, [assistant_message("One.")], [assistant_message("Two.")]):
            await runner.execute("aware_assistant", bare_context, session, input_text="hi")
            await runner.run_agent("aware_assistant", session, bare_context, "hi")
        for answer in CHAT_ANSWERS.values():
            assert await self._chat_instructions(answer, bare_context) == [PERSONA, PERSONA]

    async def test_overlapping_nested_runs_leave_the_outer_budget_alone(
        self, runner, context, session
    ):
        """The outer agent can still extend its own budget once they have ended."""
        budget = TurnBudget(default_turns=5)
        nested_budget = TurnBudget(default_turns=7)
        told: list[str] = []
        after: list[TurnBudget | None] = []

        async def delegate():
            told.extend(
                await asyncio.gather(
                    self._nested_instructions(runner, context),
                    self._nested_instructions(runner, context, turn_budget=nested_budget),
                )
            )
            after.append(get_turn_budget(context))

        _give_tool(runner, delegate)
        with scripted_run(
            runner,
            [function_call("delegate", {}, call_id="call-delegate")],
            [function_call("request_extension", {"reason": "more"}, call_id="call-extend")],
            [assistant_message("Done.")],
        ):
            await runner.execute("assistant", context, session, input_text="go", turn_budget=budget)

        assert told[0] == PERSONA
        assert "7 turns" in told[1]
        assert after[0] is budget
        assert (budget.extensions_used, nested_budget.extensions_used) == (1, 0)
        assert get_turn_budget(context) is budget

    @each_chat_answer
    async def test_a_nested_chat_leaves_the_outer_budget_alone(
        self, runner, context, session, answer
    ):
        budget = TurnBudget(default_turns=5)
        told: list[str] = []
        after: list[TurnBudget | None] = []

        async def delegate():
            told.extend(await self._chat_instructions(answer, context))
            after.append(get_turn_budget(context))

        _give_tool(runner, delegate)
        with scripted_run(
            runner,
            [function_call("delegate", {}, call_id="call-delegate")],
            [function_call("request_extension", {"reason": "more"}, call_id="call-extend")],
            [assistant_message("Done.")],
        ):
            await runner.execute("assistant", context, session, input_text="go", turn_budget=budget)

        assert told == [PERSONA, PERSONA]
        assert after[0] is budget
        assert budget.extensions_used == 1
        assert get_turn_budget(context) is budget

    @each_chat_stream
    async def test_an_outer_run_keeps_its_budget_between_the_events_of_a_nested_chat(
        self, runner, context, session, stream
    ):
        budget = TurnBudget(default_turns=5)
        chatty = self._chatty(
            [function_call("weather", {"city": "Paris"}, call_id=WEATHER_CALL_ID)],
            [assistant_message("Chat answer.")],
            tools=[weather],
        )
        between: list[tuple[str, TurnBudget | None]] = []

        async def delegate():
            async for event in stream(
                "hi", agent=chatty, session=AgentSession("chat"), context=context
            ):
                between.append((event["event"], get_turn_budget(context)))

        _give_tool(runner, delegate)
        with scripted_run(
            runner,
            [function_call("delegate", {}, call_id="call-delegate")],
            [assistant_message("Done.")],
        ):
            await runner.execute("assistant", context, session, input_text="go", turn_budget=budget)

        names = {name for name, _ in between}
        assert "answer" in names and names & TOOL_START_EVENTS
        assert all(seen is budget for _, seen in between)
        assert [call.system_instructions for call in chatty.model.calls] == [PERSONA, PERSONA]

    async def test_a_nested_budget_does_not_reach_an_outer_run_without_one(
        self, runner, context, session
    ):
        after: list[TurnBudget | None] = []

        async def delegate():
            await self._nested_instructions(runner, context, turn_budget=TurnBudget())
            after.append(get_turn_budget(context))

        _give_tool(runner, delegate)
        with scripted_run(
            runner,
            [function_call("delegate", {}, call_id="call-delegate")],
            [assistant_message("Done.")],
        ):
            await runner.run_agent("assistant", session, context, "go")

        assert after == [None]
        assert get_turn_budget(context) is None

    async def test_a_budget_set_during_a_run_replaces_that_runs_own(self, runner, context, session):
        replacement = TurnBudget(default_turns=4)

        async def delegate():
            set_turn_budget(context, replacement)

        _give_tool(runner, delegate)
        with scripted_run(
            runner,
            [function_call("delegate", {}, call_id="call-delegate")],
            [function_call("request_extension", {"reason": "more"}, call_id="call-extend")],
            [assistant_message("Done.")],
        ):
            await runner.execute(
                "assistant", context, session, input_text="go", turn_budget=TurnBudget()
            )

        assert replacement.extensions_used == 1
        assert get_turn_budget(context) is replacement


class TestASubAgentShowsNoBudgetButItsOwn:
    """A sub-agent called as a tool shares the context of the run that calls it.

    Its instructions are written while the parent is built and its extensions
    are asked for while the parent runs, so the parent's budget is in reach at
    both moments.
    """

    OWN_TURNS = "You have 3 turns"
    EXTEND = function_call("request_extension", {"reason": "more"}, call_id="call-extend")

    @pytest.fixture(params=[False, True], ids=["helper_without_budget", "helper_with_budget"])
    def helper_budget(self, request):
        return TurnBudget(default_turns=3) if request.param else None

    @pytest.fixture
    def runner(self, runner, helper_budget):
        """A runner whose ``lead`` calls ``helper`` as a tool."""
        runner.agent_registry.register(
            AgentDefinition(
                name="helper",
                description="takes a part of the work",
                instructions=BudgetAwareBuilder.callable(),
                as_tool_turn_budget=helper_budget,
            )
        )
        runner.agent_registry.register(
            AgentDefinition(
                name="lead",
                description="hands part of the work over",
                instructions="You lead the work.",
                tools=["helper"],
            )
        )
        return runner

    def _script(self, lead_budget, helper_budget):
        """The model calls of a run where every agent with a budget extends it once."""
        return [
            [function_call("helper", {"input": "part"}, call_id="call-helper")],
            *([[self.EXTEND]] if helper_budget else []),
            [assistant_message("Part done.")],
            *([[self.EXTEND]] if lead_budget else []),
            [assistant_message("All done.")],
        ]

    def _assert_helper_kept_to_its_own(self, model, helper_budget):
        """Check what the helper was told, and that its extension went to its budget.

        It is told in two places: its instructions, and the steering item that
        follows its input, which a run config inherited from the parent adds too.
        """
        call = model.calls[1]
        assert call.system_instructions.startswith(PERSONA)
        if helper_budget is None:
            assert call.system_instructions == PERSONA
            assert _steering_text(call) == ""
        else:
            assert self.OWN_TURNS in call.system_instructions
            assert self.OWN_TURNS in _steering_text(call)
            assert helper_budget.extensions_used == 1

    @pytest.mark.parametrize("mode", EXECUTE_MODES)
    @pytest.mark.parametrize(
        "lead_turns", [None, 9], ids=["lead_without_budget", "lead_with_budget"]
    )
    async def test_each_agent_has_its_own_budget_or_none(
        self, runner, context, session, helper_budget, lead_turns, mode
    ):
        lead_budget = TurnBudget(default_turns=lead_turns) if lead_turns else None

        with scripted_run(runner, *self._script(lead_budget, helper_budget)) as model:
            await runner.execute(
                "lead", context, session, input_text="go", turn_budget=lead_budget, **mode
            )

        self._assert_helper_kept_to_its_own(model, helper_budget)
        if lead_budget is not None:
            assert "of 14 turns" in _steering_text(model.calls[-1])
            assert lead_budget.extensions_used == 1
        assert get_turn_budget(context) is lead_budget

    async def test_run_agent_gives_the_sub_agent_its_own_budget(
        self, runner, context, session, helper_budget
    ):
        with scripted_run(runner, *self._script(None, helper_budget)) as model:
            await runner.run_agent("lead", session, context, "go")

        self._assert_helper_kept_to_its_own(model, helper_budget)
        assert get_turn_budget(context) is None

    async def test_a_later_parent_run_describes_a_fresh_budget(
        self, runner, context, session, helper_budget
    ):
        """The budget is reset before the instructions that describe it are written."""
        for _ in range(2):
            with scripted_run(runner, *self._script(None, helper_budget)) as model:
                await runner.execute("lead", context, session, input_text="go")

            self._assert_helper_kept_to_its_own(model, helper_budget)

    async def test_a_parent_the_application_runs_itself_keeps_its_budget(
        self, runner, context, helper_budget
    ):
        """No scope is open there, so the parent's budget is the one on the context."""
        lead_budget = TurnBudget(default_turns=9)
        set_turn_budget(context, lead_budget)

        with scripted_run(runner, *self._script(None, helper_budget)) as model:
            lead = await runner.create_agent("lead", context)
            assert get_turn_budget(context) is lead_budget
            await Runner.run(lead, "go", context=context)

        self._assert_helper_kept_to_its_own(model, helper_budget)
        assert lead_budget.extensions_used == 0
        assert get_turn_budget(context) is lead_budget

    async def test_a_factory_built_parent_keeps_its_budget_to_itself(
        self, runner, context, helper_budget
    ):
        """A sub-agent built there runs no soft budget, so it is told of none at all."""
        lead_budget = TurnBudget(default_turns=9)
        set_turn_budget(context, lead_budget)
        with patch(
            "sinan_agentic_core.registry.agent_factory.get_agent_registry",
            return_value=runner.agent_registry,
        ):
            lead = create_agent_from_registry("lead")
        model = ScriptedModel(self._script(None, None))

        await Runner.run(
            lead,
            "go",
            context=context,
            run_config=replace(build_run_config(lead, [lead_budget]), model=model),
        )

        model.assert_complete()
        self._assert_helper_kept_to_its_own(model, None)
        assert "9 turns" in _steering_text(model.last_call)
        assert get_turn_budget(context) is lead_budget


class TestASubAgentReadsNoRecoveryAdviceOfItsParent:
    """A sub-agent with no run config of its own runs on its parent's.

    That config carries the parent's recovery advice, which would order the
    sub-agent away from a tool it has never called.
    """

    STOP = "STOP: failing_lookup has failed 3 times"

    @pytest.fixture
    def runner(self, runner):
        """A runner whose ``lead`` calls ``helper``, both holding the failing tool."""
        runner.agent_registry.register(
            AgentDefinition(
                name="helper",
                description="takes a part of the work",
                instructions=PERSONA,
                tools=["failing_lookup", "weather"],
            )
        )
        runner.agent_registry.register(
            AgentDefinition(
                name="lead",
                description="hands part of the work over",
                instructions="You lead the work.",
                tools=["failing_lookup", "helper"],
            )
        )
        return runner

    @staticmethod
    def _failures(count):
        """The model calls of an agent retrying the failing tool with the same arguments."""
        return [
            [function_call("failing_lookup", {"city": "Paris"}, call_id=f"{FAILING_CALL_ID}-{n}")]
            for n in range(count)
        ]

    @pytest.mark.parametrize("mode", EXECUTE_MODES)
    async def test_only_the_parent_reads_the_advice_on_its_failures(
        self, runner, context, session, mode
    ):
        with scripted_run(
            runner,
            *self._failures(3),
            [function_call("helper", {"input": "part"}, call_id="call-helper")],
            [assistant_message("Part done.")],
            [assistant_message("All done.")],
        ) as model:
            await runner.execute(
                "lead", context, session, input_text="go", error_recovery=True, **mode
            )

        before, helper, after = model.calls[3:]
        assert helper.system_instructions == PERSONA
        assert _steering_text(helper) == ""
        assert self.STOP in _steering_text(before)
        assert self.STOP in _steering_text(after)

    async def test_a_run_started_by_the_sub_agents_tool_reads_its_own_advice(
        self, runner, context, session
    ):
        """That run is not a sub-agent call, although it starts inside one."""
        inner = BaseAgentRunner()
        inner.agent_registry = runner.agent_registry
        inner.tool_map = runner.tool_map
        told: list[str] = []

        async def delegate():
            with scripted_run(
                inner, *self._failures(1), [assistant_message("Inner answer.")]
            ) as model:
                await inner.execute(
                    "assistant",
                    context,
                    AgentSession("inner"),
                    input_text="part",
                    error_recovery=True,
                )
            told.extend(_steering_text(call) for call in model.calls)

        _give_tool(runner, delegate)
        with scripted_run(
            runner,
            *self._failures(3),
            [function_call("helper", {"input": "part"}, call_id="call-helper")],
            [function_call("delegate", {}, call_id="call-delegate")],
            [assistant_message("Part done.")],
            [assistant_message("All done.")],
        ) as model:
            await runner.execute("lead", context, session, input_text="go", error_recovery=True)

        assert told[0] == ""
        assert "Tool Error Recovery" in told[1]
        assert "STOP" not in told[1]
        assert [_steering_text(call) for call in model.calls[4:6]] == ["", ""]
        assert self.STOP in _steering_text(model.last_call)


class TestTheLostCacheWarningReadsOneAgentsRun:
    """A sub-agent with no run config of its own runs on its parent's.

    That config carries the guard that reports a changed prompt, so the guard sees
    the calls of both agents, whose prompts always differ.
    """

    HELPER_CALL = function_call("helper", {"input": "part"}, call_id="call-helper")
    HELPER_HANDOFF = function_call("transfer_to_specialist", {}, call_id="call-handoff")

    @pytest.fixture
    def warnings(self, caplog):
        """The lost-cache warnings logged so far, read when called."""
        caplog.set_level(logging.WARNING)
        return lambda: [
            record.getMessage()
            for record in caplog.records
            if "changed between two model calls" in record.getMessage()
        ]

    @staticmethod
    def _register(runner, name, instructions, **declared):
        runner.agent_registry.register(
            AgentDefinition(name=name, description=name, instructions=instructions, **declared)
        )

    @staticmethod
    async def _run_factory_built_lead(runner, context, *steps):
        """Run ``lead`` as an application that builds it with the factory does."""
        with patch(
            "sinan_agentic_core.registry.agent_factory.get_agent_registry",
            return_value=runner.agent_registry,
        ):
            lead = create_agent_from_registry("lead")
        model = ScriptedModel(steps)
        run_config = build_run_config(lead, [TurnBudget(default_turns=9)])

        await Runner.run(lead, "go", context=context, run_config=replace(run_config, model=model))

        model.assert_complete()
        return model

    @pytest.mark.parametrize("mode", EXECUTE_MODES)
    async def test_calling_a_sub_agent_logs_nothing(self, runner, context, session, warnings, mode):
        self._register(runner, "helper", PERSONA)
        self._register(runner, "lead", "You lead the work.", tools=["helper"])

        with scripted_run(
            runner,
            [self.HELPER_CALL],
            [assistant_message("Part done.")],
            [assistant_message("All done.")],
        ) as model:
            await runner.execute(
                "lead",
                context,
                session,
                input_text="go",
                turn_budget=TurnBudget(default_turns=9),
                **mode,
            )

        assert model.calls[1].system_instructions == PERSONA
        assert warnings() == []

    async def test_a_factory_built_parent_calling_a_sub_agent_logs_nothing(
        self, runner, context, warnings
    ):
        self._register(runner, "helper", PERSONA)
        self._register(runner, "lead", "You lead the work.", tools=["helper"])

        model = await self._run_factory_built_lead(
            runner,
            context,
            [self.HELPER_CALL],
            [assistant_message("Part done.")],
            [assistant_message("All done.")],
        )

        assert model.calls[1].system_instructions == PERSONA
        assert warnings() == []

    async def test_a_parent_whose_own_instructions_change_around_the_call_is_reported(
        self, runner, context, warnings
    ):
        prompts = iter(["Lead.", "Lead the work."])
        self._register(runner, "helper", PERSONA)
        self._register(runner, "lead", lambda ctx, agent_def: next(prompts), tools=["helper"])

        await self._run_factory_built_lead(
            runner,
            context,
            [self.HELPER_CALL],
            [assistant_message("Part done.")],
            [assistant_message("All done.")],
        )

        (warning,) = warnings()
        assert "previous: 5 chars, current: 14 chars" in warning

    async def test_a_handoff_is_reported(self, runner, context, session, warnings):
        """The agent that takes over continues the run, and does lose its cached prefix."""
        self._register(runner, "helper", PERSONA)
        self._register(runner, "lead", "You lead the work.", handoffs=["helper"])

        with scripted_run(
            runner,
            [function_call("transfer_to_helper", {}, call_id="call-handoff")],
            [assistant_message("All done.")],
        ):
            await runner.execute(
                "lead",
                context,
                session,
                input_text="go",
                turn_budget=TurnBudget(default_turns=9),
            )

        assert len(warnings()) == 1

    def _register_lead_of_a_helper_that_hands_off(self, runner):
        self._register(runner, "specialist", PERSONA)
        self._register(
            runner,
            "helper",
            "You help.",
            handoffs=["specialist"],
            as_tool_turn_budget=TurnBudget(default_turns=3),
        )
        self._register(runner, "lead", "You lead the work.", tools=["helper"])

    @staticmethod
    def _assert_only_handoffs_reported(warnings, count):
        shapes = f"previous: {len('You help.')} chars, current: {len(PERSONA)} chars"
        assert [shapes in warning for warning in warnings()] == [True] * count

    async def test_a_handoff_inside_a_sub_agent_with_a_budget_is_reported(
        self, runner, context, session, warnings
    ):
        """That sub-agent has a guard of its own, which reads its run and no other."""
        self._register_lead_of_a_helper_that_hands_off(runner)

        with scripted_run(
            runner,
            [self.HELPER_CALL],
            [self.HELPER_HANDOFF],
            [assistant_message("Part done.")],
            [assistant_message("All done.")],
        ):
            await runner.execute(
                "lead",
                context,
                session,
                input_text="go",
                turn_budget=TurnBudget(default_turns=9),
            )

        self._assert_only_handoffs_reported(warnings, 1)

    async def test_a_sub_agent_called_twice_in_a_row_is_compared_within_each_call(
        self, runner, context, session, warnings
    ):
        self._register_lead_of_a_helper_that_hands_off(runner)

        with scripted_run(
            runner,
            [self.HELPER_CALL],
            [self.HELPER_HANDOFF],
            [assistant_message("Part one done.")],
            [function_call("helper", {"input": "rest"}, call_id="call-helper-again")],
            [self.HELPER_HANDOFF],
            [assistant_message("Part two done.")],
            [assistant_message("All done.")],
        ):
            await runner.execute("lead", context, session, input_text="go")

        self._assert_only_handoffs_reported(warnings, 2)

    async def test_a_sub_agent_called_twice_in_parallel_is_compared_within_each_call(
        self, runner, context, session, warnings
    ):
        self._register_lead_of_a_helper_that_hands_off(runner)

        with scripted_run(
            runner,
            [
                function_call("helper", {"input": "one"}, call_id="call-one"),
                function_call("helper", {"input": "two"}, call_id="call-two"),
            ],
            [self.HELPER_HANDOFF],
            [self.HELPER_HANDOFF],
            [assistant_message("Part one done.")],
            [assistant_message("Part two done.")],
            [assistant_message("All done.")],
        ) as model:
            await runner.execute("lead", context, session, input_text="go")

        overlapping = [call.system_instructions for call in model.calls[1:5]]
        assert overlapping == ["You help.", "You help.", PERSONA, PERSONA]
        self._assert_only_handoffs_reported(warnings, 2)

    async def test_a_parent_built_once_and_run_twice_compares_each_call_on_its_own(
        self, runner, context, warnings
    ):
        self._register_lead_of_a_helper_that_hands_off(runner)
        one_run = [
            [self.HELPER_CALL],
            [self.HELPER_HANDOFF],
            [assistant_message("Part done.")],
            [assistant_message("All done.")],
        ]

        with scripted_run(runner, *one_run, *one_run):
            lead = await runner.create_agent("lead", context)
            await Runner.run(lead, "go", context=context)
            await Runner.run(lead, "go again", context=context)

        self._assert_only_handoffs_reported(warnings, 2)
