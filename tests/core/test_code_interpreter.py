"""Tests for code interpreter steps in the stream (core/code_interpreter.py, core/tool_call_events.py)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from agents import Agent, CodeInterpreterTool, ModelSettings
from agents.items import ToolCallItem
from openai.types.responses import ResponseCodeInterpreterToolCall

from sinan_agentic_core.core.base_runner import BaseAgentRunner
from sinan_agentic_core.core.code_interpreter import (
    CODE_INTERPRETER_IMAGE_EVENT,
    CODE_INTERPRETER_OUTPUTS_INCLUDE,
    CODE_INTERPRETER_TOOL_NAME,
    request_code_interpreter_outputs,
)
from sinan_agentic_core.core.stream_preview import TOOL_OUTPUT_PREVIEW_CHARS
from sinan_agentic_core.core.tool_call_events import (
    UNKNOWN_TOOL_NAME,
    tool_call_name,
    tool_call_stream_events,
)
from sinan_agentic_core.registry.agent_registry import AgentDefinition, AgentRegistry
from sinan_agentic_core.registry.guardrail_registry import GuardrailRegistry
from sinan_agentic_core.registry.tool_registry import ToolRegistry
from sinan_agentic_core.session.agent_session import AgentSession

AGENT_NAME = "analyst"
CALL_ID = "ci_1"
CONTAINER_ID = "cntr_1"
CODE = "import matplotlib.pyplot as plt\nplt.plot([1, 2, 3])\nplt.show()"
FIRST_IMAGE = "https://files.example/cntr_1/plot-1.png"
SECOND_IMAGE = "https://files.example/cntr_1/plot-2.png"


def _code_interpreter_tool() -> CodeInterpreterTool:
    return CodeInterpreterTool(
        tool_config={"type": "code_interpreter", "container": {"type": "auto"}}
    )


def _call(outputs: list[dict[str, Any]] | None, code: str | None = CODE) -> ToolCallItem:
    """A tool call item as the SDK builds it for one code interpreter call."""
    return ToolCallItem(
        agent=Mock(),
        raw_item=ResponseCodeInterpreterToolCall(
            id=CALL_ID,
            code=code,
            container_id=CONTAINER_ID,
            outputs=outputs,  # type: ignore[arg-type]
            status="completed",
            type="code_interpreter_call",
        ),
    )


# Logs, an image, an empty log and a second image: the order a stream must keep.
PLOTTING_OUTPUTS: list[dict[str, Any]] = [
    {"type": "logs", "logs": "rows: 3"},
    {"type": "image", "url": FIRST_IMAGE},
    {"type": "logs", "logs": ""},
    {"type": "image", "url": SECOND_IMAGE},
]

EXPECTED_TOOL_CALL = {
    "event": "tool_call",
    "data": {
        "tool": CODE_INTERPRETER_TOOL_NAME,
        "message": "Calling code interpreter...",
        "call_id": CALL_ID,
        "container_id": CONTAINER_ID,
        "code": CODE,
    },
}

EXPECTED_PLOTTING_EVENTS = [
    EXPECTED_TOOL_CALL,
    {"event": "tool_output", "data": {"output": "rows: 3"}},
    {
        "event": CODE_INTERPRETER_IMAGE_EVENT,
        "data": {"url": FIRST_IMAGE, "call_id": CALL_ID, "container_id": CONTAINER_ID},
    },
    {
        "event": CODE_INTERPRETER_IMAGE_EVENT,
        "data": {"url": SECOND_IMAGE, "call_id": CALL_ID, "container_id": CONTAINER_ID},
    },
]


class TestToolCallStreamEvents:
    def test_a_code_interpreter_call_is_named_plainly(self) -> None:
        assert tool_call_name(_call(PLOTTING_OUTPUTS)) == CODE_INTERPRETER_TOOL_NAME

    def test_the_call_and_each_output_become_events_in_order(self) -> None:
        assert tool_call_stream_events(_call(PLOTTING_OUTPUTS)) == EXPECTED_PLOTTING_EVENTS

    def test_a_call_without_outputs_reports_only_the_step(self) -> None:
        """The provider leaves outputs off unless asked, which is not an error."""
        assert tool_call_stream_events(_call(None)) == [EXPECTED_TOOL_CALL]

    def test_a_call_without_code_says_so(self) -> None:
        (event,) = tool_call_stream_events(_call(None, code=None))

        assert event["data"]["code"] is None

    def test_a_long_log_is_previewed_like_any_tool_output(self) -> None:
        events = tool_call_stream_events(_call([{"type": "logs", "logs": "x" * 2000}]))

        assert len(events[1]["data"]["output"]) == TOOL_OUTPUT_PREVIEW_CHARS

    def test_a_function_tool_keeps_its_own_name_and_shape(self) -> None:
        item = Mock(raw_item=Mock())
        item.name = "search"

        assert tool_call_stream_events(item) == [
            {"event": "tool_call", "data": {"tool": "search", "message": "Calling search..."}}
        ]

    def test_a_call_naming_no_tool_is_reported_as_unknown(self) -> None:
        item = Mock(spec=["raw_item"], raw_item=Mock(spec=[]))

        assert tool_call_name(item) == UNKNOWN_TOOL_NAME


class TestRequestCodeInterpreterOutputs:
    def test_an_agent_without_the_tool_is_left_alone(self) -> None:
        settings = ModelSettings()

        assert request_code_interpreter_outputs(settings, [Mock()]) is settings

    def test_an_agent_with_the_tool_asks_for_its_outputs(self) -> None:
        settings = request_code_interpreter_outputs(None, [_code_interpreter_tool()])

        assert settings is not None
        assert settings.response_include == [CODE_INTERPRETER_OUTPUTS_INCLUDE]

    def test_what_the_agent_already_includes_stays(self) -> None:
        settings = request_code_interpreter_outputs(
            ModelSettings(temperature=0.2, response_include=["reasoning.encrypted_content"]),
            [_code_interpreter_tool()],
        )

        assert settings is not None
        assert settings.temperature == 0.2
        assert settings.response_include == [
            "reasoning.encrypted_content",
            CODE_INTERPRETER_OUTPUTS_INCLUDE,
        ]

    def test_an_agent_already_asking_is_left_alone(self) -> None:
        settings = ModelSettings(response_include=[CODE_INTERPRETER_OUTPUTS_INCLUDE])

        assert request_code_interpreter_outputs(settings, [_code_interpreter_tool()]) is settings


# -- Both streaming paths ------------------------------------------------------


def _streamed_result(item: ToolCallItem) -> Mock:
    """A streamed run whose only event is *item*."""
    event = Mock()
    event.type = "run_item_stream_event"
    event.item = item

    async def stream_events() -> Any:
        yield event

    result = Mock()
    result.final_output = "answer"
    result.raw_responses = []
    result.stream_events = stream_events
    return result


def _runner() -> BaseAgentRunner:
    agent_reg = AgentRegistry()
    agent_reg.register(
        AgentDefinition(
            name=AGENT_NAME,
            description="analyses data",
            instructions="analyse",
            hosted_tools=[_code_interpreter_tool],
        )
    )
    with (
        patch("sinan_agentic_core.core.base_runner.get_agent_registry", return_value=agent_reg),
        patch("sinan_agentic_core.core.base_runner.get_tool_registry", return_value=ToolRegistry()),
        patch(
            "sinan_agentic_core.core.base_runner.get_guardrail_registry",
            return_value=GuardrailRegistry(),
        ),
    ):
        return BaseAgentRunner()


async def _runner_events(item: ToolCallItem) -> list[dict[str, Any]]:
    """Events ``BaseAgentRunner._execute_streamed`` emits for one tool call."""
    runner = _runner()
    events: list[dict[str, Any]] = []
    with (
        patch.object(runner, "create_agent", new_callable=AsyncMock, return_value=Mock()),
        patch("sinan_agentic_core.core.base_runner.Runner") as sdk_runner,
    ):
        sdk_runner.run_streamed = Mock(return_value=_streamed_result(item))
        await runner._execute_streamed(
            AGENT_NAME, Mock(), AgentSession(session_id="runner"), events.append, 10, "plot it"
        )
    return events


def _chat_module() -> Any:
    import sys

    return sys.modules["sinan_agentic_core.services.chat"]


async def _chat_events(item: ToolCallItem) -> list[dict[str, Any]]:
    """Events ``chat_streamed`` yields for one tool call."""
    chat_mod = _chat_module()
    with (
        patch.object(chat_mod, "create_agent_from_registry", return_value=Mock(tools=[])),
        patch.object(chat_mod, "Runner") as sdk_runner,
    ):
        sdk_runner.run_streamed = Mock(return_value=_streamed_result(item))
        return [
            event
            async for event in chat_mod.chat_streamed(
                "plot it", agent_name=AGENT_NAME, session=AgentSession(session_id="chat")
            )
        ]


STREAMING_PATHS = [
    pytest.param(_runner_events, id="runner"),
    pytest.param(_chat_events, id="chat_streamed"),
]


@pytest.mark.parametrize("stream", STREAMING_PATHS)
class TestStreamingPathsReportTheStep:
    async def test_the_step_and_its_images_reach_the_consumer(self, stream: Any) -> None:
        events = await stream(_call(PLOTTING_OUTPUTS))

        assert [e for e in events if e["event"] != "answer"] == EXPECTED_PLOTTING_EVENTS

    async def test_the_answer_lists_the_step_by_the_same_name(self, stream: Any) -> None:
        events = await stream(_call(PLOTTING_OUTPUTS))

        answer = next(e for e in events if e["event"] == "answer")
        assert answer["data"]["tools_called"] == [CODE_INTERPRETER_TOOL_NAME]


class TestAgentsCarryingTheToolAskForItsOutputs:
    async def test_the_runner_builds_the_agent_asking(self) -> None:
        agent = await _runner().create_agent(AGENT_NAME, Mock())

        assert CODE_INTERPRETER_OUTPUTS_INCLUDE in (agent.model_settings.response_include or [])

    def test_the_registry_factory_builds_the_agent_asking(self) -> None:
        from sinan_agentic_core.registry.agent_factory import create_agent_from_registry

        registry = AgentRegistry()
        registry.register(
            AgentDefinition(
                name=AGENT_NAME,
                description="analyses data",
                instructions="analyse",
                hosted_tools=[_code_interpreter_tool],
            )
        )
        with patch(
            "sinan_agentic_core.registry.agent_factory.get_agent_registry", return_value=registry
        ):
            agent = create_agent_from_registry(AGENT_NAME)

        assert agent.model_settings.response_include == [CODE_INTERPRETER_OUTPUTS_INCLUDE]

    def test_the_chat_service_asks_for_a_pre_built_agent_without_touching_it(self) -> None:
        own = Agent(name=AGENT_NAME, tools=[_code_interpreter_tool()])

        resolved = _chat_module()._resolve_agent(own, None)

        assert resolved.model_settings.response_include == [CODE_INTERPRETER_OUTPUTS_INCLUDE]
        assert own.model_settings.response_include is None

    def test_the_chat_service_runs_an_agent_without_the_tool_as_given(self) -> None:
        own = Agent(name=AGENT_NAME)

        assert _chat_module()._resolve_agent(own, None) is own
