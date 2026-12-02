"""Tests for the one resolution of agents named in another agent's ``tools``."""

import logging
from dataclasses import dataclass

import pytest

from sinan_agentic_core.core.errors import structured_tool_error
from sinan_agentic_core.core.turn_budget import TurnBudget
from sinan_agentic_core.registry.agent_registry import AgentDefinition, AgentRegistry
from sinan_agentic_core.registry.sub_agent_tools import (
    resolve_agent_tools,
    sub_agent_tool_kwargs,
)


@dataclass
class WriterRequest:
    operation: str


def _definition(**overrides: object) -> AgentDefinition:
    fields: dict[str, object] = {
        "name": "writer",
        "description": "Writes records",
        "instructions": "You write.",
    }
    fields.update(overrides)
    return AgentDefinition(**fields)  # type: ignore[arg-type]


class TestResolveAgentTools:
    def test_keeps_function_tools_and_sub_agents_in_declared_order(self) -> None:
        registry = AgentRegistry()
        registry.register(_definition())
        search = object()

        resolved = resolve_agent_tools(["writer", "search"], {"search": search}, registry)

        assert [type(entry) for entry in resolved] == [AgentDefinition, object]
        assert resolved[0].name == "writer"
        assert resolved[1] is search

    def test_a_function_tool_wins_over_an_agent_of_the_same_name(self) -> None:
        registry = AgentRegistry()
        registry.register(_definition())
        tool = object()

        assert resolve_agent_tools(["writer"], {"writer": tool}, registry) == [tool]

    def test_an_unknown_name_is_logged_and_skipped(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING):
            resolved = resolve_agent_tools(["__missing__"], {}, AgentRegistry())

        assert resolved == []
        assert "__missing__" in caplog.text


class TestSubAgentToolKwargs:
    def test_names_and_describes_the_tool_after_the_sub_agent(self) -> None:
        assert sub_agent_tool_kwargs(_definition()) == {
            "tool_name": "writer",
            "tool_description": "Writes records",
            "failure_error_function": structured_tool_error,
        }

    def test_declared_parameters_become_the_input_schema(self) -> None:
        kwargs = sub_agent_tool_kwargs(_definition(as_tool_parameters=WriterRequest))

        assert kwargs["parameters"] is WriterRequest

    def test_declared_max_turns_cap_the_call(self) -> None:
        assert sub_agent_tool_kwargs(_definition(as_tool_max_turns=8))["max_turns"] == 8

    def test_a_turn_budget_caps_the_call_at_its_hard_ceiling(self) -> None:
        budget = TurnBudget(default_turns=5, absolute_max=12)

        kwargs = sub_agent_tool_kwargs(_definition(as_tool_max_turns=8, as_tool_turn_budget=budget))

        assert kwargs["max_turns"] == 12
