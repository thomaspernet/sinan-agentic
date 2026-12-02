"""The simple chat example builds its agent with instructions resolved against the definition."""

import dataclasses
from types import ModuleType
from typing import Any

import pytest
from agents import Agent, RunContextWrapper

from sinan_agentic_core.registry.agent_registry import AgentDefinition
from tests.examples.conftest import load_example, record_runs

AGENT_NAME = "assistant"


@pytest.fixture
def example(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the example in isolation."""
    return load_example("simple_chat_agent", monkeypatch)


async def _run_one_turn(example: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Agent[Any]:
    """Drive ``run_chat`` through one message and ``quit``, returning the agent it ran."""
    started = record_runs(example, monkeypatch, "It is noon.")
    replies = iter(["What time is it?", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(replies))

    await example.run_chat()

    assert len(started) == 1
    return started[0]


async def test_agent_carries_the_declared_tools_and_model(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = await _run_one_turn(example, monkeypatch)

    assert agent.name == AGENT_NAME
    assert agent.model == example.assistant_agent.model
    assert [tool.name for tool in agent.tools] == example.assistant_agent.tools
    assert agent.instructions == example.assistant_agent.instructions


async def test_callable_instructions_resolve_against_the_definition(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The shape InstructionBuilder.callable() returns: it reads fields off the
    # definition, which the SDK Agent does not carry.
    def build(ctx: Any, agent_def: AgentDefinition) -> str:
        return f"You are {agent_def.description}."

    example.register_agent(dataclasses.replace(example.assistant_agent, instructions=build))

    agent = await _run_one_turn(example, monkeypatch)

    assert await agent.get_system_prompt(RunContextWrapper(None)) == (
        f"You are {example.assistant_agent.description}."
    )
