"""The simple chat example builds its agent with instructions resolved against the definition."""

import dataclasses
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from agents import Agent, RunContextWrapper

from sinan_agentic_core.registry import agent_registry, tool_registry
from sinan_agentic_core.registry.agent_registry import AgentDefinition, AgentRegistry
from sinan_agentic_core.registry.tool_registry import ToolRegistry

EXAMPLE_PATH = Path(__file__).resolve().parents[2] / "examples" / "simple_chat_agent.py"
AGENT_NAME = "assistant"


@pytest.fixture
def example(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the example against fresh registries, so its import-time registrations stay here."""
    monkeypatch.setattr(agent_registry, "_global_agent_registry", AgentRegistry())
    monkeypatch.setattr(tool_registry, "_global_registry", ToolRegistry())
    spec = importlib.util.spec_from_file_location("simple_chat_agent", EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def _run_one_turn(example: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Agent[Any]:
    """Drive ``run_chat`` through one message and ``quit``, returning the agent it ran."""
    started: list[Agent[Any]] = []

    class RecordingRunner:
        @staticmethod
        async def run(starting_agent: Agent[Any], input: Any) -> SimpleNamespace:
            started.append(starting_agent)
            return SimpleNamespace(final_output="It is noon.")

    replies = iter(["What time is it?", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(replies))
    monkeypatch.setattr(example, "Runner", RecordingRunner)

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
