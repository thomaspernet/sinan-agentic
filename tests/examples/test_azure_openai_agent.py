"""The Azure OpenAI example builds its agent with instructions resolved against the definition."""

import dataclasses
from types import ModuleType
from typing import Any

import pytest
from agents import Agent, RunContextWrapper

from sinan_agentic_core.registry import agent_registry
from sinan_agentic_core.registry.agent_registry import AgentDefinition
from tests.examples.conftest import load_example, record_runs

AGENT_NAME = "azure_assistant"
DEPLOYMENT = "gpt-4o-deployment"


@pytest.fixture
def example(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the example with its env set and its provider stubbed."""
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", DEPLOYMENT)
    module = load_example("azure_openai_agent", monkeypatch)
    monkeypatch.setattr(module, "configure_llm_provider", lambda _config: None)
    return module


async def _run(example: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Agent[Any]:
    """Drive ``run`` through its one exchange, returning the agent it ran."""
    started = record_runs(example, monkeypatch, "Paris.")

    await example.run()

    assert len(started) == 1
    return started[0]


async def test_agent_carries_the_declared_model_and_instructions(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = await _run(example, monkeypatch)
    agent_def = agent_registry.get_agent_registry().get(AGENT_NAME)
    assert agent_def is not None

    assert agent.name == AGENT_NAME
    assert agent.model == DEPLOYMENT
    assert agent.tools == []
    assert await agent.get_system_prompt(RunContextWrapper(None)) == agent_def.instructions


async def test_callable_instructions_resolve_against_the_definition(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The shape InstructionBuilder.callable() returns: it reads fields off the
    # definition, which the SDK Agent does not carry.
    def build(ctx: Any, agent_def: AgentDefinition) -> str:
        return f"You are {agent_def.description}."

    register = example.register_agent

    def register_with_callable(agent_def: AgentDefinition) -> None:
        register(dataclasses.replace(agent_def, instructions=build))

    monkeypatch.setattr(example, "register_agent", register_with_callable)

    agent = await _run(example, monkeypatch)
    agent_def = agent_registry.get_agent_registry().get(AGENT_NAME)
    assert agent_def is not None

    assert await agent.get_system_prompt(RunContextWrapper(None)) == (
        f"You are {agent_def.description}."
    )
