"""Shared helpers for the tests of the published examples: ``examples/``, README and docstrings.

Every example registers its agents, tools and guardrails when it is executed and
runs them through ``Runner``. Which registry globals isolate an example, and how
its run is recorded, are decided once here rather than per example test.
"""

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from agents import Agent, Runner
from agents.testing import ScriptedModel, assistant_message, function_call

from sinan_agentic_core.registry import agent_registry, guardrail_registry, tool_registry
from sinan_agentic_core.registry.agent_registry import AgentRegistry
from sinan_agentic_core.registry.guardrail_registry import GuardrailRegistry
from sinan_agentic_core.registry.tool_registry import ToolRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "examples"

FINAL_TEXT = "Here is your answer."


def isolate_registries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the test fresh registries, so what an example registers stays in the test."""
    monkeypatch.setattr(agent_registry, "_global_agent_registry", AgentRegistry())
    monkeypatch.setattr(tool_registry, "_global_registry", ToolRegistry())
    monkeypatch.setattr(guardrail_registry, "_global_registry", GuardrailRegistry())


def load_example(name: str, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load ``examples/<name>.py`` against fresh registries."""
    isolate_registries(monkeypatch)
    spec = importlib.util.spec_from_file_location(name, EXAMPLES_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def readme_example(heading: str, language: str = "python") -> str:
    """The first *language* block published under the README's *heading* line."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    _, section = readme.split(f"\n{heading}\n", 1)
    _, block = section.split(f"```{language}\n", 1)
    return block.split("```", 1)[0]


def record_runs(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch, final_output: str
) -> list[Agent[Any]]:
    """Swap the example's ``Runner`` for one answering *final_output*; return the agents it starts."""
    started: list[Agent[Any]] = []

    class RecordingRunner:
        @staticmethod
        async def run(starting_agent: Agent[Any], input: Any) -> SimpleNamespace:
            started.append(starting_agent)
            return SimpleNamespace(final_output=final_output)

    monkeypatch.setattr(example, "Runner", RecordingRunner)
    return started


async def run_tool_call(agent: Agent[Any], tool_name: str, arguments: dict[str, Any]) -> str:
    """Run *agent* on a model that calls *tool_name* once; return what the model reads back.

    A failed call does not raise: the model reads the SDK's error text instead.
    """
    model = ScriptedModel(
        [
            [function_call(tool_name, arguments, call_id="call-tool")],
            [assistant_message(FINAL_TEXT)],
        ]
    )
    agent.model = model

    result = await Runner.run(agent, "Can you help me?")

    assert result.final_output == FINAL_TEXT
    # The second model call carries what the tool returned.
    tool_result = model.last_call.input[-1]
    assert tool_result["type"] == "function_call_output"
    return tool_result["output"]
