"""The usage example at the top of ``run_config``, a registered agent run with its settings, works when copied."""

import ast
from typing import Any

import pytest
from agents.testing import ScriptedModel, assistant_message

from sinan_agentic_core import AgentDefinition, register_agent
from sinan_agentic_core.core import run_config
from tests.conftest import docstring_example
from tests.examples.conftest import FINAL_TEXT, isolate_registries

# The agent the example expects the reader to have registered.
AGENT_NAME = "my_agent"


async def test_the_registered_agent_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    isolate_registries(monkeypatch)
    model = ScriptedModel([[assistant_message(FINAL_TEXT)]])
    register_agent(
        AgentDefinition(
            name=AGENT_NAME,
            description="answers questions",
            instructions="You answer questions.",
            model=model,
        )
    )
    # The example awaits at the top level, which a plain ``exec`` refuses.
    example = compile(
        docstring_example(run_config, "Usage:"),
        run_config.__name__,
        "exec",
        flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT,
    )
    names: dict[str, Any] = {}

    await eval(example, names)

    assert names["result"].final_output == FINAL_TEXT
    # The question the example asks is what reached the model.
    assert model.last_call.input[-1]["content"] == "Hello!"
