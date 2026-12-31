"""The Quick Start at the top of the package, one agent registered and run, works when copied."""

import pytest
from agents.testing import assistant_message

import sinan_agentic_core
from tests.conftest import docstring_example, scripted_run
from tests.examples.conftest import FINAL_TEXT, isolate_registries


def test_the_quick_start_prints_the_agents_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    isolate_registries(monkeypatch)

    # The example builds its own runner, so the model is swapped on the class it builds from.
    with scripted_run(sinan_agentic_core.BaseAgentRunner, [assistant_message(FINAL_TEXT)]) as model:
        exec(docstring_example(sinan_agentic_core, "Quick Start:"), {})

    assert capsys.readouterr().out == f"{FINAL_TEXT}\n"
    # The question the example asks is what reached the model.
    assert model.last_call.input[-1]["content"] == "Do something"
