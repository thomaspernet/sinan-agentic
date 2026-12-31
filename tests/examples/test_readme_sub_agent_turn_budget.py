"""The README's sub-agent turn budget example, a ``turn_budget:`` and its registration, works when copied."""

from pathlib import Path

import pytest

from sinan_agentic_core import (
    AgentDefinition,
    get_agent_registry,
    load_agent_catalog,
    register_agent,
)
from tests.examples.conftest import isolate_registries, readme_example

SECTION_HEADING = "### Turn budget for sub-agents (agent-as-tool)"
AGENT_NAME = "writer_agent"


def test_the_sub_agent_is_registered_with_its_own_turn_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_registries(monkeypatch)
    agents_yaml = tmp_path / "agents.yaml"
    agents_yaml.write_text(readme_example(SECTION_HEADING, language="yaml"), encoding="utf-8")
    # The names the example leaves to the reader.
    names = {
        "AgentDefinition": AgentDefinition,
        "register_agent": register_agent,
        "catalog": load_agent_catalog(agents_yaml),
    }

    exec(readme_example(SECTION_HEADING), names)

    agent = get_agent_registry().get(AGENT_NAME)
    assert agent is not None
    assert agent.as_tool_turn_budget is not None
    assert agent.as_tool_turn_budget.default_turns == 5
