"""The README's agent-level conditions example, a ``when:`` and its registration, works when copied."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from agents import WebSearchTool

from sinan_agentic_core import (
    AgentDefinition,
    create_agent_from_registry,
    get_agent_registry,
    load_agent_catalog,
    register_agent,
)
from tests.examples.conftest import isolate_registries, readme_example

SECTION_HEADING = "### Agent-level conditions"
AGENT_NAME = "web_search_agent"


@pytest.fixture(autouse=True)
def _fresh_registries(monkeypatch: pytest.MonkeyPatch) -> None:
    isolate_registries(monkeypatch)


def run_example(tmp_path: Path, *, web_search_enabled: bool) -> None:
    """Execute the example as published, on its own YAML, with the names it leaves to the reader."""
    agents_yaml = tmp_path / "agents.yaml"
    agents_yaml.write_text(readme_example(SECTION_HEADING, language="yaml"), encoding="utf-8")
    features = SimpleNamespace(web_search_enabled=web_search_enabled)
    names = {
        "AgentDefinition": AgentDefinition,
        "register_agent": register_agent,
        "catalog": load_agent_catalog(agents_yaml),
        "my_config": SimpleNamespace(features=features),
        "get_web_search_tool": WebSearchTool,
    }
    exec(readme_example(SECTION_HEADING), names)


def test_the_agent_is_registered_when_the_condition_holds(tmp_path: Path) -> None:
    run_example(tmp_path, web_search_enabled=True)

    agent = create_agent_from_registry(AGENT_NAME)

    assert agent.instructions
    [tool] = agent.tools
    assert isinstance(tool, WebSearchTool)


def test_the_agent_is_left_out_when_the_condition_does_not_hold(tmp_path: Path) -> None:
    run_example(tmp_path, web_search_enabled=False)

    assert get_agent_registry().list_all() == []
