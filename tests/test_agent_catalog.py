"""Tests for AgentCatalog — tool groups, conditional tools, agent-level conditions, knowledge."""

import textwrap
from types import SimpleNamespace
from typing import Any

import pytest
from agents import CodeInterpreterTool, RunContextWrapper
from pydantic import ValidationError

from sinan_agentic_core.core.capabilities import Capability
from sinan_agentic_core.core.model_retry import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_RETRY_TRIGGERS,
    RetryTrigger,
)
from sinan_agentic_core.core.tool_error_recovery import ToolErrorRecovery
from sinan_agentic_core.core.turn_budget import (
    DEFAULT_EXTENSION_SIZE,
    DEFAULT_MAX_EXTENSIONS,
    DEFAULT_REMINDER_AT,
    DEFAULT_TURNS,
    TurnBudget,
    TurnBudgetConfig,
)
from sinan_agentic_core.registry.agent_catalog import (
    AgentCatalog,
    AgentYamlEntry,
    CapabilityRef,
    _check_capabilities_registered,
    _check_condition,
    _load_knowledge_dir,
    _parse_capabilities,
    _resolve_dot_path,
    _resolve_knowledge,
    _resolve_tools,
    _ToolEntry,
    load_agent_catalog,
)
from sinan_agentic_core.registry.capability_registry import (
    CapabilityNotFoundError,
    get_capability_registry,
    register_capability,
)
from sinan_agentic_core.registry.hosted_tools import (
    CodeInterpreterNetworkPolicy,
    CodeInterpreterSettings,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(**kwargs) -> SimpleNamespace:
    """Build a nested SimpleNamespace from dot-path kwargs.

    Example: _make_config(**{"agents.web_search.enabled": True})
    """
    root = SimpleNamespace()
    for path, value in kwargs.items():
        parts = path.split(".")
        current = root
        for part in parts[:-1]:
            if not hasattr(current, part):
                setattr(current, part, SimpleNamespace())
            current = getattr(current, part)
        setattr(current, parts[-1], value)
    return root


# ---------------------------------------------------------------------------
# _resolve_dot_path
# ---------------------------------------------------------------------------


class TestResolveDotPath:
    def test_simple_path(self):
        cfg = _make_config(**{"agents.web_search.enabled": True})
        assert _resolve_dot_path(cfg, "agents.web_search.enabled") is True

    def test_missing_segment_returns_none(self):
        cfg = SimpleNamespace()
        assert _resolve_dot_path(cfg, "agents.web_search.enabled") is None

    def test_single_segment(self):
        cfg = SimpleNamespace(debug=True)
        assert _resolve_dot_path(cfg, "debug") is True

    def test_falsy_value(self):
        cfg = _make_config(**{"feature.enabled": False})
        assert _resolve_dot_path(cfg, "feature.enabled") is False


# ---------------------------------------------------------------------------
# _check_condition
# ---------------------------------------------------------------------------


class TestCheckCondition:
    def test_no_when_returns_true(self):
        assert _check_condition(None, None) is True
        assert _check_condition("", None) is True

    def test_no_config_returns_false(self):
        assert _check_condition("agents.web_search.enabled", None) is False

    def test_truthy_condition(self):
        cfg = _make_config(**{"agents.web_search.enabled": True})
        assert _check_condition("agents.web_search.enabled", cfg) is True

    def test_falsy_condition(self):
        cfg = _make_config(**{"agents.web_search.enabled": False})
        assert _check_condition("agents.web_search.enabled", cfg) is False

    def test_missing_path_is_false(self):
        cfg = SimpleNamespace()
        assert _check_condition("agents.web_search.enabled", cfg) is False


# ---------------------------------------------------------------------------
# _resolve_tools
# ---------------------------------------------------------------------------


def _entries(*declared: Any) -> list[_ToolEntry]:
    return [_ToolEntry.model_validate(entry) for entry in declared]


class TestResolveTools:
    def test_plain_strings(self):
        assert _resolve_tools(_entries("a", "b", "c"), {}, None) == ["a", "b", "c"]

    def test_group_expansion(self):
        groups = {"nav": ["discover", "search", "read"]}
        result = _resolve_tools(_entries({"group": "nav"}, "think"), groups, None)
        assert result == ["discover", "search", "read", "think"]

    def test_unknown_group_raises(self):
        with pytest.raises(KeyError, match="Tool group 'missing'"):
            _resolve_tools(_entries({"group": "missing"}), {}, None)

    def test_conditional_tool_included(self):
        cfg = _make_config(**{"feature.enabled": True})
        entries = _entries({"tool": "web_search", "when": "feature.enabled"})
        assert _resolve_tools(entries, {}, cfg) == ["web_search"]

    def test_conditional_tool_excluded(self):
        cfg = _make_config(**{"feature.enabled": False})
        entries = _entries({"tool": "web_search", "when": "feature.enabled"})
        assert _resolve_tools(entries, {}, cfg) == []

    def test_conditional_without_config_excluded(self):
        entries = _entries({"tool": "web_search", "when": "feature.enabled"})
        assert _resolve_tools(entries, {}, None) == []

    def test_conditional_without_when_included(self):
        assert _resolve_tools(_entries({"tool": "web_search"}), {}, None) == ["web_search"]

    def test_mixed_entries(self):
        groups = {"reasoning": ["think", "plan"]}
        cfg = _make_config(**{"web.enabled": True, "beta.enabled": False})
        entries = _entries(
            "base_tool",
            {"group": "reasoning"},
            {"tool": "web_search", "when": "web.enabled"},
            {"tool": "beta_tool", "when": "beta.enabled"},
        )
        result = _resolve_tools(entries, groups, cfg)
        assert result == ["base_tool", "think", "plan", "web_search"]

    def test_empty_list(self):
        assert _resolve_tools([], {}, None) == []


# ---------------------------------------------------------------------------
# AgentCatalog
# ---------------------------------------------------------------------------


class TestAgentCatalog:
    def _make_catalog(self):
        return AgentCatalog(
            tool_groups={"nav": ["discover", "search"]},
            raw_agents={
                "chatbot": {
                    "model": "reasoning",
                    "description": "Main agent",
                    "tools": [
                        {"group": "nav"},
                        "think",
                        {"tool": "web_search", "when": "web.enabled"},
                    ],
                },
                "web_agent": {
                    "model": "fast",
                    "description": "Web search",
                    "tools": [],
                    "when": "web.enabled",
                },
                "always_on": {
                    "model": "default",
                    "description": "Always enabled",
                    "tools": ["tool_a"],
                },
            },
        )

    def test_get_resolves_groups_and_conditions(self):
        catalog = self._make_catalog()
        cfg = _make_config(**{"web.enabled": True})
        entry = catalog.get("chatbot", config=cfg)
        assert entry.model == "reasoning"
        assert entry.tools == ["discover", "search", "think", "web_search"]

    def test_get_without_config_skips_conditionals(self):
        catalog = self._make_catalog()
        entry = catalog.get("chatbot")
        assert entry.tools == ["discover", "search", "think"]

    def test_get_missing_agent_raises(self):
        catalog = self._make_catalog()
        with pytest.raises(KeyError, match="not found"):
            catalog.get("nonexistent")

    def test_get_resolves_guardrails(self):
        catalog = AgentCatalog(
            tool_groups={},
            raw_agents={
                "guarded": {
                    "model": "reasoning",
                    "description": "Guarded agent",
                    "guardrails": ["block_pii", "block_destructive_cypher"],
                },
            },
        )
        entry = catalog.get("guarded")
        assert entry.guardrails == ["block_pii", "block_destructive_cypher"]

    def test_get_defaults_guardrails_to_empty(self):
        catalog = self._make_catalog()
        assert catalog.get("always_on").guardrails == []

    def test_is_enabled_true(self):
        catalog = self._make_catalog()
        cfg = _make_config(**{"web.enabled": True})
        assert catalog.is_enabled("web_agent", config=cfg) is True

    def test_is_enabled_false(self):
        catalog = self._make_catalog()
        cfg = _make_config(**{"web.enabled": False})
        assert catalog.is_enabled("web_agent", config=cfg) is False

    def test_is_enabled_no_when_always_true(self):
        catalog = self._make_catalog()
        assert catalog.is_enabled("always_on") is True

    def test_is_enabled_missing_agent_false(self):
        catalog = self._make_catalog()
        assert catalog.is_enabled("nonexistent") is False

    def test_is_enabled_no_config_false(self):
        catalog = self._make_catalog()
        assert catalog.is_enabled("web_agent") is False

    def test_list_agents(self):
        catalog = self._make_catalog()
        assert set(catalog.list_agents()) == {"chatbot", "web_agent", "always_on"}


# ---------------------------------------------------------------------------
# AgentCatalog copies the caller's maps
# ---------------------------------------------------------------------------


class TestAgentCatalogCopiesTheCallersMaps:
    """The catalog owns its data, so a later edit to a caller's dict cannot reach it."""

    def test_a_new_agent_added_after_construction_is_not_visible(self):
        raw_agents = {"chatbot": {"model": "reasoning", "description": "Main"}}
        catalog = AgentCatalog(tool_groups={}, raw_agents=raw_agents)

        raw_agents["late_agent"] = {"model": "fast", "description": "Added late"}

        assert catalog.list_agents() == ["chatbot"]

    def test_an_edit_inside_an_agent_block_is_not_visible(self):
        raw_agents: dict[str, dict[str, Any]] = {
            "chatbot": {"model": "reasoning", "description": "Main"}
        }
        catalog = AgentCatalog(tool_groups={}, raw_agents=raw_agents)

        raw_agents["chatbot"]["model"] = "fast"

        assert catalog.get("chatbot").model == "reasoning"

    def test_an_edit_inside_a_tool_group_is_not_visible(self):
        tool_groups = {"nav": ["discover"]}
        catalog = AgentCatalog(
            tool_groups=tool_groups,
            raw_agents={
                "chatbot": {
                    "model": "reasoning",
                    "description": "Main",
                    "tools": [{"group": "nav"}],
                },
            },
        )

        tool_groups["nav"].append("search")

        assert catalog.get("chatbot").tools == ["discover"]

    def test_an_edit_to_the_knowledge_map_is_not_visible(self):
        knowledge = {"global": "Graph model."}
        catalog = AgentCatalog(
            tool_groups={},
            raw_agents={
                "chatbot": {
                    "model": "reasoning",
                    "description": "Main",
                    "knowledge": ["global", "late_scope"],
                },
            },
            knowledge=knowledge,
        )

        knowledge["late_scope"] = "Added late."

        assert catalog.get("chatbot").knowledge_text == "Graph model."

    def test_a_new_mcp_server_added_after_construction_is_not_visible(self):
        raw_mcp_servers: dict[str, dict[str, Any]] = {"knowledge_graph": {"description": "Graph"}}
        catalog = AgentCatalog(tool_groups={}, raw_agents={}, raw_mcp_servers=raw_mcp_servers)

        raw_mcp_servers["late_server"] = {"description": "Added late"}

        assert catalog.list_mcp_servers() == ["knowledge_graph"]

    def test_two_catalogs_built_from_the_same_data_are_independent_snapshots(self):
        raw_agents: dict[str, dict[str, Any]] = {
            "chatbot": {"model": "reasoning", "description": "Main"}
        }

        first = AgentCatalog(tool_groups={}, raw_agents=raw_agents)
        raw_agents["chatbot"]["model"] = "fast"
        second = AgentCatalog(tool_groups={}, raw_agents=raw_agents)

        assert first.get("chatbot").model == "reasoning"
        assert second.get("chatbot").model == "fast"


# ---------------------------------------------------------------------------
# Resolved entries own their values
# ---------------------------------------------------------------------------


class _ScopedCapability(Capability):
    """Custom capability whose config nests a mutable value."""

    def __init__(self, scopes: list[str]) -> None:
        self.scopes = scopes

    def instructions(self, ctx: RunContextWrapper[Any]) -> str | None:
        return f"scoped({','.join(self.scopes)})"


@pytest.fixture
def scoped_capability_registered():
    """Register a capability taking a nested config value, then clean up."""
    name = "_test_scoped_capability"

    @register_capability(name)
    def factory(config: dict[str, Any]) -> Capability:
        return _ScopedCapability(**config)

    yield name
    get_capability_registry()._factories.pop(name, None)


class TestResolvedEntriesOwnTheirValues:
    """A resolved entry is a snapshot too, so editing it cannot reach the catalog.

    Pydantic rebuilds the containers it has a declared type for and stops at
    ``Any``, so a value nested inside a tool rule or inside a capability's
    ``config`` is what the catalog would otherwise hand out by reference.
    """

    @staticmethod
    def _catalog(capability_name: str) -> AgentCatalog:
        return AgentCatalog(
            tool_groups={},
            raw_agents={
                "chatbot": {
                    "model": "reasoning",
                    "description": "Main",
                    "tool_rules": {"discover": {"after": ["think"]}},
                    "capabilities": [
                        {"name": capability_name, "config": {"scopes": ["read"]}},
                    ],
                },
            },
        )

    def test_an_edit_inside_a_tool_rule_is_not_visible(self, scoped_capability_registered):
        catalog = self._catalog(scoped_capability_registered)

        catalog.get("chatbot").tool_rules["discover"]["after"].append("late")

        assert catalog.get("chatbot").tool_rules == {"discover": {"after": ["think"]}}

    def test_a_tool_rule_added_to_a_resolved_entry_is_not_visible(
        self, scoped_capability_registered
    ):
        catalog = self._catalog(scoped_capability_registered)

        catalog.get("chatbot").tool_rules["late_tool"] = {"after": []}

        assert list(catalog.get("chatbot").tool_rules) == ["discover"]

    def test_an_edit_inside_a_capability_config_is_not_visible(self, scoped_capability_registered):
        catalog = self._catalog(scoped_capability_registered)

        catalog.get("chatbot").capabilities[0].config["scopes"].append("write")

        assert catalog.get("chatbot").capabilities[0].config == {"scopes": ["read"]}

    def test_two_entries_do_not_share_a_tool_rule(self, scoped_capability_registered):
        catalog = self._catalog(scoped_capability_registered)
        first = catalog.get("chatbot")
        second = catalog.get("chatbot")

        first.tool_rules["discover"]["after"].append("late")

        assert second.tool_rules["discover"]["after"] == ["think"]

    def test_two_entries_do_not_share_a_capability_config(self, scoped_capability_registered):
        catalog = self._catalog(scoped_capability_registered)
        first = catalog.get("chatbot")
        second = catalog.get("chatbot")

        first.capabilities[0].config["scopes"].append("write")

        assert second.capabilities[0].config["scopes"] == ["read"]

    def test_a_capability_built_from_a_resolved_entry_is_not_shared(
        self, scoped_capability_registered
    ):
        catalog = self._catalog(scoped_capability_registered)
        built = catalog.get("chatbot").build_capabilities()

        scoped = [cap for cap in built if isinstance(cap, _ScopedCapability)]
        scoped[0].scopes.append("write")

        assert catalog.get("chatbot").capabilities[0].config == {"scopes": ["read"]}

    def test_the_declared_values_survive_the_copy(self, scoped_capability_registered):
        entry = self._catalog(scoped_capability_registered).get("chatbot")

        assert entry.tool_rules == {"discover": {"after": ["think"]}}
        assert entry.capabilities == [
            CapabilityRef(name=scoped_capability_registered, config={"scopes": ["read"]})
        ]


# ---------------------------------------------------------------------------
# load_agent_catalog
# ---------------------------------------------------------------------------


class TestLoadAgentCatalog:
    def test_load_from_file(self, tmp_path):
        yaml_content = textwrap.dedent("""\
            tool_groups:
              reasoning: [think, plan]

            agents:
              my_agent:
                model: fast
                description: Test agent
                tools:
                  - group: reasoning
                  - custom_tool
                  - tool: optional
                    when: feature.on
        """)
        path = tmp_path / "agents.yaml"
        path.write_text(yaml_content)

        catalog = load_agent_catalog(path)
        assert "my_agent" in catalog.list_agents()

        # Without config — conditional skipped
        entry = catalog.get("my_agent")
        assert entry.tools == ["think", "plan", "custom_tool"]

        # With config — conditional included
        cfg = _make_config(**{"feature.on": True})
        entry = catalog.get("my_agent", config=cfg)
        assert entry.tools == ["think", "plan", "custom_tool", "optional"]

    def test_load_missing_file_returns_empty(self, tmp_path):
        catalog = load_agent_catalog(tmp_path / "nonexistent.yaml")
        assert catalog.list_agents() == []

    def test_load_empty_file(self, tmp_path):
        path = tmp_path / "agents.yaml"
        path.write_text("")
        catalog = load_agent_catalog(path)
        assert catalog.list_agents() == []

    def test_load_no_tool_groups(self, tmp_path):
        yaml_content = textwrap.dedent("""\
            agents:
              simple:
                model: default
                description: No groups
                tools: [a, b]
        """)
        path = tmp_path / "agents.yaml"
        path.write_text(yaml_content)

        catalog = load_agent_catalog(path)
        entry = catalog.get("simple")
        assert entry.tools == ["a", "b"]

    @pytest.mark.parametrize("key", ["mcp_server", "tool_group", "default"])
    def test_an_unknown_top_level_key_fails_the_load(self, tmp_path, key: str) -> None:
        """A misspelt block fails the load naming the file and the key, not drops the block."""
        path = tmp_path / "agents.yaml"
        path.write_text(f"{key}: {{}}\n")

        with pytest.raises(
            ValueError,
            match=rf"Agents file '{path}' has an invalid '{key}': "
            r"Extra inputs are not permitted \(got \{\}\)",
        ) as excinfo:
            load_agent_catalog(path)

        assert isinstance(excinfo.value.__cause__, ValidationError)

    @pytest.mark.parametrize("content", ["- my_agent\n", "false\n", "0\n"])
    def test_a_root_that_is_not_a_mapping_fails_the_load(self, tmp_path, content: str) -> None:
        """A list or falsy scalar root fails naming the file, not an ``AttributeError``."""
        path = tmp_path / "agents.yaml"
        path.write_text(content)

        with pytest.raises(
            ValueError,
            match=rf"Agents file '{path}' is invalid: Input should be a valid dictionary",
        ) as excinfo:
            load_agent_catalog(path)

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_every_declared_block_is_read(self, tmp_path) -> None:
        """The four top-level blocks the file may declare all reach the catalog."""
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
            tool_groups:
              nav: [search]
            defaults:
              effort: low
            mcp_servers:
              graph:
                tools: [search]
            agents:
              simple:
                model: default
                description: Reads every block
                tools:
                  - group: nav
        """))

        catalog = load_agent_catalog(path)

        entry = catalog.get("simple")
        assert (entry.tools, entry.effort) == (["search"], "low")
        assert catalog.get_mcp_server("graph").tools == ["search"]


# ---------------------------------------------------------------------------
# AgentYamlEntry
# ---------------------------------------------------------------------------


class TestAgentYamlEntry:
    def test_defaults(self):
        entry = AgentYamlEntry(model="fast", description="test")
        assert entry.tools == []
        assert entry.knowledge_text == ""

    def test_with_tools(self):
        entry = AgentYamlEntry(model="fast", description="test", tools=["a", "b"])
        assert entry.tools == ["a", "b"]

    def test_with_knowledge(self):
        entry = AgentYamlEntry(model="fast", description="test", knowledge_text="Domain knowledge.")
        assert entry.knowledge_text == "Domain knowledge."

    def test_no_turn_budget_by_default(self):
        entry = AgentYamlEntry(model="fast", description="test")
        assert entry.turn_budget is None

    def test_build_turn_budget_none_when_not_configured(self):
        entry = AgentYamlEntry(model="fast", description="test")
        assert entry.build_turn_budget() is None

    def test_build_turn_budget_creates_budget(self):
        entry = AgentYamlEntry(
            model="fast",
            description="test",
            max_turns=30,
            turn_budget=TurnBudgetConfig(
                default_turns=15,
                reminder_at=3,
                max_extensions=2,
                extension_size=5,
            ),
        )
        budget = entry.build_turn_budget()
        assert budget is not None
        assert budget.default_turns == 15
        assert budget.reminder_at == 3
        assert budget.max_extensions == 2
        assert budget.extension_size == 5
        assert budget.absolute_max == 30

    def test_build_turn_budget_defaults_absolute_max(self):
        entry = AgentYamlEntry(
            model="fast",
            description="test",
            turn_budget=TurnBudgetConfig(default_turns=8),
        )
        budget = entry.build_turn_budget()
        assert budget.absolute_max == 25  # fallback when max_turns is None


# ---------------------------------------------------------------------------
# _resolve_knowledge
# ---------------------------------------------------------------------------


class TestResolveKnowledge:
    def test_empty_scopes(self):
        assert _resolve_knowledge([], {"global": "content"}) == ""

    def test_single_scope(self):
        knowledge = {"global": "Global knowledge."}
        assert _resolve_knowledge(["global"], knowledge) == "Global knowledge."

    def test_multiple_scopes_concatenated(self):
        knowledge = {"global": "Global.", "chatbot": "Chatbot."}
        result = _resolve_knowledge(["global", "chatbot"], knowledge)
        assert result == "Global.\n\nChatbot."

    def test_missing_scope_skipped(self):
        knowledge = {"global": "Global."}
        result = _resolve_knowledge(["global", "missing"], knowledge)
        assert result == "Global."

    def test_all_scopes_missing(self):
        assert _resolve_knowledge(["missing"], {}) == ""

    def test_whitespace_stripped(self):
        knowledge = {"global": "  Global.  \n"}
        assert _resolve_knowledge(["global"], knowledge) == "Global."


# ---------------------------------------------------------------------------
# _load_knowledge_dir
# ---------------------------------------------------------------------------


class TestLoadKnowledgeDir:
    def test_loads_yaml_files(self, tmp_path):
        (tmp_path / "global.yaml").write_text("content: |\n  Global knowledge.\n")
        (tmp_path / "chatbot.yaml").write_text("content: |\n  Chatbot knowledge.\n")

        result = _load_knowledge_dir(tmp_path)
        assert "global" in result
        assert "chatbot" in result
        assert "Global knowledge." in result["global"]
        assert "Chatbot knowledge." in result["chatbot"]

    def test_ignores_non_yaml_files(self, tmp_path):
        (tmp_path / "global.yaml").write_text("content: |\n  Global.\n")
        (tmp_path / "notes.md").write_text("Not a knowledge file.")

        result = _load_knowledge_dir(tmp_path)
        assert "global" in result
        assert "notes" not in result

    def test_skips_empty_content(self, tmp_path):
        (tmp_path / "empty.yaml").write_text("content: ''")

        result = _load_knowledge_dir(tmp_path)
        assert "empty" not in result

    def test_nonexistent_dir(self, tmp_path):
        result = _load_knowledge_dir(tmp_path / "nonexistent")
        assert result == {}

    def test_empty_dir(self, tmp_path):
        result = _load_knowledge_dir(tmp_path)
        assert result == {}

    def test_an_empty_file_declares_no_knowledge(self, tmp_path):
        (tmp_path / "global.yaml").write_text("")

        assert _load_knowledge_dir(tmp_path) == {}

    def test_a_file_that_is_not_a_mapping_fails(self, tmp_path):
        (tmp_path / "global.yaml").write_text("- Graph model.\n")

        with pytest.raises(
            ValueError,
            match=r"Knowledge file 'global' is invalid: Input should be a valid dictionary",
        ) as excinfo:
            _load_knowledge_dir(tmp_path)

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_falsy_file_that_is_not_a_mapping_fails(self, tmp_path):
        (tmp_path / "global.yaml").write_text("false\n")

        with pytest.raises(
            ValueError,
            match=r"Knowledge file 'global' is invalid: Input should be a valid dictionary",
        ) as excinfo:
            _load_knowledge_dir(tmp_path)

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_content_that_is_not_a_string_fails(self, tmp_path):
        (tmp_path / "global.yaml").write_text("content: [Graph model.]\n")

        with pytest.raises(
            ValueError,
            match=r"Knowledge file 'global' has an invalid 'content': "
            r"Input should be a valid string \(got \['Graph model.'\]\)",
        ) as excinfo:
            _load_knowledge_dir(tmp_path)

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_misspelt_content_key_fails(self, tmp_path):
        (tmp_path / "global.yaml").write_text("contents: Graph model.\n")

        with pytest.raises(
            ValueError,
            match=r"Knowledge file 'global' has an invalid 'contents': "
            r"Extra inputs are not permitted \(got 'Graph model.'\)",
        ) as excinfo:
            _load_knowledge_dir(tmp_path)

        assert isinstance(excinfo.value.__cause__, ValidationError)


# ---------------------------------------------------------------------------
# AgentCatalog with knowledge
# ---------------------------------------------------------------------------


class TestAgentCatalogKnowledge:
    def test_get_resolves_knowledge(self):
        catalog = AgentCatalog(
            tool_groups={},
            raw_agents={
                "chatbot": {
                    "model": "reasoning",
                    "description": "Main",
                    "tools": [],
                    "knowledge": ["global", "chatbot"],
                },
            },
            knowledge={"global": "Graph model.", "chatbot": "Tool workflows."},
        )
        entry = catalog.get("chatbot")
        assert entry.knowledge_text == "Graph model.\n\nTool workflows."

    def test_no_knowledge_key_returns_empty(self):
        catalog = AgentCatalog(
            tool_groups={},
            raw_agents={
                "simple": {"model": "fast", "description": "No knowledge", "tools": []},
            },
            knowledge={"global": "Something."},
        )
        entry = catalog.get("simple")
        assert entry.knowledge_text == ""

    def test_no_knowledge_loaded_returns_empty(self):
        catalog = AgentCatalog(
            tool_groups={},
            raw_agents={
                "chatbot": {
                    "model": "fast",
                    "description": "Test",
                    "tools": [],
                    "knowledge": ["global"],
                },
            },
        )
        entry = catalog.get("chatbot")
        assert entry.knowledge_text == ""


class TestDeclaredKnowledgeIsValidatedAtLoad:
    """The knowledge list depends on no config, so the load validates it, naming the agent."""

    @staticmethod
    def _catalog(knowledge: Any) -> AgentCatalog:
        return AgentCatalog(
            tool_groups={},
            raw_agents={
                "researcher": {
                    "model": "fast",
                    "description": "Reads papers",
                    "knowledge": knowledge,
                },
            },
            knowledge={"global": "Graph model."},
        )

    def test_a_scope_that_is_not_a_name_fails(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"Agent 'researcher' has an invalid 'knowledge.1': "
            r"Input should be a valid string \(got 5\)",
        ) as excinfo:
            self._catalog(["global", 5])

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_knowledge_value_that_is_not_a_list_fails(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"Agent 'researcher' has an invalid 'knowledge': "
            r"Input should be a valid list \(got 'global'\)",
        ) as excinfo:
            self._catalog("global")

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_nested_list_fails(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"Agent 'researcher' has an invalid 'knowledge.0': "
            r"Input should be a valid string \(got \['global'\]\)",
        ) as excinfo:
            self._catalog([["global"]])

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_null_knowledge_declares_no_scope(self) -> None:
        assert self._catalog(None).get("researcher").knowledge_text == ""

    def test_a_bad_scope_in_yaml_fails_load_agent_catalog(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                agents:
                  researcher:
                    model: fast
                    description: Reads papers
                    knowledge: [global, 5]
            """))
        with pytest.raises(ValueError, match=r"Agent 'researcher' has an invalid 'knowledge.1'"):
            load_agent_catalog(path)


class TestDeclaredToolGroupsAreValidatedAtLoad:
    """Each group is a list of tool names, checked at load and named as the group's entry."""

    @staticmethod
    def _catalog(tool_groups: Any) -> AgentCatalog:
        return AgentCatalog(
            tool_groups=tool_groups,
            raw_agents={
                "researcher": {
                    "model": "fast",
                    "description": "Reads papers",
                    "tools": [{"group": "nav"}],
                },
            },
        )

    def test_a_group_declared_as_a_string_fails(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"The 'tool_groups' block has an invalid 'nav': "
            r"Input should be a valid list \(got 'search'\)",
        ) as excinfo:
            self._catalog({"nav": "search"})

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_tool_in_a_group_that_is_not_a_name_fails_at_load(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"The 'tool_groups' block has an invalid 'nav.1': "
            r"Input should be a valid string \(got 5\)",
        ) as excinfo:
            self._catalog({"nav": ["discover", 5]})

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_block_that_is_not_a_mapping_fails(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"The 'tool_groups' block is invalid: Input should be a valid dictionary",
        ) as excinfo:
            self._catalog(["discover"])

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_valid_group_expands_on_get(self) -> None:
        catalog = self._catalog({"nav": ["discover", "search"]})

        assert catalog.get("researcher").tools == ["discover", "search"]

    def test_a_null_block_declares_no_group(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                tool_groups:
                agents:
                  researcher:
                    model: fast
                    description: Reads papers
                    tools: [discover]
            """))

        assert load_agent_catalog(path).get("researcher").tools == ["discover"]

    def test_a_bad_group_in_yaml_fails_load_agent_catalog(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                tool_groups:
                  nav: search
                agents:
                  researcher:
                    model: fast
                    description: Reads papers
                    tools:
                      - group: nav
            """))
        with pytest.raises(ValueError, match=r"The 'tool_groups' block has an invalid 'nav'"):
            load_agent_catalog(path)


class TestDeclaredAgentsBlockIsValidatedAtLoad:
    """The ``agents:`` block is a mapping of agent names to entry mappings, checked at load."""

    @staticmethod
    def _catalog(raw_agents: Any) -> AgentCatalog:
        return AgentCatalog(tool_groups={}, raw_agents=raw_agents)

    def test_a_block_that_is_not_a_mapping_fails(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"The 'agents' block is invalid: Input should be a valid dictionary",
        ) as excinfo:
            self._catalog(["researcher"])

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_an_entry_that_is_not_a_mapping_names_the_agent(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"The 'agents' block has an invalid 'researcher': "
            r"Input should be a valid dictionary \(got 'model'\)",
        ) as excinfo:
            self._catalog({"researcher": "model"})

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_null_block_declares_no_agent(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text("agents:\n")

        assert load_agent_catalog(path).list_agents() == []

    def test_a_list_block_in_yaml_fails_load_agent_catalog(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text("agents: [researcher]\n")

        with pytest.raises(
            ValueError,
            match=r"The 'agents' block is invalid: Input should be a valid dictionary",
        ) as excinfo:
            load_agent_catalog(path)

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_scalar_entry_in_yaml_fails_load_agent_catalog(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text("agents:\n  researcher: oops\n")

        with pytest.raises(
            ValueError,
            match=r"The 'agents' block has an invalid 'researcher': "
            r"Input should be a valid dictionary \(got 'oops'\)",
        ):
            load_agent_catalog(path)


# ---------------------------------------------------------------------------
# load_agent_catalog with knowledge_dir
# ---------------------------------------------------------------------------


class TestLoadAgentCatalogWithKnowledge:
    def test_load_with_knowledge_dir(self, tmp_path):
        yaml_content = textwrap.dedent("""\
            agents:
              chatbot:
                model: reasoning
                description: Main agent
                tools: []
                knowledge: [global, chatbot]
              simple:
                model: fast
                description: No knowledge
                tools: []
        """)
        (tmp_path / "agents.yaml").write_text(yaml_content)
        kdir = tmp_path / "knowledge"
        kdir.mkdir()
        (kdir / "global.yaml").write_text("content: |\n  Graph model.\n")
        (kdir / "chatbot.yaml").write_text("content: |\n  Tool workflows.\n")

        catalog = load_agent_catalog(tmp_path / "agents.yaml", knowledge_dir=kdir)

        entry = catalog.get("chatbot")
        assert "Graph model." in entry.knowledge_text
        assert "Tool workflows." in entry.knowledge_text

        simple = catalog.get("simple")
        assert simple.knowledge_text == ""

    def test_a_malformed_knowledge_file_fails_the_load(self, tmp_path):
        (tmp_path / "agents.yaml").write_text("agents: {}\n")
        kdir = tmp_path / "knowledge"
        kdir.mkdir()
        (kdir / "global.yaml").write_text("- Graph model.\n")

        with pytest.raises(
            ValueError,
            match=r"Knowledge file 'global' is invalid: Input should be a valid dictionary",
        ) as excinfo:
            load_agent_catalog(tmp_path / "agents.yaml", knowledge_dir=kdir)

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_relative_knowledge_dir(self, tmp_path):
        yaml_content = textwrap.dedent("""\
            agents:
              agent:
                model: fast
                description: Test
                tools: []
                knowledge: [global]
        """)
        (tmp_path / "agents.yaml").write_text(yaml_content)
        kdir = tmp_path / "knowledge"
        kdir.mkdir()
        (kdir / "global.yaml").write_text("content: |\n  Domain info.\n")

        catalog = load_agent_catalog(tmp_path / "agents.yaml", knowledge_dir="knowledge")
        entry = catalog.get("agent")
        assert "Domain info." in entry.knowledge_text

    def test_no_knowledge_dir_param(self, tmp_path):
        yaml_content = textwrap.dedent("""\
            agents:
              agent:
                model: fast
                description: Test
                tools: []
                knowledge: [global]
        """)
        (tmp_path / "agents.yaml").write_text(yaml_content)

        catalog = load_agent_catalog(tmp_path / "agents.yaml")
        entry = catalog.get("agent")
        assert entry.knowledge_text == ""


# ---------------------------------------------------------------------------
# TurnBudgetConfig + catalog integration
# ---------------------------------------------------------------------------


class TestCatalogTurnBudget:
    def test_load_turn_budget_from_yaml(self, tmp_path):
        yaml_content = textwrap.dedent("""\
            agents:
              chatbot:
                model: reasoning
                max_turns: 30
                description: Main agent
                tools: []
                turn_budget:
                  default_turns: 15
                  reminder_at: 3
                  max_extensions: 2
                  extension_size: 5
        """)
        (tmp_path / "agents.yaml").write_text(yaml_content)
        catalog = load_agent_catalog(tmp_path / "agents.yaml")
        entry = catalog.get("chatbot")

        assert entry.turn_budget is not None
        assert entry.turn_budget.default_turns == 15
        assert entry.turn_budget.reminder_at == 3
        assert entry.turn_budget.max_extensions == 2
        assert entry.turn_budget.extension_size == 5

        budget = entry.build_turn_budget()
        assert budget.absolute_max == 30
        assert budget.default_turns == 15

    def test_an_empty_mapping_opts_in_with_defaults(self, tmp_path):
        """``turn_budget: {}`` is a declaration, not an absence."""
        yaml_content = textwrap.dedent("""\
            agents:
              agent:
                model: fast
                max_turns: 25
                description: Test
                tools: []
                turn_budget: {}
        """)
        (tmp_path / "agents.yaml").write_text(yaml_content)
        entry = load_agent_catalog(tmp_path / "agents.yaml").get("agent")

        assert entry.turn_budget is not None
        assert entry.turn_budget.default_turns == DEFAULT_TURNS
        assert entry.turn_budget.reminder_at == DEFAULT_REMINDER_AT
        assert entry.turn_budget.max_extensions == DEFAULT_MAX_EXTENSIONS
        assert entry.turn_budget.extension_size == DEFAULT_EXTENSION_SIZE
        assert entry.build_turn_budget() is not None

    def test_an_explicitly_null_key_opts_out(self, tmp_path):
        """A key with no value is an absence, same as omitting it."""
        yaml_content = textwrap.dedent("""\
            agents:
              agent:
                model: fast
                max_turns: 25
                description: Test
                tools: []
                turn_budget:
        """)
        (tmp_path / "agents.yaml").write_text(yaml_content)
        entry = load_agent_catalog(tmp_path / "agents.yaml").get("agent")

        assert entry.turn_budget is None
        assert entry.build_turn_budget() is None

    def test_no_turn_budget_in_yaml(self, tmp_path):
        yaml_content = textwrap.dedent("""\
            agents:
              simple:
                model: fast
                max_turns: 10
                description: Simple agent
                tools: []
        """)
        (tmp_path / "agents.yaml").write_text(yaml_content)
        catalog = load_agent_catalog(tmp_path / "agents.yaml")
        entry = catalog.get("simple")

        assert entry.turn_budget is None
        assert entry.build_turn_budget() is None

    def test_turn_budget_defaults_in_yaml(self, tmp_path):
        yaml_content = textwrap.dedent("""\
            agents:
              agent:
                model: fast
                max_turns: 25
                description: Test
                tools: []
                turn_budget:
                  default_turns: 12
        """)
        (tmp_path / "agents.yaml").write_text(yaml_content)
        catalog = load_agent_catalog(tmp_path / "agents.yaml")
        entry = catalog.get("agent")

        assert entry.turn_budget.default_turns == 12
        assert entry.turn_budget.reminder_at == DEFAULT_REMINDER_AT
        assert entry.turn_budget.max_extensions == DEFAULT_MAX_EXTENSIONS
        assert entry.turn_budget.extension_size == DEFAULT_EXTENSION_SIZE


# ---------------------------------------------------------------------------
# Capability YAML parsing
# ---------------------------------------------------------------------------


class _SpyCapability(Capability):
    """Custom capability used in tests for the explicit list form."""

    def __init__(self, label: str = "spy", level: int = 0) -> None:
        self.label = label
        self.level = level

    def instructions(self, ctx: RunContextWrapper[Any]) -> str | None:
        return f"spy({self.label}/{self.level})"


@pytest.fixture
def spy_capability_registered():
    """Register a spy capability under a unique name for the test, then clean up."""
    name = "_test_spy_capability"

    @register_capability(name)
    def factory(config: dict[str, Any]) -> Capability:
        return _SpyCapability(**config)

    yield name
    get_capability_registry()._factories.pop(name, None)


class TestParseCapabilities:
    def test_an_empty_null_or_missing_list_declares_none(self) -> None:
        assert _parse_capabilities("a", {"capabilities": []}) == []
        assert _parse_capabilities("a", {"capabilities": None}) == []
        assert _parse_capabilities("a", {}) == []

    def test_string_form(self) -> None:
        refs = _parse_capabilities("a", {"capabilities": ["turn_budget"]})
        assert refs == [CapabilityRef(name="turn_budget", config={})]

    def test_dict_form_with_config(self) -> None:
        refs = _parse_capabilities(
            "a",
            {"capabilities": [{"name": "turn_budget", "config": {"default_turns": 5}}]},
        )
        assert refs == [CapabilityRef(name="turn_budget", config={"default_turns": 5})]

    def test_dict_form_without_config(self) -> None:
        refs = _parse_capabilities("a", {"capabilities": [{"name": "error_recovery"}]})
        assert refs == [CapabilityRef(name="error_recovery", config={})]

    def test_dict_form_with_null_config(self) -> None:
        # YAML parses a key with no value as None — it declares an empty config.
        refs = _parse_capabilities("a", {"capabilities": [{"name": "turn_budget", "config": None}]})
        assert refs == [CapabilityRef(name="turn_budget", config={})]

    def test_an_unknown_name_is_not_checked_here(self) -> None:
        refs = _parse_capabilities("a", {"capabilities": ["does_not_exist"]})
        assert refs == [CapabilityRef(name="does_not_exist")]

    def test_a_list_that_is_not_a_list_names_the_agent_and_key(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"Agent 'a' has an invalid 'capabilities': "
            r"Input should be a valid list \(got 'turn_budget'\)",
        ) as excinfo:
            _parse_capabilities("a", {"capabilities": "turn_budget"})

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_an_entry_that_is_neither_a_name_nor_a_mapping_names_its_position(self) -> None:
        with pytest.raises(
            ValueError, match=r"Agent 'a' has an invalid 'capabilities.1': .* \(got 5\)"
        ) as excinfo:
            _parse_capabilities("a", {"capabilities": ["turn_budget", 5]})

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_mapping_without_a_name_names_its_position(self) -> None:
        with pytest.raises(
            ValueError, match=r"Agent 'a' has an invalid 'capabilities.0.name': Field required"
        ) as excinfo:
            _parse_capabilities("a", {"capabilities": [{"config": {}}]})

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_config_that_is_not_a_mapping_names_its_position(self) -> None:
        with pytest.raises(
            ValueError, match=r"Agent 'a' has an invalid 'capabilities.1.config'"
        ) as excinfo:
            _parse_capabilities(
                "a",
                {
                    "capabilities": [
                        "error_recovery",
                        {"name": "turn_budget", "config": ["not", "a", "map"]},
                    ]
                },
            )

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_name_that_is_not_a_string_names_its_position(self) -> None:
        with pytest.raises(
            ValueError, match=r"Agent 'a' has an invalid 'capabilities.0.name'"
        ) as excinfo:
            _parse_capabilities("a", {"capabilities": [{"name": 5}]})

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_misspelt_key_on_a_mapping_names_its_position(self) -> None:
        with pytest.raises(
            ValueError, match=r"Agent 'a' has an invalid 'capabilities.0.conifg'"
        ) as excinfo:
            _parse_capabilities(
                "a", {"capabilities": [{"name": "turn_budget", "conifg": {"default_turns": 5}}]}
            )

        assert isinstance(excinfo.value.__cause__, ValidationError)


class TestCheckCapabilitiesRegistered:
    def test_registered_names_pass(self) -> None:
        _check_capabilities_registered("a", [CapabilityRef(name="turn_budget")])

    def test_an_unknown_name_names_the_agent_and_capability(self) -> None:
        with pytest.raises(
            CapabilityNotFoundError,
            match=r"Agent 'a' references unknown capability 'does_not_exist'",
        ):
            _check_capabilities_registered("a", [CapabilityRef(name="does_not_exist")])


class TestDeclaredCapabilitiesAreValidatedAtLoad:
    """The list's shape is checked at load; whether each name is registered, on get()."""

    @staticmethod
    def _catalog(capabilities: Any) -> AgentCatalog:
        return AgentCatalog(
            tool_groups=None,
            raw_agents={
                "researcher": {
                    "model": "fast",
                    "description": "Reads papers",
                    "capabilities": capabilities,
                },
            },
        )

    def test_a_list_that_is_not_a_list_fails_at_load(self) -> None:
        with pytest.raises(
            ValueError, match=r"Agent 'researcher' has an invalid 'capabilities'"
        ) as excinfo:
            self._catalog("turn_budget")

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_an_entry_that_is_not_a_name_fails_at_load(self) -> None:
        with pytest.raises(
            ValueError, match=r"Agent 'researcher' has an invalid 'capabilities.0'"
        ) as excinfo:
            self._catalog([5])

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_capability_registered_after_load_resolves_on_get(self) -> None:
        name = "_test_late_capability"
        catalog = self._catalog([name])

        @register_capability(name)
        def factory(config: dict[str, Any]) -> Capability:
            return _SpyCapability(**config)

        try:
            assert catalog.get("researcher").capabilities == [CapabilityRef(name=name)]
        finally:
            get_capability_registry()._factories.pop(name, None)

    def test_a_bad_entry_in_yaml_fails_load_agent_catalog(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                agents:
                  researcher:
                    model: fast
                    description: Reads papers
                    capabilities: [5]
            """))
        with pytest.raises(ValueError, match=r"Agent 'researcher' has an invalid 'capabilities.0'"):
            load_agent_catalog(path)


class TestCatalogParsesCapabilitiesBlock:
    def test_string_form_in_yaml(self, tmp_path) -> None:
        yaml_content = textwrap.dedent("""\
            agents:
              chatbot:
                model: fast
                description: Test
                tools: []
                capabilities:
                  - turn_budget
        """)
        (tmp_path / "agents.yaml").write_text(yaml_content)
        catalog = load_agent_catalog(tmp_path / "agents.yaml")
        entry = catalog.get("chatbot")
        assert entry.capabilities == [CapabilityRef(name="turn_budget", config={})]

    def test_dict_form_in_yaml(self, tmp_path) -> None:
        yaml_content = textwrap.dedent("""\
            agents:
              chatbot:
                model: fast
                description: Test
                tools: []
                capabilities:
                  - name: turn_budget
                    config:
                      default_turns: 6
                      reminder_at: 1
        """)
        (tmp_path / "agents.yaml").write_text(yaml_content)
        catalog = load_agent_catalog(tmp_path / "agents.yaml")
        entry = catalog.get("chatbot")
        assert entry.capabilities == [
            CapabilityRef(
                name="turn_budget",
                config={"default_turns": 6, "reminder_at": 1},
            )
        ]

    def test_unknown_capability_name_raises_on_get(self, tmp_path) -> None:
        yaml_content = textwrap.dedent("""\
            agents:
              chatbot:
                model: fast
                description: Test
                tools: []
                capabilities:
                  - never_registered_capability
        """)
        (tmp_path / "agents.yaml").write_text(yaml_content)
        catalog = load_agent_catalog(tmp_path / "agents.yaml")
        with pytest.raises(CapabilityNotFoundError, match="never_registered_capability"):
            catalog.get("chatbot")

    def test_no_capabilities_block_returns_empty(self, tmp_path) -> None:
        yaml_content = textwrap.dedent("""\
            agents:
              chatbot:
                model: fast
                description: Test
                tools: []
        """)
        (tmp_path / "agents.yaml").write_text(yaml_content)
        catalog = load_agent_catalog(tmp_path / "agents.yaml")
        entry = catalog.get("chatbot")
        assert entry.capabilities == []


class TestBuildCapabilities:
    def test_no_capabilities_no_shorthand(self) -> None:
        entry = AgentYamlEntry(model="fast", description="test", error_recovery=False)
        assert entry.build_capabilities() == []

    def test_shorthand_only_turn_budget(self) -> None:
        entry = AgentYamlEntry(
            model="fast",
            description="test",
            max_turns=20,
            turn_budget=TurnBudgetConfig(default_turns=10),
            error_recovery=False,
        )
        built = entry.build_capabilities()
        assert len(built) == 1
        assert isinstance(built[0], TurnBudget)
        assert built[0].default_turns == 10
        assert built[0].absolute_max == 20

    def test_shorthand_only_error_recovery(self) -> None:
        entry = AgentYamlEntry(model="fast", description="test", error_recovery=True)
        built = entry.build_capabilities()
        assert len(built) == 1
        assert isinstance(built[0], ToolErrorRecovery)

    def test_explicit_list_only(self, spy_capability_registered) -> None:
        entry = AgentYamlEntry(
            model="fast",
            description="test",
            error_recovery=False,
            capabilities=[
                CapabilityRef(
                    name=spy_capability_registered,
                    config={"label": "x", "level": 2},
                )
            ],
        )
        built = entry.build_capabilities()
        assert len(built) == 1
        assert isinstance(built[0], _SpyCapability)
        assert built[0].label == "x"
        assert built[0].level == 2

    def test_mixing_shorthand_and_explicit_list(self, spy_capability_registered) -> None:
        entry = AgentYamlEntry(
            model="fast",
            description="test",
            max_turns=15,
            turn_budget=TurnBudgetConfig(default_turns=8),
            error_recovery=True,
            capabilities=[
                CapabilityRef(
                    name=spy_capability_registered,
                    config={"label": "extra"},
                )
            ],
        )
        built = entry.build_capabilities()
        # Order: shorthand first (turn_budget, error_recovery), then explicit list.
        assert [type(c) for c in built] == [
            TurnBudget,
            ToolErrorRecovery,
            _SpyCapability,
        ]
        assert built[2].label == "extra"

    def test_explicit_list_built_in_name(self) -> None:
        entry = AgentYamlEntry(
            model="fast",
            description="test",
            error_recovery=False,
            capabilities=[CapabilityRef(name="turn_budget", config={"default_turns": 4})],
        )
        built = entry.build_capabilities()
        assert len(built) == 1
        assert isinstance(built[0], TurnBudget)
        assert built[0].default_turns == 4


class TestCatalogIntegrationWithCapabilities:
    def test_full_yaml_with_mixed_forms(self, tmp_path, spy_capability_registered) -> None:
        yaml_content = textwrap.dedent(f"""\
            agents:
              chatbot:
                model: fast
                description: Test
                tools: []
                max_turns: 30
                turn_budget:
                  default_turns: 12
                error_recovery: true
                capabilities:
                  - name: {spy_capability_registered}
                    config:
                      label: from_yaml
                      level: 9
        """)
        (tmp_path / "agents.yaml").write_text(yaml_content)
        catalog = load_agent_catalog(tmp_path / "agents.yaml")
        entry = catalog.get("chatbot")

        built = entry.build_capabilities()
        assert [type(c) for c in built] == [
            TurnBudget,
            ToolErrorRecovery,
            _SpyCapability,
        ]
        assert built[0].default_turns == 12
        assert built[2].label == "from_yaml"
        assert built[2].level == 9


# ---------------------------------------------------------------------------
# invalid_output_recovery key
# ---------------------------------------------------------------------------


class TestInvalidOutputRecovery:
    def _catalog(self, entry: dict) -> AgentCatalog:
        return AgentCatalog(tool_groups={}, raw_agents={"extractor": entry})

    def test_defaults_to_enabled(self) -> None:
        catalog = self._catalog({"model": "fast", "description": "Extracts"})
        assert catalog.get("extractor").invalid_output_recovery is True

    def test_can_be_disabled(self) -> None:
        catalog = self._catalog(
            {"model": "fast", "description": "Extracts", "invalid_output_recovery": False}
        )
        assert catalog.get("extractor").invalid_output_recovery is False

    def test_loads_from_yaml(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                agents:
                  extractor:
                    model: fast
                    description: Extracts
                    invalid_output_recovery: false
            """))
        assert load_agent_catalog(path).get("extractor").invalid_output_recovery is False


# ---------------------------------------------------------------------------
# model_retry key
# ---------------------------------------------------------------------------


class TestModelRetry:
    def _catalog(self, entry: dict) -> AgentCatalog:
        return AgentCatalog(tool_groups={}, raw_agents={"researcher": entry})

    def test_defaults_to_off(self) -> None:
        catalog = self._catalog({"model": "fast", "description": "Reads papers"})
        assert catalog.get("researcher").model_retry is None

    def test_an_empty_mapping_opts_in_with_defaults(self) -> None:
        """``model_retry: {}`` is a declaration, not an absence."""
        catalog = self._catalog({"model": "fast", "description": "Reads papers", "model_retry": {}})
        retry = catalog.get("researcher").model_retry

        assert retry is not None
        assert retry.max_retries == DEFAULT_MAX_RETRIES
        assert retry.retry_on == list(DEFAULT_RETRY_TRIGGERS)

    def test_an_explicitly_null_key_opts_out(self) -> None:
        """A key with no value is an absence, same as omitting it."""
        catalog = self._catalog(
            {"model": "fast", "description": "Reads papers", "model_retry": None}
        )
        assert catalog.get("researcher").model_retry is None

    def test_parses_the_declared_policy(self) -> None:
        catalog = self._catalog(
            {
                "model": "fast",
                "description": "Reads papers",
                "model_retry": {"max_retries": 3, "retry_on": ["retry_after"]},
            }
        )
        retry = catalog.get("researcher").model_retry

        assert retry.max_retries == 3
        assert retry.retry_on == [RetryTrigger.RETRY_AFTER]

    def test_rejects_an_unknown_trigger_at_load_time(self) -> None:
        with pytest.raises(
            ValueError, match=r"Agent 'researcher' model_retry has an invalid 'retry_on.0'"
        ):
            self._catalog(
                {
                    "model": "fast",
                    "description": "Reads papers",
                    "model_retry": {"retry_on": ["sometimes"]},
                }
            )

    def test_loads_from_yaml(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                agents:
                  researcher:
                    model: fast
                    description: Reads papers
                    model_retry:
                      max_retries: 3
                      retry_on: [provider_suggested]
                      backoff:
                        initial_delay: 0.5
                        max_delay: 8.0
            """))
        retry = load_agent_catalog(path).get("researcher").model_retry

        assert retry.max_retries == 3
        assert retry.retry_on == [RetryTrigger.PROVIDER_SUGGESTED]
        assert retry.backoff.initial_delay == 0.5
        assert retry.backoff.max_delay == 8.0


# ---------------------------------------------------------------------------
# model_timeout key
# ---------------------------------------------------------------------------


class TestModelTimeout:
    def _catalog(self, entry: dict) -> AgentCatalog:
        return AgentCatalog(tool_groups={}, raw_agents={"researcher": entry})

    def test_defaults_to_off(self) -> None:
        catalog = self._catalog({"model": "fast", "description": "Reads papers"})
        assert catalog.get("researcher").model_timeout is None

    def test_parses_the_declared_bound(self) -> None:
        catalog = self._catalog(
            {"model": "fast", "description": "Reads papers", "model_timeout": 30}
        )
        assert catalog.get("researcher").model_timeout == 30.0

    def test_is_independent_of_model_retry(self) -> None:
        """The bound is a sibling key, so it does not buy a retry policy."""
        catalog = self._catalog(
            {"model": "fast", "description": "Reads papers", "model_timeout": 30}
        )
        entry = catalog.get("researcher")

        assert entry.model_timeout == 30.0
        assert entry.model_retry is None

    @pytest.mark.parametrize("declared", [0, -1, float("inf"), float("nan")])
    def test_rejects_an_unusable_bound(self, declared: float) -> None:
        """A bound that can never be met fails the load that declared it.

        Non-positive and infinite alike: the SDK rejects both, but only once the
        agent is built, so the constraint lives here to fail the load instead.
        """
        with pytest.raises(
            ValueError, match="Agent 'researcher' has an invalid 'model_timeout'"
        ) as excinfo:
            self._catalog(
                {"model": "fast", "description": "Reads papers", "model_timeout": declared}
            )

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_loads_from_yaml(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                agents:
                  researcher:
                    model: fast
                    description: Reads papers
                    model_timeout: 45.5
            """))
        assert load_agent_catalog(path).get("researcher").model_timeout == 45.5


# ---------------------------------------------------------------------------
# tool_output_trim key
# ---------------------------------------------------------------------------


class TestToolOutputTrim:
    def _catalog(self, entry: dict) -> AgentCatalog:
        return AgentCatalog(tool_groups={}, raw_agents={"researcher": entry})

    def test_defaults_to_off(self) -> None:
        catalog = self._catalog({"model": "fast", "description": "Reads papers"})
        assert catalog.get("researcher").tool_output_trim is None

    def test_an_empty_mapping_opts_in_with_sdk_defaults(self) -> None:
        catalog = self._catalog(
            {"model": "fast", "description": "Reads papers", "tool_output_trim": {}}
        )
        trim = catalog.get("researcher").tool_output_trim

        assert trim is not None
        assert trim.max_output_chars is None

    def test_parses_the_declared_policy(self) -> None:
        catalog = self._catalog(
            {
                "model": "fast",
                "description": "Reads papers",
                "tool_output_trim": {"max_output_chars": 4000, "trimmable_tools": ["web_search"]},
            }
        )
        trim = catalog.get("researcher").tool_output_trim

        assert trim.max_output_chars == 4000
        assert trim.trimmable_tools == ["web_search"]

    def test_rejects_an_out_of_range_policy_at_load_time(self) -> None:
        """The SDK would only raise on the first model call; the catalog raises now."""
        with pytest.raises(
            ValueError, match=r"Agent 'researcher' tool_output_trim has an invalid 'recent_turns'"
        ):
            self._catalog(
                {
                    "model": "fast",
                    "description": "Reads papers",
                    "tool_output_trim": {"recent_turns": 0},
                }
            )

    def test_loads_from_yaml(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                agents:
                  researcher:
                    model: fast
                    description: Reads papers
                    tool_output_trim:
                      recent_turns: 3
                      max_output_chars: 4000
                      preview_chars: 500
                      trimmable_tools: [web_search]
            """))
        trim = load_agent_catalog(path).get("researcher").tool_output_trim

        assert trim.recent_turns == 3
        assert trim.max_output_chars == 4000
        assert trim.preview_chars == 500
        assert trim.trimmable_tools == ["web_search"]


# ---------------------------------------------------------------------------
# Optional blocks (turn_budget, model_retry, tool_output_trim) at load
# ---------------------------------------------------------------------------

_OPTIONAL_BLOCKS = ["turn_budget", "model_retry", "tool_output_trim"]


class TestOptionalBlocksAreValidatedAtLoad:
    """A bad optional block fails the load, naming the agent, the block and the key."""

    @staticmethod
    def _catalog(block: str, value: Any) -> AgentCatalog:
        return AgentCatalog(
            tool_groups={},
            raw_agents={
                "fine": {"model": "fast", "description": "Declares nothing"},
                "researcher": {"model": "fast", "description": "Reads papers", block: value},
            },
        )

    @pytest.mark.parametrize("block", _OPTIONAL_BLOCKS)
    def test_an_unknown_key_fails_the_load(self, block: str) -> None:
        with pytest.raises(ValueError, match=rf"Agent 'researcher' {block} has an invalid 'typo'"):
            self._catalog(block, {"typo": 1})

    @pytest.mark.parametrize("block", _OPTIONAL_BLOCKS)
    def test_a_block_that_is_not_a_mapping_fails_the_load(self, block: str) -> None:
        with pytest.raises(
            ValueError, match=rf"Agent 'researcher' {block} is invalid: .*dictionary"
        ):
            self._catalog(block, ["not", "a", "mapping"])

    def test_the_failure_chains_the_validation_error(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            self._catalog("turn_budget", {"default_turns": "many"})

        assert isinstance(excinfo.value.__cause__, ValidationError)
        assert "'default_turns'" in str(excinfo.value)

    def test_a_typo_in_yaml_fails_load_agent_catalog(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                agents:
                  researcher:
                    model: fast
                    description: Reads papers
                    turn_budget:
                      default_turn: 10
            """))
        with pytest.raises(
            ValueError, match=r"Agent 'researcher' turn_budget has an invalid 'default_turn'"
        ):
            load_agent_catalog(path)


# ---------------------------------------------------------------------------
# Declared entry keys at load
# ---------------------------------------------------------------------------


class TestDeclaredEntryKeysAreValidatedAtLoad:
    """A bad scalar key on an agent entry fails the load, naming the agent and the key."""

    @staticmethod
    def _catalog_of(entry: dict[str, Any]) -> AgentCatalog:
        return AgentCatalog(
            tool_groups={},
            raw_agents={
                "fine": {"model": "fast", "description": "Declares nothing"},
                "researcher": entry,
            },
        )

    def _catalog(self, **keys: Any) -> AgentCatalog:
        return self._catalog_of({"model": "fast", "description": "Reads papers", **keys})

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("model", 5),
            ("description", ["not", "text"]),
            ("guardrails", "not_a_list"),
            ("max_turns", "many"),
            ("error_recovery", "sometimes"),
            ("invalid_output_recovery", "sometimes"),
            ("model_timeout", 0),
            ("tool_rules", ["not", "a", "mapping"]),
        ],
    )
    def test_an_invalid_value_fails_the_load(self, key: str, value: Any) -> None:
        with pytest.raises(
            ValueError, match=rf"Agent 'researcher' has an invalid '{key}'"
        ) as excinfo:
            self._catalog(**{key: value})

        assert isinstance(excinfo.value.__cause__, ValidationError)

    @pytest.mark.parametrize("key", ["model", "description"])
    def test_a_missing_required_key_fails_the_load(self, key: str) -> None:
        entry = {"model": "fast", "description": "Reads papers"}
        del entry[key]

        with pytest.raises(
            ValueError, match=rf"Agent 'researcher' has an invalid '{key}': Field required"
        ):
            self._catalog_of(entry)

    def test_the_declared_values_reach_the_resolved_entry(self) -> None:
        entry = self._catalog(
            guardrails=["no_pii"],
            max_turns=7,
            error_recovery=False,
            invalid_output_recovery=False,
            model_timeout=12,
            tool_rules={"discover": {"after": ["think"]}},
        ).get("researcher")

        assert entry.model == "fast"
        assert entry.description == "Reads papers"
        assert entry.guardrails == ["no_pii"]
        assert entry.max_turns == 7
        assert entry.error_recovery is False
        assert entry.invalid_output_recovery is False
        assert entry.model_timeout == 12.0
        assert entry.tool_rules == {"discover": {"after": ["think"]}}

    def test_undeclared_keys_take_their_defaults(self) -> None:
        entry = self._catalog().get("researcher")

        assert entry.guardrails == []
        assert entry.max_turns is None
        assert entry.error_recovery is True
        assert entry.invalid_output_recovery is True
        assert entry.model_timeout is None
        assert entry.tool_rules == {}

    def test_a_bad_value_in_yaml_fails_load_agent_catalog(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                agents:
                  researcher:
                    model: fast
                    description: Reads papers
                    max_turns: many
            """))
        with pytest.raises(ValueError, match=r"Agent 'researcher' has an invalid 'max_turns'"):
            load_agent_catalog(path)


class TestAgentEntryKeysAndConditionAreValidatedAtLoad:
    """A key the catalog does not read, or a ``when`` that is not a dot path, fails the load."""

    @staticmethod
    def _catalog(**keys: Any) -> AgentCatalog:
        return AgentCatalog(
            tool_groups={},
            raw_agents={
                "fine": {"model": "fast", "description": "Declares nothing"},
                "researcher": {"model": "fast", "description": "Reads papers", **keys},
            },
        )

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("capabilites", ["turn_budget"]),
            ("hosted_tool", ["code_interpreter"]),
            ("whn", "web.enabled"),
        ],
    )
    def test_an_unknown_key_fails_the_load(self, key: str, value: Any) -> None:
        with pytest.raises(
            ValueError,
            match=rf"Agent 'researcher' has an invalid '{key}': Extra inputs are not permitted",
        ) as excinfo:
            self._catalog(**{key: value})

        assert isinstance(excinfo.value.__cause__, ValidationError)

    @pytest.mark.parametrize("value", [5, ["web.enabled"], {"path": "web.enabled"}])
    def test_a_when_that_is_not_a_string_fails_the_load(self, value: Any) -> None:
        with pytest.raises(
            ValueError,
            match=r"Agent 'researcher' has an invalid 'when': Input should be a valid string",
        ) as excinfo:
            self._catalog(when=value)

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_every_key_the_catalog_reads_loads(self) -> None:
        catalog = self._catalog(
            guardrails=[],
            max_turns=5,
            error_recovery=True,
            invalid_output_recovery=True,
            model_timeout=10,
            tool_rules={},
            effort="low",
            verbosity="low",
            reasoning_summary="auto",
            tools=["think"],
            knowledge=["global"],
            capabilities=[],
            hosted_tools=[],
            turn_budget={},
            model_retry={},
            tool_output_trim={},
            when="web.enabled",
        )

        assert catalog.is_enabled("researcher", config=_make_config(**{"web.enabled": True}))

    def test_a_null_when_declares_no_condition(self) -> None:
        assert self._catalog(when=None).is_enabled("researcher") is True

    def test_an_unknown_key_in_yaml_fails_load_agent_catalog(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                agents:
                  researcher:
                    model: fast
                    description: Reads papers
                    capabilites: [turn_budget]
            """))
        with pytest.raises(ValueError, match=r"Agent 'researcher' has an invalid 'capabilites'"):
            load_agent_catalog(path)


class TestDeclaredToolsAreValidatedAtLoad:
    """An agent's tools list is validated when the catalog loads, naming the agent and entry."""

    @staticmethod
    def _catalog(tools: Any) -> AgentCatalog:
        return AgentCatalog(
            tool_groups={"nav": ["discover", "search"]},
            raw_agents={
                "researcher": {"model": "fast", "description": "Reads papers", "tools": tools},
            },
        )

    @pytest.mark.parametrize(
        ("tools", "message"),
        [
            ("search", r"has an invalid 'tools': Input should be a valid list \(got 'search'\)"),
            (["discover", 5], r"has an invalid 'tools.1': .* \(got 5\)"),
            (
                [{"group": "nav", "when": "flag"}],
                r"has an invalid 'tools.0': .*'when' applies to a 'tool' entry, not to a 'group'",
            ),
            (
                [{"tool": "web_search", "whn": "flag"}],
                r"has an invalid 'tools.0.whn': Extra inputs are not permitted \(got 'flag'\)",
            ),
            (
                [{"group": ["nav"]}],
                r"has an invalid 'tools.0.group': Input should be a valid string \(got \['nav'\]\)",
            ),
            (
                [{"tool": "web_search", "when": 5}],
                r"has an invalid 'tools.0.when': Input should be a valid string \(got 5\)",
            ),
            (
                [{"tool": 42, "when": "enabled"}],
                r"has an invalid 'tools.0.tool': Input should be a valid string \(got 42\)",
            ),
            ([{}], r"has an invalid 'tools.0': .*either a 'tool' or a 'group'"),
            (
                [{"tool": "web_search", "group": "nav"}],
                r"has an invalid 'tools.0': .*either a 'tool' or a 'group'",
            ),
        ],
    )
    def test_a_malformed_tools_list_fails_the_load(self, tools: Any, message: str) -> None:
        with pytest.raises(ValueError, match=rf"Agent 'researcher' {message}") as excinfo:
            self._catalog(tools)

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_null_tools_list_declares_no_tool(self) -> None:
        assert self._catalog(None).get("researcher").tools == []

    def test_a_conditional_tool_with_a_null_when_is_always_included(self) -> None:
        catalog = self._catalog([{"tool": "web_search", "when": None}])

        assert catalog.get("researcher").tools == ["web_search"]

    def test_every_entry_shape_resolves_on_get(self) -> None:
        catalog = self._catalog(
            ["think", {"group": "nav"}, {"tool": "web_search", "when": "web.enabled"}]
        )

        entry = catalog.get("researcher", config=_make_config(**{"web.enabled": True}))

        assert entry.tools == ["think", "discover", "search", "web_search"]

    def test_a_malformed_tools_list_in_yaml_fails_load_agent_catalog(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                agents:
                  researcher:
                    model: fast
                    description: Reads papers
                    tools: search
            """))

        with pytest.raises(ValueError, match=r"Agent 'researcher' has an invalid 'tools'"):
            load_agent_catalog(path)


class TestResolvedOptionalBlocksAreOwned:
    """The blocks are validated once, at load, yet every entry owns its copy."""

    @staticmethod
    def _catalog() -> AgentCatalog:
        return AgentCatalog(
            tool_groups={},
            raw_agents={
                "researcher": {
                    "model": "fast",
                    "description": "Reads papers",
                    "turn_budget": {"default_turns": 10},
                    "model_retry": {"retry_on": ["retry_after"]},
                    "tool_output_trim": {"trimmable_tools": ["web_search"]},
                }
            },
        )

    def test_an_edit_to_a_resolved_turn_budget_is_not_visible(self) -> None:
        catalog = self._catalog()

        catalog.get("researcher").turn_budget.default_turns = 99

        assert catalog.get("researcher").turn_budget.default_turns == 10

    def test_an_edit_inside_a_resolved_model_retry_is_not_visible(self) -> None:
        catalog = self._catalog()

        catalog.get("researcher").model_retry.retry_on.append(RetryTrigger.PROVIDER_SUGGESTED)

        assert catalog.get("researcher").model_retry.retry_on == [RetryTrigger.RETRY_AFTER]

    def test_an_edit_inside_a_resolved_tool_output_trim_is_not_visible(self) -> None:
        catalog = self._catalog()

        catalog.get("researcher").tool_output_trim.trimmable_tools.append("late")

        assert catalog.get("researcher").tool_output_trim.trimmable_tools == ["web_search"]


# ---------------------------------------------------------------------------
# effort / verbosity / reasoning_summary keys and the defaults: block
# ---------------------------------------------------------------------------


class TestDeclaredModelSettings:
    ENTRY = {"model": "fast", "description": "Extracts entities"}

    def _catalog(self, entry: dict, defaults: Any = None) -> AgentCatalog:
        return AgentCatalog(
            tool_groups={}, raw_agents={"extractor": entry}, model_defaults=defaults
        )

    def test_nothing_declared_leaves_every_key_unset(self) -> None:
        entry = self._catalog(dict(self.ENTRY)).get("extractor")

        assert (entry.effort, entry.verbosity, entry.reasoning_summary) == (None, None, None)

    def test_parses_the_agents_own_keys(self) -> None:
        entry = self._catalog(
            {**self.ENTRY, "effort": "medium", "verbosity": "low", "reasoning_summary": "auto"}
        ).get("extractor")

        assert (entry.effort, entry.verbosity, entry.reasoning_summary) == (
            "medium",
            "low",
            "auto",
        )

    def test_an_agent_declaring_nothing_inherits_the_defaults(self) -> None:
        entry = self._catalog(
            dict(self.ENTRY),
            defaults={"effort": "low", "verbosity": "low", "reasoning_summary": "auto"},
        ).get("extractor")

        assert (entry.effort, entry.verbosity, entry.reasoning_summary) == ("low", "low", "auto")

    def test_the_agents_own_key_wins_over_the_default(self) -> None:
        entry = self._catalog(
            {**self.ENTRY, "effort": "medium"},
            defaults={"effort": "low", "verbosity": "low"},
        ).get("extractor")

        assert entry.effort == "medium"
        assert entry.verbosity == "low"

    def test_a_null_key_falls_back_to_the_default(self) -> None:
        entry = self._catalog({**self.ENTRY, "effort": None}, defaults={"effort": "low"}).get(
            "extractor"
        )

        assert entry.effort == "low"

    @pytest.mark.parametrize(
        ("key", "value"),
        [("effort", "hihg"), ("verbosity", "chatty"), ("reasoning_summary", "always")],
    )
    def test_an_invalid_value_fails_the_load_naming_agent_and_key(
        self, key: str, value: str
    ) -> None:
        with pytest.raises(ValueError, match=rf"Agent 'extractor'.*'{key}'.*{value!r}"):
            self._catalog({**self.ENTRY, key: value})

    def test_an_invalid_default_fails_the_load_naming_the_block(self) -> None:
        with pytest.raises(ValueError, match=r"'defaults' block.*'effort'"):
            self._catalog(dict(self.ENTRY), defaults={"effort": "hihg"})

    def test_an_unknown_key_in_the_defaults_block_fails_the_load(self) -> None:
        with pytest.raises(ValueError, match=r"'defaults' block.*'effrot'"):
            self._catalog(dict(self.ENTRY), defaults={"effrot": "low"})

    @pytest.mark.parametrize("defaults", [False, 0, "", ["effort"]])
    def test_a_defaults_block_that_is_not_a_mapping_fails(self, defaults: Any) -> None:
        """A falsy scalar fails as a list does, rather than reading as no defaults."""
        with pytest.raises(
            ValueError,
            match=r"The 'defaults' block is invalid: Input should be a valid dictionary",
        ) as excinfo:
            self._catalog(dict(self.ENTRY), defaults=defaults)

        assert isinstance(excinfo.value.__cause__, ValidationError)

    @pytest.mark.parametrize("defaults", ["false", "0", '""'])
    def test_a_falsy_defaults_block_in_yaml_fails_load_agent_catalog(
        self, tmp_path, defaults: str
    ) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(f"defaults: {defaults}\nagents: {{}}\n")

        with pytest.raises(
            ValueError,
            match=r"The 'defaults' block is invalid: Input should be a valid dictionary",
        ) as excinfo:
            load_agent_catalog(path)

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_a_null_defaults_block_declares_no_default(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                defaults:
                agents:
                  extractor:
                    model: fast
                    description: Extracts
            """))
        entry = load_agent_catalog(path).get("extractor")

        assert (entry.effort, entry.verbosity, entry.reasoning_summary) == (None, None, None)

    def test_loads_the_defaults_block_from_yaml(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                defaults:
                  effort: low
                  verbosity: low
                  reasoning_summary: auto

                agents:
                  extraction_agent_deep:
                    model: fast
                    description: Extracts thoroughly
                    effort: medium
                  extraction_agent_quick:
                    model: fast
                    description: Extracts quickly
            """))
        catalog = load_agent_catalog(path)

        deep = catalog.get("extraction_agent_deep")
        quick = catalog.get("extraction_agent_quick")
        assert (deep.effort, deep.verbosity, deep.reasoning_summary) == ("medium", "low", "auto")
        assert (quick.effort, quick.verbosity, quick.reasoning_summary) == ("low", "low", "auto")

    def test_an_invalid_value_in_yaml_fails_load_agent_catalog(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                agents:
                  extractor:
                    model: fast
                    description: Extracts
                    effort: hihg
            """))
        with pytest.raises(ValueError, match=r"Agent 'extractor'.*'effort'"):
            load_agent_catalog(path)


# ---------------------------------------------------------------------------
# hosted_tools: key
# ---------------------------------------------------------------------------


class TestHostedTools:
    ENTRY = {"model": "gpt-4o", "description": "Analyses data"}

    def _catalog(self, hosted_tools: Any) -> AgentCatalog:
        return AgentCatalog(
            tool_groups={}, raw_agents={"analyst": {**self.ENTRY, "hosted_tools": hosted_tools}}
        )

    def test_nothing_declared_builds_no_hosted_tools(self) -> None:
        entry = AgentCatalog(tool_groups={}, raw_agents={"analyst": dict(self.ENTRY)}).get(
            "analyst"
        )

        assert entry.hosted_tools == []
        assert entry.build_hosted_tools() == []

    def test_a_null_list_declares_none(self) -> None:
        assert self._catalog(None).get("analyst").hosted_tools == []

    def test_the_name_alone_declares_code_interpreter_with_defaults(self) -> None:
        entry = self._catalog(["code_interpreter"]).get("analyst")

        assert entry.hosted_tools == [CodeInterpreterSettings()]

    def test_a_mapping_carries_typed_settings(self) -> None:
        entry = self._catalog(
            [
                {
                    "name": "code_interpreter",
                    "config": {
                        "memory_limit": "4g",
                        "file_ids": ["file-a"],
                        "network_policy": {"type": "allowlist", "allowed_domains": ["pypi.org"]},
                    },
                }
            ]
        ).get("analyst")

        (settings,) = entry.hosted_tools
        assert isinstance(settings, CodeInterpreterSettings)
        assert settings.memory_limit == "4g"
        assert settings.file_ids == ("file-a",)
        assert settings.network_policy == CodeInterpreterNetworkPolicy(
            type="allowlist", allowed_domains=("pypi.org",)
        )

    def test_a_mapping_with_a_null_config_uses_defaults(self) -> None:
        entry = self._catalog([{"name": "code_interpreter", "config": None}]).get("analyst")

        assert entry.hosted_tools == [CodeInterpreterSettings()]

    def test_build_hosted_tools_returns_the_configured_sdk_tool(self) -> None:
        entry = self._catalog(
            [{"name": "code_interpreter", "config": {"container_id": "cntr_123"}}]
        ).get("analyst")

        (tool,) = entry.build_hosted_tools()
        assert isinstance(tool, CodeInterpreterTool)
        assert tool.tool_config == {"type": "code_interpreter", "container": "cntr_123"}

    def test_two_resolved_entries_do_not_share_a_list(self) -> None:
        catalog = self._catalog(["code_interpreter"])

        first = catalog.get("analyst")
        first.hosted_tools.clear()

        assert catalog.get("analyst").hosted_tools == [CodeInterpreterSettings()]

    def test_an_unknown_hosted_tool_fails_the_load_naming_agent_and_position(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"Agent 'analyst' has an invalid 'hosted_tools.1.name': "
            r".*unknown hosted tool; available: code_interpreter \(got 'code_interpeter'\)",
        ) as excinfo:
            self._catalog(["code_interpreter", "code_interpeter"])

        assert isinstance(excinfo.value.__cause__, ValidationError)

    @pytest.mark.parametrize(
        ("config", "message"),
        [
            ({"memory_limit": "2g"}, r"has an invalid 'memory_limit'.*'2g'"),
            ({"memroy_limit": "4g"}, r"has an invalid 'memroy_limit'"),
            (
                {"network_policy": {"type": "allowlist"}},
                r"has an invalid 'network_policy'.*allowed_domains",
            ),
            (
                {"container_id": "cntr_123", "memory_limit": "4g"},
                r"is invalid: .*cannot be combined with container_id",
            ),
        ],
    )
    def test_invalid_settings_fail_the_load_naming_agent_and_entry(
        self, config: Any, message: str
    ) -> None:
        with pytest.raises(
            ValueError, match=rf"Agent 'analyst' hosted_tools.0 \(code_interpreter\) {message}"
        ) as excinfo:
            self._catalog([{"name": "code_interpreter", "config": config}])

        assert isinstance(excinfo.value.__cause__, ValidationError)

    @pytest.mark.parametrize(
        ("hosted_tools", "message"),
        [
            (
                "code_interpreter",
                r"Agent 'analyst' has an invalid 'hosted_tools': "
                r"Input should be a valid list \(got 'code_interpreter'\)",
            ),
            ([5], r"Agent 'analyst' has an invalid 'hosted_tools.0': .* \(got 5\)"),
            (
                ["code_interpreter", {"config": {}}],
                r"Agent 'analyst' has an invalid 'hosted_tools.1.name': Field required",
            ),
            (
                [{"name": "code_interpreter", "settings": {}}],
                r"Agent 'analyst' has an invalid 'hosted_tools.0.settings': "
                r"Extra inputs are not permitted",
            ),
            (
                [{"name": ["code_interpreter"]}],
                r"Agent 'analyst' has an invalid 'hosted_tools.0.name': "
                r"Input should be a valid string",
            ),
            (
                [{"name": "code_interpreter", "config": "4g"}],
                r"Agent 'analyst' has an invalid 'hosted_tools.0.config': "
                r"Input should be a valid dictionary",
            ),
        ],
    )
    def test_a_malformed_list_fails_the_load_naming_agent_and_position(
        self, hosted_tools: Any, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message) as excinfo:
            self._catalog(hosted_tools)

        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_loads_from_yaml(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                agents:
                  analyst:
                    model: gpt-4o
                    description: Analyses data
                    hosted_tools:
                      - name: code_interpreter
                        config:
                          memory_limit: 16g
                  quick_calc:
                    model: gpt-4o-mini
                    description: Does arithmetic
                    hosted_tools:
                      - code_interpreter
            """))
        catalog = load_agent_catalog(path)

        (analyst_tool,) = catalog.get("analyst").build_hosted_tools()
        (quick_tool,) = catalog.get("quick_calc").build_hosted_tools()
        assert isinstance(analyst_tool, CodeInterpreterTool)
        assert analyst_tool.tool_config["container"] == {"type": "auto", "memory_limit": "16g"}
        assert isinstance(quick_tool, CodeInterpreterTool)
        assert quick_tool.tool_config["container"] == {"type": "auto"}

    def test_an_invalid_entry_in_yaml_fails_load_agent_catalog(self, tmp_path) -> None:
        path = tmp_path / "agents.yaml"
        path.write_text(textwrap.dedent("""\
                agents:
                  analyst:
                    model: gpt-4o
                    description: Analyses data
                    hosted_tools:
                      - web_crawler
            """))
        with pytest.raises(
            ValueError, match=r"Agent 'analyst' has an invalid 'hosted_tools.0.name'.*'web_crawler'"
        ):
            load_agent_catalog(path)
