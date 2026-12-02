"""Tests for MCP extensions to ToolCatalog and AgentCatalog."""

from typing import Any

import pytest
from pydantic import ValidationError

from sinan_agentic_core.registry.agent_catalog import AgentCatalog, load_agent_catalog
from sinan_agentic_core.registry.tool_catalog import ToolCatalog

# ---------------------------------------------------------------------------
# ToolCatalog MCP tests
# ---------------------------------------------------------------------------


def test_tool_catalog_get_mcp_tools():
    """get_mcp_tools() returns only tools with mcp.expose: true."""
    catalog = ToolCatalog(
        raw_tools={
            "discover": {
                "description": "Discover",
                "mcp": {"expose": True},
            },
            "search": {
                "description": "Search",
                "mcp": {"expose": True},
            },
            "think": {
                "description": "Think",
                # No mcp section → not exposed
            },
            "ask_user": {
                "description": "Ask user",
                "mcp": {"expose": False},
            },
        }
    )

    mcp_tools = catalog.get_mcp_tools()
    assert sorted(mcp_tools) == ["discover", "search"]


def test_tool_catalog_get_mcp_tools_empty():
    """get_mcp_tools() returns empty list when no tools have mcp section."""
    catalog = ToolCatalog(
        raw_tools={
            "think": {"description": "Think"},
        }
    )
    assert catalog.get_mcp_tools() == []


def test_tool_catalog_mcp_empty_block_is_a_declaration():
    """``mcp: {}`` resolves to ToolMCPConfig defaults, not to an absent block."""
    catalog = ToolCatalog(
        raw_tools={
            "think": {"description": "Think", "mcp": {}},
        }
    )

    entry = catalog.get("think")
    assert entry.mcp is not None
    assert entry.mcp.expose is False
    assert entry.mcp.annotations == {}
    # The block declares MCP config with defaults, and the default is not exposed.
    assert catalog.get_mcp_tools() == []


def test_tool_catalog_mcp_null_block_opts_out():
    """An explicitly null ``mcp`` key means the tool declares no MCP config."""
    catalog = ToolCatalog(
        raw_tools={
            "think": {"description": "Think", "mcp": None},
        }
    )

    assert catalog.get("think").mcp is None
    assert catalog.get_mcp_tools() == []


def test_tool_catalog_get_mcp_tools_validates_expose():
    """``expose`` is validated as a bool, not read for truthiness."""
    catalog = ToolCatalog(
        raw_tools={
            "think": {"description": "Think", "mcp": {"expose": "no"}},
        }
    )

    assert catalog.get_mcp_tools() == []


def test_tool_catalog_rejects_malformed_expose_at_load():
    """A non-boolean ``expose`` fails the load, naming the tool, not read as exposure."""
    with pytest.raises(ValueError, match=r"Tool 'think' has an invalid 'mcp\.expose'"):
        ToolCatalog(
            raw_tools={
                "think": {"description": "Think", "mcp": {"expose": "maybe"}},
            }
        )


def test_tool_yaml_entry_mcp_field():
    """ToolYamlEntry should include mcp config when present."""
    catalog = ToolCatalog(
        raw_tools={
            "discover": {
                "description": "Discover",
                "mcp": {
                    "expose": True,
                    "annotations": {"readOnlyHint": True},
                },
            },
        }
    )

    entry = catalog.get("discover")
    assert entry.mcp is not None
    assert entry.mcp.expose is True
    assert entry.mcp.annotations == {"readOnlyHint": True}


def test_tool_yaml_entry_no_mcp():
    """ToolYamlEntry.mcp should be None when not present in YAML."""
    catalog = ToolCatalog(
        raw_tools={
            "think": {"description": "Think"},
        }
    )

    entry = catalog.get("think")
    assert entry.mcp is None


# ---------------------------------------------------------------------------
# AgentCatalog MCP server tests
# ---------------------------------------------------------------------------


def test_agent_catalog_get_mcp_server():
    """get_mcp_server() resolves tool groups and returns MCPServerConfig."""
    catalog = AgentCatalog(
        tool_groups={
            "graph_read": ["discover", "search", "read"],
        },
        raw_agents={},
        raw_mcp_servers={
            "knowledge_graph": {
                "description": "My knowledge graph",
                "tools": [
                    {"group": "graph_read"},
                    "get_tags",
                ],
                "write_tools": [
                    "create_page",
                ],
                "resources": [
                    {"uri": "test://project", "description": "Project"},
                ],
                "prompts": [
                    {"name": "research", "description": "Research", "arguments": ["topic"]},
                ],
            },
        },
    )

    config = catalog.get_mcp_server("knowledge_graph")
    assert config.name == "knowledge_graph"
    assert config.description == "My knowledge graph"
    assert config.tools == ["discover", "search", "read", "get_tags"]
    assert config.write_tools == ["create_page"]
    assert len(config.resources) == 1
    assert config.resources[0].uri == "test://project"
    assert len(config.prompts) == 1
    assert config.prompts[0].name == "research"


def test_agent_catalog_rejects_an_unrecognized_mcp_server_key_at_load():
    """The whole raw block reaches the model at load, so a typo fails instead of exposing nothing."""
    with pytest.raises(
        ValueError, match="MCP server 'knowledge_graph' has an invalid 'write-tools'"
    ) as excinfo:
        AgentCatalog(
            tool_groups={},
            raw_agents={},
            raw_mcp_servers={
                "knowledge_graph": {
                    "description": "My knowledge graph",
                    "write-tools": ["create_page"],
                },
            },
        )

    assert isinstance(excinfo.value.__cause__, ValidationError)


def test_agent_catalog_rejects_an_unrecognized_mcp_resource_key_at_load():
    """Nested entries are validated by the model's own fields, on the same terms."""
    with pytest.raises(
        ValueError, match="MCP server 'knowledge_graph' has an invalid 'resources.0.descriptions'"
    ):
        AgentCatalog(
            tool_groups={},
            raw_agents={},
            raw_mcp_servers={
                "knowledge_graph": {
                    "resources": [{"uri": "test://project", "descriptions": "Project"}],
                },
            },
        )


def test_agent_catalog_rejects_a_wrong_shaped_mcp_server_value_at_load():
    """A value of the wrong shape names the server and the key."""
    with pytest.raises(
        ValueError, match="MCP server 'knowledge_graph' has an invalid 'description'"
    ):
        AgentCatalog(
            tool_groups={},
            raw_agents={},
            raw_mcp_servers={"knowledge_graph": {"description": ["not", "a", "string"]}},
        )


def test_agent_catalog_rejects_an_mcp_server_block_that_is_not_a_mapping():
    """A block that is not a mapping fails the load naming the server."""
    with pytest.raises(ValueError, match="MCP server 'knowledge_graph' is invalid"):
        AgentCatalog(
            tool_groups={},
            raw_agents={},
            raw_mcp_servers={"knowledge_graph": ["discover"]},  # type: ignore[dict-item]
        )


def test_agent_catalog_rejects_an_mcp_servers_block_that_is_not_a_mapping():
    """The top-level block itself fails the load naming the block, not an AttributeError."""
    with pytest.raises(
        ValueError,
        match=r"The 'mcp_servers' block is invalid: Input should be a valid dictionary",
    ) as excinfo:
        AgentCatalog(
            tool_groups={},
            raw_agents={},
            raw_mcp_servers=["knowledge_graph"],  # type: ignore[arg-type]
        )

    assert isinstance(excinfo.value.__cause__, ValidationError)


def test_load_agent_catalog_rejects_a_list_mcp_servers_block(tmp_path):
    """`mcp_servers: [x]` fails load_agent_catalog() naming the block."""
    path = tmp_path / "agents.yaml"
    path.write_text("agents: {}\nmcp_servers: [knowledge_graph]\n")

    with pytest.raises(
        ValueError,
        match=r"The 'mcp_servers' block is invalid: Input should be a valid dictionary",
    ) as excinfo:
        load_agent_catalog(path)

    assert isinstance(excinfo.value.__cause__, ValidationError)


def test_load_agent_catalog_null_mcp_servers_block_declares_no_server(tmp_path):
    """`mcp_servers:` left empty declares no server."""
    path = tmp_path / "agents.yaml"
    path.write_text("agents: {}\nmcp_servers:\n")

    assert load_agent_catalog(path).list_mcp_servers() == []


@pytest.mark.parametrize("key", ["tools", "write_tools"])
@pytest.mark.parametrize(
    ("declared", "message"),
    [
        ("search", r"has an invalid '{key}': Input should be a valid list \(got 'search'\)"),
        (["save", 5], r"has an invalid '{key}.1': .* \(got 5\)"),
        (
            [{"group": "nav", "when": "flag"}],
            r"has an invalid '{key}.0': .*'when' applies to a 'tool' entry, not to a 'group'",
        ),
        (
            [{"tool": "save", "whn": "flag"}],
            r"has an invalid '{key}.0.whn': Extra inputs are not permitted \(got 'flag'\)",
        ),
        (
            [{"group": ["nav"]}],
            r"has an invalid '{key}.0.group': Input should be a valid string \(got \['nav'\]\)",
        ),
        (
            [{"tool": 42, "when": "enabled"}],
            r"has an invalid '{key}.0.tool': Input should be a valid string \(got 42\)",
        ),
        ([{}], r"has an invalid '{key}.0': .*either a 'tool' or a 'group'"),
    ],
)
def test_agent_catalog_rejects_a_malformed_mcp_server_tool_list_at_load(
    key: str, declared: Any, message: str
) -> None:
    """Both tool lists are validated as declared when the catalog loads, before any config."""
    with pytest.raises(
        ValueError, match=rf"MCP server 'knowledge_graph' {message.format(key=key)}"
    ) as excinfo:
        AgentCatalog(
            tool_groups={"nav": ["discover", "search"]},
            raw_agents={},
            raw_mcp_servers={"knowledge_graph": {key: declared}},
        )

    assert isinstance(excinfo.value.__cause__, ValidationError)


def test_agent_catalog_get_mcp_server_null_tool_lists_declare_no_tool():
    """A tool list set to null declares no tool, as one left out does."""
    catalog = AgentCatalog(
        tool_groups={},
        raw_agents={},
        raw_mcp_servers={"knowledge_graph": {"tools": None, "write_tools": None}},
    )

    config = catalog.get_mcp_server("knowledge_graph")

    assert config.tools == []
    assert config.write_tools == []


def test_agent_catalog_get_mcp_server_evaluates_conditional_tools_against_the_config():
    """The entries validated at load still resolve against the config get_mcp_server() is given."""

    class Config:
        writes_enabled = True

    catalog = AgentCatalog(
        tool_groups={},
        raw_agents={},
        raw_mcp_servers={
            "knowledge_graph": {
                "tools": ["discover"],
                "write_tools": [{"tool": "create_page", "when": "writes_enabled"}],
            },
        },
    )

    assert catalog.get_mcp_server("knowledge_graph").write_tools == []
    assert catalog.get_mcp_server("knowledge_graph", config=Config()).write_tools == ["create_page"]


def test_load_agent_catalog_rejects_a_string_mcp_server_tool_list(tmp_path):
    """`tools: search` fails load_agent_catalog() instead of exposing one tool per letter."""
    path = tmp_path / "agents.yaml"
    path.write_text("agents: {}\nmcp_servers:\n  knowledge_graph:\n    tools: search\n")

    with pytest.raises(ValueError, match=r"MCP server 'knowledge_graph' has an invalid 'tools'"):
        load_agent_catalog(path)


def test_agent_catalog_get_mcp_server_ignores_a_late_edit_to_the_callers_block():
    """The catalog copies the server blocks, so a caller's later edit does not reach them."""
    raw_mcp_servers = {
        "knowledge_graph": {
            "description": "My knowledge graph",
            "tools": ["discover"],
        },
    }
    catalog = AgentCatalog(
        tool_groups={},
        raw_agents={},
        raw_mcp_servers=raw_mcp_servers,
    )

    raw_mcp_servers["knowledge_graph"]["tools"].append("search")
    raw_mcp_servers["knowledge_graph"]["description"] = "Edited late"

    config = catalog.get_mcp_server("knowledge_graph")
    assert config.tools == ["discover"]
    assert config.description == "My knowledge graph"


def _catalog_with_nested_server_block() -> AgentCatalog:
    """A catalog whose one server block nests a mutable value under every model field."""
    return AgentCatalog(
        tool_groups={},
        raw_agents={},
        raw_mcp_servers={
            "knowledge_graph": {
                "description": "My knowledge graph",
                "tools": ["discover"],
                "resources": [{"uri": "test://project", "description": "Project"}],
                "prompts": [{"name": "research", "arguments": ["topic"]}],
            },
        },
    )


def test_agent_catalog_get_mcp_server_ignores_an_edit_inside_a_resolved_config():
    """The block is copied on the way out, so editing a resolved config cannot reach the catalog."""
    catalog = _catalog_with_nested_server_block()

    catalog.get_mcp_server("knowledge_graph").prompts[0].arguments.append("late")

    assert catalog.get_mcp_server("knowledge_graph").prompts[0].arguments == ["topic"]


def test_agent_catalog_get_mcp_server_two_configs_do_not_share_a_nested_value():
    """Each call resolves off its own copy, so one config's edit is invisible to the other."""
    catalog = _catalog_with_nested_server_block()
    first = catalog.get_mcp_server("knowledge_graph")
    second = catalog.get_mcp_server("knowledge_graph")

    first.prompts[0].arguments.append("late")

    assert second.prompts[0].arguments == ["topic"]


def test_agent_catalog_get_mcp_server_declared_values_survive_the_copy():
    """The copy detaches the block without dropping anything declared in it."""
    config = _catalog_with_nested_server_block().get_mcp_server("knowledge_graph")

    assert config.description == "My knowledge graph"
    assert config.tools == ["discover"]
    assert config.resources[0].uri == "test://project"
    assert config.prompts[0].arguments == ["topic"]


def test_agent_catalog_get_mcp_server_not_found():
    """get_mcp_server() raises KeyError for unknown server."""
    catalog = AgentCatalog(
        tool_groups={},
        raw_agents={},
        raw_mcp_servers={},
    )

    with pytest.raises(KeyError, match="not found"):
        catalog.get_mcp_server("nonexistent")


def test_agent_catalog_list_mcp_servers():
    """list_mcp_servers() returns all server names."""
    catalog = AgentCatalog(
        tool_groups={},
        raw_agents={},
        raw_mcp_servers={
            "server_a": {"description": "A"},
            "server_b": {"description": "B"},
        },
    )

    assert sorted(catalog.list_mcp_servers()) == ["server_a", "server_b"]


def test_agent_catalog_mcp_server_backward_compat():
    """AgentCatalog works fine without mcp_servers (backward compat)."""
    catalog = AgentCatalog(
        tool_groups={"test": ["a", "b"]},
        raw_agents={"my_agent": {"model": "fast", "description": "Test"}},
    )

    assert catalog.list_mcp_servers() == []
    assert catalog.list_agents() == ["my_agent"]
