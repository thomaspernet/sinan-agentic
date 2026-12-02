"""Agent YAML catalog — load agent definitions from a YAML file.

Static agent config (model, description, tools, hosted tools) lives in YAML.
Dynamic parts (instructions, output_dataclass) stay in Python.

Features:
  - tool_groups: reusable named tool sets, referenced via ``group: name``.
    Validated when the catalog loads: each group is a list of tool names.
  - Conditional tools: ``tool: name`` + ``when: dot.path`` (resolved against config)
  - Tools list: an agent's ``tools:`` holds tool names, ``{group: name}`` and
    ``{tool: name, when: dot.path}`` entries. Validated when the catalog loads;
    ``get()`` expands the groups and evaluates the conditions.
  - Agent-level conditions: ``when: dot.path`` on the agent entry. Validated
    when the catalog loads; ``is_enabled()`` evaluates it.
  - Unknown keys: a key on an agent entry the catalog does not read fails the
    load, naming the agent and the key, instead of being dropped. So does a
    top-level key other than ``tool_groups``, ``agents``, ``mcp_servers`` and
    ``defaults``, naming the file and the key.
  - Knowledge files: optional ``knowledge/`` directory with per-scope YAML files.
    Agents reference scopes via ``knowledge: [global, chatbot]`` in their entry.
    The list is validated and its content resolved once, when the catalog loads,
    and handed out as ``AgentYamlEntry.knowledge_text``.
  - Model settings: ``effort``, ``verbosity`` and ``reasoning_summary`` on an
    agent, with a top-level ``defaults:`` block covering every agent that
    declares none. Validated when the catalog loads; ``get()`` returns the
    effective values.
  - Hosted tools: ``hosted_tools:`` lists OpenAI hosted tools (code
    interpreter) by name with typed settings. Validated when the catalog loads;
    ``AgentYamlEntry.build_hosted_tools()`` builds the SDK tool objects.
  - Optional blocks: ``turn_budget:``, ``model_retry:`` and
    ``tool_output_trim:`` on an agent. Validated when the catalog loads; an
    empty mapping opts in with defaults.
  - Entry keys: ``model``, ``description``, ``guardrails``, ``max_turns``,
    ``error_recovery``, ``invalid_output_recovery``, ``model_timeout`` and
    ``tool_rules`` on an agent. Validated when the catalog loads.
  - MCP servers: ``mcp_servers:`` blocks. Validated when the catalog loads,
    their ``tools:`` and ``write_tools:`` lists on the same terms as an agent's
    ``tools:``; ``get_mcp_server()`` resolves those lists against the config it
    is given.

Usage::

    from sinan_agentic_core import load_agent_catalog

    catalog = load_agent_catalog("agents.yaml", knowledge_dir="knowledge/")

    # Resolve tools (expand groups, evaluate conditions)
    cfg = catalog.get("chatbot_agent", config=my_config)
    cfg.model   # "reasoning"
    cfg.tools   # ["think", "discover", ...] — groups expanded, conditions evaluated
    cfg.knowledge_text  # concatenated knowledge from scopes listed in the agent entry

    # Check agent-level condition
    if catalog.is_enabled("web_search_agent", config=my_config):
        ...
"""

import copy
import logging
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agents import Tool
from pydantic import BaseModel, ConfigDict, Field, RootModel, field_validator, model_validator

from ..core.capabilities import Capability
from ..core.model_retry import ModelRetryConfig
from ..core.model_settings import ReasoningEffort, ReasoningSummary, Verbosity
from ..core.tool_error_recovery import ToolErrorRecovery, build_tool_error_recovery
from ..core.tool_output_trim import ToolOutputTrimConfig
from ..core.turn_budget import TurnBudget, TurnBudgetConfig, build_turn_budget
from .capability_registry import (
    CapabilityNotFoundError,
    get_capability_registry,
)
from .declared_config import ConfigT, validate_declared
from .hosted_tools import HOSTED_TOOL_SETTINGS, HostedToolSettings

if TYPE_CHECKING:
    from ..mcp.yaml_schema import MCPServerConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public resolved type
# ---------------------------------------------------------------------------


class _NamedEntry(BaseModel):
    """A declared list entry naming something, with an optional ``config`` mapping.

    The shape the ``capabilities:`` and ``hosted_tools:`` lists share: a bare
    name is an entry with no config, and a null ``config`` is an empty one.
    Unknown keys are rejected, so a misspelt ``config`` fails the load instead
    of being dropped.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    config: dict[str, Any] = {}

    @model_validator(mode="before")
    @classmethod
    def _accept_a_bare_name(cls, value: Any) -> Any:
        return {"name": value} if isinstance(value, str) else value

    @field_validator("config", mode="before")
    @classmethod
    def _null_config_is_empty(cls, value: Any) -> Any:
        return {} if value is None else value


class CapabilityRef(_NamedEntry):
    """Reference to a registered capability with optional config.

    Parsed from the explicit ``capabilities:`` list in ``agents.yaml``::

        capabilities:
          - name: turn_budget
            config: { default_turns: 10 }
          - name: my_custom_capability
          - error_recovery

    Its shape is :class:`_NamedEntry`'s.
    """


class DeclaredModelSettings(BaseModel):
    """How hard the model thinks, how long it answers and whether it narrates.

    The shape of the top-level ``defaults:`` block and of the same three keys on
    an agent entry. Every field is optional: an unset one leaves the SDK default
    in place. Unknown keys are rejected, so a misspelt key in ``defaults:`` fails
    the load instead of being ignored.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    effort: ReasoningEffort | None = None
    verbosity: Verbosity | None = None
    reasoning_summary: ReasoningSummary | None = None


class AgentYamlEntry(BaseModel):
    """Resolved agent entry — tools are plain strings."""

    model: str
    description: str
    tools: list[str] = []
    guardrails: list[str] = []
    knowledge_text: str = ""
    max_turns: int | None = None
    turn_budget: TurnBudgetConfig | None = None
    error_recovery: bool = True
    invalid_output_recovery: bool = True
    model_retry: ModelRetryConfig | None = None
    # Seconds one model-call attempt may take. The SDK rejects a non-positive or
    # infinite value too, but only once the agent is built — constraining it here
    # fails the load that declared it instead.
    model_timeout: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    tool_output_trim: ToolOutputTrimConfig | None = None
    capabilities: list[CapabilityRef] = []
    effort: ReasoningEffort | None = None
    verbosity: Verbosity | None = None
    reasoning_summary: ReasoningSummary | None = None
    hosted_tools: list[HostedToolSettings] = []
    tool_rules: dict[str, dict[str, Any]] = {}

    def build_turn_budget(self) -> TurnBudget | None:
        """Create a TurnBudget from config, or None if not configured.

        The translation itself lives beside :class:`TurnBudget`; this entry only
        supplies the two things it holds — the declared budget and the agent's
        ``max_turns`` ceiling.
        """
        return build_turn_budget(self.turn_budget, self.max_turns)

    def build_error_recovery(self) -> ToolErrorRecovery | None:
        """Create a ToolErrorRecovery if enabled, or None if disabled.

        The translation itself lives beside :class:`ToolErrorRecovery`; this
        entry only supplies the one thing it holds — whether the agent declared
        recovery on.
        """
        return build_tool_error_recovery(self.error_recovery)

    def build_capabilities(self) -> list[Capability]:
        """Build all capabilities for this agent from YAML.

        Combines the built-in shorthand keys (``turn_budget``,
        ``error_recovery``) with any entries from the explicit
        ``capabilities:`` list, in that order. The list form goes through
        :class:`CapabilityRegistry` so user-registered capabilities work
        identically to built-ins.
        """
        built: list[Capability] = []

        budget = self.build_turn_budget()
        if budget is not None:
            built.append(budget)

        recovery = self.build_error_recovery()
        if recovery is not None:
            built.append(recovery)

        registry = get_capability_registry()
        for ref in self.capabilities:
            built.append(registry.build(ref.name, ref.config))
        return built

    def build_hosted_tools(self) -> list[Tool]:
        """Build the SDK tools for the hosted tools this agent declares.

        Each call builds fresh tool objects, in declaration order, ready for
        ``AgentDefinition(hosted_tools=...)``.
        """
        return [settings.build() for settings in self.hosted_tools]


# ---------------------------------------------------------------------------
# Config path resolution
# ---------------------------------------------------------------------------


def _resolve_dot_path(obj: object, path: str) -> Any:
    """Navigate a dot-separated attribute path on *obj*.

    Returns ``None`` when any segment is missing.
    """
    current: Any = obj
    for part in path.split("."):
        try:
            current = getattr(current, part)
        except AttributeError:
            return None
    return current


def _check_condition(when: str | None, config: object | None) -> bool:
    """Evaluate a ``when`` condition against *config*."""
    if not when:
        return True
    if config is None:
        return False
    return bool(_resolve_dot_path(config, when))


# ---------------------------------------------------------------------------
# Tool resolution
# ---------------------------------------------------------------------------


class _DeclaredToolGroups(RootModel[dict[str, list[str]]]):
    """The top-level ``tool_groups:`` block: each group's name and the tool names it holds.

    A root model rather than one with fields, because its keys are the group
    names the YAML declares: there is no fixed key set for ``extra="forbid"``
    to guard.
    """


def _parse_tool_groups(raw: dict[str, list[str]] | None) -> dict[str, list[str]]:
    """Validate the ``tool_groups:`` block and return a copy the caller does not share.

    A null block declares no group. Validation rebuilds every dict and list, so
    a later edit to *raw* cannot reach the result.

    Raises:
        ValueError: When the block is not a mapping, a group is not a list
            (``tool_groups: {nav: search}``), or an entry in a group is not a
            name (``tool_groups: {nav: [discover, 5]}``). The message names the
            block and the group and position (``nav.1``).
    """
    declared = {} if raw is None else raw
    return validate_declared(_DeclaredToolGroups, "The 'tool_groups' block", declared).root


class _DeclaredAgents(RootModel[dict[str, dict[str, Any]]]):
    """The top-level ``agents:`` block: each agent's name and the entry it declares.

    A root model, as :class:`_DeclaredToolGroups` is: its keys are the agent
    names the YAML declares. Each entry's own keys are validated by the parsers
    that read them.
    """


def _parse_agents(raw: dict[str, dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Validate the ``agents:`` block and return a copy the caller does not share.

    A null block declares no agent. The copy is deep, so a later edit to a value
    nested in an entry of *raw* cannot reach the result.

    Raises:
        ValueError: When the block is not a mapping (``agents: [chatbot]``) or
            an agent's entry is not a mapping (``agents: {chatbot: oops}``).
            The message names the block and the agent.
    """
    declared = {} if raw is None else raw
    return copy.deepcopy(validate_declared(_DeclaredAgents, "The 'agents' block", declared).root)


class _DeclaredMCPServers(RootModel[dict[str, Any]]):
    """The top-level ``mcp_servers:`` block: each server's name and the block it declares.

    A root model, as :class:`_DeclaredAgents` is, but its values are left
    unchecked: :func:`_validate_mcp_server` validates each server's block, and
    names the server when that block is not a mapping.
    """


def _parse_mcp_servers(raw: dict[str, dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Validate the ``mcp_servers:`` block and return a copy the caller does not share.

    A null block declares no server. The copy is deep, so a later edit to a
    value nested in a server's block of *raw* cannot reach the result.

    Raises:
        ValueError: When the block is not a mapping (``mcp_servers: [graph]``).
            The message names the block.
    """
    declared = {} if raw is None else raw
    return copy.deepcopy(
        validate_declared(_DeclaredMCPServers, "The 'mcp_servers' block", declared).root
    )


class _ToolEntry(BaseModel):
    """One entry of a declared tools list: a tool, possibly conditional, or a tool group.

    Declared as a bare tool name (``search``), a ``{tool: name, when: dot.path}``
    mapping whose ``when`` is optional, or a ``{group: name}`` mapping. Exactly one
    of ``tool`` and ``group`` is set, and ``when`` applies to a tool only. Unknown
    keys are rejected, so a misspelt ``when`` fails the load instead of leaving the
    tool always included.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool: str | None = None
    group: str | None = None
    when: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _accept_a_bare_name(cls, value: Any) -> Any:
        return {"tool": value} if isinstance(value, str) else value

    @model_validator(mode="after")
    def _a_tool_or_a_group(self) -> "_ToolEntry":
        if (self.tool is None) == (self.group is None):
            raise ValueError("an entry names either a 'tool' or a 'group'")
        if self.group is not None and self.when is not None:
            raise ValueError("'when' applies to a 'tool' entry, not to a 'group'")
        return self


class _DeclaredTools(BaseModel):
    """The ``tools:`` list on an agent entry: the tools and tool groups it uses."""

    model_config = ConfigDict(extra="forbid")

    tools: list[_ToolEntry] = []


def _parse_tools(agent_name: str, raw: dict[str, Any]) -> list[_ToolEntry]:
    """Validate the ``tools:`` list on an agent entry and return its entries.

    Each entry is one :class:`_ToolEntry` accepts. A key the agent leaves out, or
    sets to null, declares no tool. Whether a group is declared is not checked
    here: :func:`_resolve_tools` checks it on ``get()``.

    Raises:
        ValueError: When ``tools`` is not a list (``tools: search``), an entry is
            neither a name nor a mapping (``tools: [5]``), or a mapping entry
            names both or neither of ``tool`` and ``group``, puts ``when`` on a
            group, carries a value that is not a string or a key other than
            ``tool``, ``group`` and ``when``. The message names the agent and the
            entry's position (``tools.0``).
    """
    declared = {"tools": raw["tools"]} if raw.get("tools") is not None else {}
    return validate_declared(_DeclaredTools, f"Agent '{agent_name}'", declared).tools


class _DeclaredServerTools(BaseModel):
    """The ``tools:`` and ``write_tools:`` lists on an ``mcp_servers`` block."""

    model_config = ConfigDict(extra="forbid")

    tools: list[_ToolEntry] = []
    write_tools: list[_ToolEntry] = []


def _parse_server_tools(server_name: str, block: dict[str, Any]) -> _DeclaredServerTools:
    """Validate the two tool lists on an ``mcp_servers`` block into their entries.

    A key the block leaves out, or sets to null, declares no tool.

    Raises:
        ValueError: When a list or one of its entries is malformed, as
            :func:`_parse_tools` describes. The message names the server and the
            entry's position (``write_tools.1``).
    """
    declared = {
        key: block[key] for key in _DeclaredServerTools.model_fields if block.get(key) is not None
    }
    return validate_declared(_DeclaredServerTools, f"MCP server '{server_name}'", declared)


def _resolve_tools(
    entries: list[_ToolEntry],
    tool_groups: dict[str, list[str]],
    config: object | None,
) -> list[str]:
    """Resolve validated tool entries into the list of tool names they stand for.

    A tool is included when its ``when`` condition holds against *config* (always,
    when it declares none); a group expands to the tool names *tool_groups* holds
    for it.

    Raises:
        KeyError: When an entry names a group *tool_groups* does not hold.
    """
    resolved: list[str] = []
    for entry in entries:
        if entry.group is not None:
            if entry.group not in tool_groups:
                available = ", ".join(sorted(tool_groups.keys()))
                raise KeyError(f"Tool group '{entry.group}' not found. " f"Available: {available}")
            resolved.extend(tool_groups[entry.group])
        elif entry.tool is not None and _check_condition(entry.when, config):
            resolved.append(entry.tool)
    return resolved


# ---------------------------------------------------------------------------
# Capability resolution
# ---------------------------------------------------------------------------


class _DeclaredCapabilities(BaseModel):
    """The ``capabilities:`` list on an agent entry: the capabilities it adds."""

    model_config = ConfigDict(extra="forbid")

    capabilities: list[CapabilityRef] = []


def _parse_capabilities(agent_name: str, raw: dict[str, Any]) -> list[CapabilityRef]:
    """Validate the ``capabilities:`` list on an agent entry and return its references.

    Each entry is a name or a mapping with a ``name`` and an optional
    ``config``, as documented on :class:`CapabilityRef`. A key the agent leaves
    out, or sets to null, declares no capability. Whether a name is registered
    is not checked here: a capability may be registered after the catalog
    loads, so :func:`_check_capabilities_registered` runs on ``get()``.

    Raises:
        ValueError: When ``capabilities`` is not a list, an entry is neither a
            name nor a mapping (``capabilities: [5]``), or a mapping entry has
            no ``name``, a ``name`` that is not a string, a ``config`` that is
            not a mapping or a key :class:`CapabilityRef` does not define. The
            message names the agent and the entry's position
            (``capabilities.0``).
    """
    declared = {"capabilities": raw["capabilities"]} if raw.get("capabilities") is not None else {}
    return validate_declared(_DeclaredCapabilities, f"Agent '{agent_name}'", declared).capabilities


def _check_capabilities_registered(agent_name: str, refs: list[CapabilityRef]) -> None:
    """Fail when *refs* names a capability the registry does not hold.

    Raises:
        CapabilityNotFoundError: Naming the agent, the unknown capability and
            the registered ones.
    """
    registry = get_capability_registry()
    for ref in refs:
        if not registry.is_registered(ref.name):
            available = ", ".join(registry.list_names()) or "<none>"
            raise CapabilityNotFoundError(
                f"Agent '{agent_name}' references unknown capability "
                f"'{ref.name}'. Available: {available}"
            )


# ---------------------------------------------------------------------------
# Optional config blocks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _OptionalBlocks:
    """The optional config blocks one agent entry declares, validated."""

    turn_budget: TurnBudgetConfig | None
    model_retry: ModelRetryConfig | None
    tool_output_trim: ToolOutputTrimConfig | None


def _parse_optional_block(
    agent_name: str,
    raw: dict[str, Any],
    key: str,
    model: type[ConfigT],
) -> ConfigT | None:
    """Validate the optional config block *key* on an agent entry as *model*.

    Every optional block is fully defaulted, so an empty mapping is a
    declaration — ``turn_budget: {}`` opts in with defaults. Only a missing
    key (or an explicitly null one) means the agent opts out.

    Raises:
        ValueError: When the block is not a mapping, carries a key *model* does
            not define, or a value it does not accept. The message names the
            agent, the block and the offending key.
    """
    block = raw.get(key)
    if block is None:
        return None
    return validate_declared(model, f"Agent '{agent_name}' {key}", block)


def _parse_optional_blocks(agent_name: str, raw: dict[str, Any]) -> _OptionalBlocks:
    """Validate every optional config block an agent entry declares."""
    return _OptionalBlocks(
        turn_budget=_parse_optional_block(agent_name, raw, "turn_budget", TurnBudgetConfig),
        model_retry=_parse_optional_block(agent_name, raw, "model_retry", ModelRetryConfig),
        tool_output_trim=_parse_optional_block(
            agent_name, raw, "tool_output_trim", ToolOutputTrimConfig
        ),
    )


# ---------------------------------------------------------------------------
# Declared entry keys
# ---------------------------------------------------------------------------

# The agent entry keys ``get()`` hands to :class:`AgentYamlEntry` as declared,
# with no resolution against a config, a registry or another block.
_DECLARED_ENTRY_KEYS = frozenset(
    {
        "model",
        "description",
        "guardrails",
        "max_turns",
        "error_recovery",
        "invalid_output_recovery",
        "model_timeout",
        "tool_rules",
    }
)


def _parse_declared_entry_keys(agent_name: str, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate the keys an agent entry hands to :class:`AgentYamlEntry` as declared.

    Returns the validated values of every key in :data:`_DECLARED_ENTRY_KEYS`,
    an undeclared one at its :class:`AgentYamlEntry` default.

    Raises:
        ValueError: When ``model`` or ``description`` is missing, or a key
            carries a value :class:`AgentYamlEntry` does not accept
            (``model_timeout: 0``, ``max_turns: many``). The message names the
            agent and the offending key.
    """
    declared = {key: raw[key] for key in _DECLARED_ENTRY_KEYS if key in raw}
    entry = validate_declared(AgentYamlEntry, f"Agent '{agent_name}'", declared)
    return entry.model_dump(include=set(_DECLARED_ENTRY_KEYS))


# ---------------------------------------------------------------------------
# Agent condition and unknown keys
# ---------------------------------------------------------------------------


class _DeclaredAgentCondition(BaseModel):
    """The keys of an agent entry no other parse reads: its ``when`` condition.

    Unknown keys are rejected, so once every other parse has taken its own keys
    a key left over is one nothing reads — a misspelt ``capabilites`` fails the
    load instead of leaving the agent without its capabilities.
    """

    model_config = ConfigDict(extra="forbid")

    when: str | None = None


def _entry_keys_read_elsewhere() -> frozenset[str]:
    """The agent entry keys a parse other than :func:`_parse_agent_condition` reads.

    Taken from those parses' own models, so a key they come to read is known
    here without a second list naming it. The optional blocks' keys are the
    field names of :class:`_OptionalBlocks`.
    """
    return frozenset().union(
        _DECLARED_ENTRY_KEYS,
        DeclaredModelSettings.model_fields,
        _DeclaredTools.model_fields,
        _DeclaredKnowledge.model_fields,
        _DeclaredCapabilities.model_fields,
        _DeclaredHostedTools.model_fields,
        (block.name for block in fields(_OptionalBlocks)),
    )


def _parse_agent_condition(agent_name: str, raw: dict[str, Any]) -> str | None:
    """Validate the keys of an agent entry no other parse reads, and return its ``when``.

    A key the agent leaves out, or sets to null, declares no condition.

    Raises:
        ValueError: When ``when`` is not a dot-path string (``when: 5``), or the
            entry carries a key no parse reads (``capabilites: [turn_budget]``).
            The message names the agent and the key.
    """
    read_elsewhere = _entry_keys_read_elsewhere()
    unread = {key: value for key, value in raw.items() if key not in read_elsewhere}
    return validate_declared(_DeclaredAgentCondition, f"Agent '{agent_name}'", unread).when


# ---------------------------------------------------------------------------
# MCP server resolution
# ---------------------------------------------------------------------------


def _validate_mcp_server(
    name: str, block: Any, tools: list[Any], write_tools: list[Any]
) -> "MCPServerConfig":
    """Validate the ``mcp_servers`` block *name* as an ``MCPServerConfig``.

    The whole block is forwarded, so an unrecognized key reaches the model's
    ``extra="forbid"`` gate instead of being dropped here. ``name`` comes from
    the mapping key rather than the block, and the two tool lists are supplied
    by the caller: their declared entries (groups, conditional tools) are not
    the model's plain strings until resolved against a config.

    Raises:
        ValueError: When the block is not a mapping, carries a key the model
            does not define, or a value of the wrong shape. The message names
            the server and the offending key.
    """
    # Imported here: ``sinan_agentic_core.mcp`` imports the registry package,
    # so a module-level import would be circular.
    from ..mcp.yaml_schema import MCPServerConfig

    owner = f"MCP server '{name}'"
    if not isinstance(block, dict):
        return validate_declared(MCPServerConfig, owner, block)
    return validate_declared(
        MCPServerConfig,
        owner,
        {**block, "name": name, "tools": tools, "write_tools": write_tools},
    )


# ---------------------------------------------------------------------------
# Declared model settings resolution
# ---------------------------------------------------------------------------


def _resolve_declared_model_settings(
    agent_name: str, raw_agent: dict[str, Any], defaults: DeclaredModelSettings
) -> DeclaredModelSettings:
    """The agent's effective declared model settings: its own keys over *defaults*.

    A key the agent leaves out, or sets to null, falls back to the default.
    """
    declared = {
        key: raw_agent[key]
        for key in DeclaredModelSettings.model_fields
        if raw_agent.get(key) is not None
    }
    own = validate_declared(DeclaredModelSettings, f"Agent '{agent_name}'", declared)
    return defaults.model_copy(update=own.model_dump(exclude_none=True))


# ---------------------------------------------------------------------------
# Hosted tools resolution
# ---------------------------------------------------------------------------


class _DeclaredHostedTool(_NamedEntry):
    """One entry of an agent's ``hosted_tools:`` list: a hosted tool and its raw settings.

    The name must be one :data:`HOSTED_TOOL_SETTINGS` knows. The ``config``
    mapping is validated afterwards by that tool's own settings model.
    """

    @field_validator("name")
    @classmethod
    def _a_known_hosted_tool(cls, name: str) -> str:
        if name not in HOSTED_TOOL_SETTINGS:
            available = ", ".join(sorted(HOSTED_TOOL_SETTINGS))
            raise ValueError(f"unknown hosted tool; available: {available}")
        return name


class _DeclaredHostedTools(BaseModel):
    """The ``hosted_tools:`` list on an agent entry: the hosted tools it uses."""

    model_config = ConfigDict(extra="forbid")

    hosted_tools: list[_DeclaredHostedTool] = []


def _parse_hosted_tools(agent_name: str, raw: dict[str, Any]) -> list[HostedToolSettings]:
    """Validate the ``hosted_tools:`` list on an agent entry into typed settings.

    Each entry is a hosted tool's name, or a mapping with a ``name`` and an
    optional ``config`` mapping of that tool's settings. A key the agent leaves
    out, or sets to null, declares none.

    Raises:
        ValueError: When ``hosted_tools`` is not a list, an entry is neither a
            name nor a mapping (``hosted_tools: [5]``), or a mapping entry has
            no ``name``, a ``name`` that is not a string or not a hosted tool
            :data:`HOSTED_TOOL_SETTINGS` knows, a ``config`` that is not a
            mapping or a key other than ``name`` and ``config``. The message
            names the agent and the entry's position (``hosted_tools.0``). Also
            when an entry's ``config`` carries settings its tool does not
            accept, naming the agent, the entry and the tool
            (``hosted_tools.0 (code_interpreter)``).
    """
    declared = {"hosted_tools": raw["hosted_tools"]} if raw.get("hosted_tools") is not None else {}
    entries = validate_declared(_DeclaredHostedTools, f"Agent '{agent_name}'", declared)
    return [
        validate_declared(
            HOSTED_TOOL_SETTINGS[entry.name],
            f"Agent '{agent_name}' hosted_tools.{index} ({entry.name})",
            entry.config,
        )
        for index, entry in enumerate(entries.hosted_tools)
    ]


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


class AgentCatalog:
    """Agent catalog loaded from ``agents.yaml``.

    Holds raw YAML data and resolves tool groups / conditions on ``get()``.
    Knowledge scopes are pre-loaded from YAML files and cached.
    Also stores ``mcp_servers`` definitions for MCP server building.

    A catalog is a fixed in-process view of the parsed YAML in both directions:
    every mapping it is given is copied on the way in, and every entry it
    resolves owns its values. So what it resolves never changes after
    construction, and a consumer editing a resolved entry cannot write back
    into the catalog.
    """

    def __init__(
        self,
        tool_groups: dict[str, list[str]] | None,
        raw_agents: dict[str, dict[str, Any]] | None,
        knowledge: dict[str, str] | None = None,
        raw_mcp_servers: dict[str, dict[str, Any]] | None = None,
        model_defaults: dict[str, Any] | None = None,
    ) -> None:
        """Build a catalog over already-parsed YAML data.

        Every mapping is copied, so a later edit to a caller's dict does not
        reach the catalog and two catalogs built from the same data never share
        one mapping. ``knowledge`` is read once, here, into each agent's
        knowledge text, so a scope added to it later reaches no agent;
        ``tool_groups`` is rebuilt by its validation, a group's tool list
        included; the other two nest a mutable value — an agent block, an MCP
        server block — so they are copied all the way down.

        Args:
            tool_groups: Named tool sets, referenced via ``group: name``. None
                declares no group.
            raw_agents: Raw agent entries, keyed by agent name. None declares
                no agent.
            knowledge: Pre-loaded knowledge text, keyed by scope name.
            raw_mcp_servers: Raw ``mcp_servers`` blocks, keyed by server name.
                None declares no server.
            model_defaults: The raw top-level ``defaults:`` block — the
                ``effort``, ``verbosity`` and ``reasoning_summary`` every agent
                that declares none of its own inherits. None declares no
                default.

        Raises:
            ValueError: When the ``tool_groups`` block is not a mapping of
                group names to lists of tool names, when the ``agents`` block is
                not a mapping of agent names to entry mappings, when an agent is missing its
                ``model`` or ``description``, or declares a ``guardrails``, ``max_turns``,
                ``error_recovery``, ``invalid_output_recovery``,
                ``model_timeout`` or ``tool_rules`` value ``AgentYamlEntry``
                does not accept, when the ``defaults:`` block is not a mapping,
                when it or an agent declares an ``effort``, ``verbosity`` or
                ``reasoning_summary`` the model does not accept, an agent's
                ``knowledge`` is not a list of scope names, an agent's ``tools``
                is not a list of tool names, ``{group: name}`` or
                ``{tool: name, when: dot.path}``
                mappings, an agent's ``capabilities`` is not a list
                of capability names or ``name``/``config`` mappings, an
                agent's ``hosted_tools`` is not a list of hosted tool names or
                ``name``/``config`` mappings, names an unknown hosted tool or
                carries settings it does not accept, or an agent's
                ``turn_budget``, ``model_retry`` or ``tool_output_trim`` block is
                not a mapping or carries a key or value its model rejects, an
                agent's ``when`` is not a dot-path string, an agent entry
                carries a key the catalog does not read, or the
                ``mcp_servers`` block is not a mapping of server names to blocks,
                or a server's block is not a mapping or carries a key or value
                ``MCPServerConfig`` rejects, or its ``tools`` or ``write_tools`` is
                not a list of tool names, ``{group: name}`` or
                ``{tool: name, when: dot.path}`` mappings. The message names the agent, the MCP
                server or the block, and the offending key or entry, so a typo
                fails the load rather than a run. A non-name inside a group is
                named as the group's entry (``nav.1``), not as the agent's.
        """
        self._tool_groups: dict[str, list[str]] = _parse_tool_groups(tool_groups)
        self._raw_agents: dict[str, dict[str, Any]] = _parse_agents(raw_agents)
        self._raw_mcp_servers: dict[str, dict[str, Any]] = _parse_mcp_servers(raw_mcp_servers)

        defaults = validate_declared(
            DeclaredModelSettings,
            "The 'defaults' block",
            {} if model_defaults is None else model_defaults,
        )
        # Resolved once, here, so an invalid value fails the load that declared it
        # rather than the first get() — or the first run — that reads it.
        self._declared_entry_keys: dict[str, dict[str, Any]] = {
            name: _parse_declared_entry_keys(name, raw) for name, raw in self._raw_agents.items()
        }
        self._knowledge_text: dict[str, str] = {
            name: _resolve_knowledge(_parse_knowledge_scopes(name, raw), knowledge or {})
            for name, raw in self._raw_agents.items()
        }
        self._declared_model_settings: dict[str, DeclaredModelSettings] = {
            name: _resolve_declared_model_settings(name, raw, defaults)
            for name, raw in self._raw_agents.items()
        }
        self._tools: dict[str, list[_ToolEntry]] = {
            name: _parse_tools(name, raw) for name, raw in self._raw_agents.items()
        }
        self._capabilities: dict[str, list[CapabilityRef]] = {
            name: _parse_capabilities(name, raw) for name, raw in self._raw_agents.items()
        }
        self._hosted_tools: dict[str, list[HostedToolSettings]] = {
            name: _parse_hosted_tools(name, raw) for name, raw in self._raw_agents.items()
        }
        self._optional_blocks: dict[str, _OptionalBlocks] = {
            name: _parse_optional_blocks(name, raw) for name, raw in self._raw_agents.items()
        }
        # Last of the agent parses: each one above reports a bad value under its
        # own key, and what is left after them is a ``when`` or a key none reads.
        self._conditions: dict[str, str | None] = {
            name: _parse_agent_condition(name, raw) for name, raw in self._raw_agents.items()
        }
        # A server's tool lists resolve against the config ``get_mcp_server()`` is
        # given, so the load validates them as declared and checks the rest of the
        # block with them left empty. The block is checked first: it may not be a
        # mapping at all.
        self._mcp_server_tools: dict[str, _DeclaredServerTools] = {}
        for server_name, block in self._raw_mcp_servers.items():
            _validate_mcp_server(server_name, block, tools=[], write_tools=[])
            self._mcp_server_tools[server_name] = _parse_server_tools(server_name, block)

    def get(
        self,
        name: str,
        config: object | None = None,
    ) -> AgentYamlEntry:
        """Get a resolved agent entry.

        Groups are expanded and conditional tools are evaluated against
        *config*.  If *config* is ``None``, conditional tools are skipped.
        Knowledge scopes listed in the agent's ``knowledge`` key are
        concatenated into ``knowledge_text``. ``effort``, ``verbosity`` and
        ``reasoning_summary`` are the effective values: the agent's own key, or
        the ``defaults:`` block's when it declares none.

        The returned entry owns everything it carries: editing it — including a
        value nested inside ``tool_rules`` or a capability's ``config`` — cannot
        change the catalog or another entry resolved from it.

        Raises:
            KeyError: If the agent is not defined in agents.yaml, or its tools
                reference an unknown tool group.
            CapabilityNotFoundError: If its ``capabilities`` names a capability
                the registry does not hold.
        """
        if name not in self._raw_agents:
            available = ", ".join(sorted(self._raw_agents.keys()))
            raise KeyError(f"Agent '{name}' not found in agents.yaml. " f"Available: {available}")
        # Copied on the way out for the same reason the constructor copies on the
        # way in. Pydantic rebuilds only the containers it has a declared type
        # for and stops at ``Any``: the values inside a tool rule are handed over
        # as-is, so without this copy they would be the catalog's own objects and
        # editing a resolved entry would change what every later ``get()`` returns.
        entry_keys = copy.deepcopy(self._declared_entry_keys[name])
        # The blocks and the capability references were validated at load into
        # mutable models, and Pydantic hands a model instance through as-is — a
        # ``CapabilityRef.config`` included — so each entry gets its own copy.
        blocks = copy.deepcopy(self._optional_blocks[name])
        capabilities = copy.deepcopy(self._capabilities[name])
        # A capability may be registered after the catalog loads, so whether each
        # name is known is checked here rather than at load.
        _check_capabilities_registered(name, capabilities)
        declared = self._declared_model_settings[name]

        return validate_declared(
            AgentYamlEntry,
            f"Agent '{name}'",
            {
                **entry_keys,
                "tools": _resolve_tools(self._tools[name], self._tool_groups, config),
                "knowledge_text": self._knowledge_text[name],
                "turn_budget": blocks.turn_budget,
                "model_retry": blocks.model_retry,
                "tool_output_trim": blocks.tool_output_trim,
                "capabilities": capabilities,
                "effort": declared.effort,
                "verbosity": declared.verbosity,
                "reasoning_summary": declared.reasoning_summary,
                "hosted_tools": list(self._hosted_tools[name]),
            },
        )

    def is_enabled(
        self,
        name: str,
        config: object | None = None,
    ) -> bool:
        """Check if an agent passes its ``when`` condition.

        Returns ``True`` when the agent has no ``when`` clause.
        Returns ``False`` when the agent is not in the catalog. The clause was
        validated as a dot-path string when the catalog loaded.
        """
        if name not in self._conditions:
            return False
        return _check_condition(self._conditions[name], config)

    def list_agents(self) -> list[str]:
        """List all agent names in the catalog."""
        return list(self._raw_agents.keys())

    def get_mcp_server(
        self,
        name: str,
        config: object | None = None,
    ) -> "MCPServerConfig":
        """Get a resolved MCP server definition.

        Tool groups are expanded and conditional tools evaluated, same as
        agent tool resolution.

        The returned config owns everything it carries: editing it — including a
        value nested inside ``resources`` or ``prompts`` — cannot change the
        catalog or another config resolved from it.

        Raises:
            KeyError: If the MCP server is not defined in agents.yaml, or its
                tool lists reference an unknown tool group. The block, its tool
                lists included, was validated when the catalog loaded.
        """
        if name not in self._raw_mcp_servers:
            available = ", ".join(sorted(self._raw_mcp_servers.keys()))
            raise KeyError(
                f"MCP server '{name}' not found in agents.yaml. " f"Available: {available}"
            )

        # Copied on the way out for the same reason ``get()`` copies, and the same
        # whole-block treatment: every field on ``MCPServerConfig`` is concretely
        # typed today, so Pydantic rebuilds the tree and nothing aliases without
        # this — but that holds only until a field typed ``Any`` is added, and the
        # copy is what keeps the boundary correct then instead of making each new
        # field re-derive the analysis.
        block = copy.deepcopy(self._raw_mcp_servers[name])
        declared_tools = self._mcp_server_tools[name]
        return _validate_mcp_server(
            name,
            block,
            tools=_resolve_tools(declared_tools.tools, self._tool_groups, config),
            write_tools=_resolve_tools(declared_tools.write_tools, self._tool_groups, config),
        )

    def list_mcp_servers(self) -> list[str]:
        """List all MCP server names in the catalog."""
        return list(self._raw_mcp_servers.keys())


# ---------------------------------------------------------------------------
# Knowledge resolution
# ---------------------------------------------------------------------------


class _DeclaredKnowledge(BaseModel):
    """The ``knowledge:`` list on an agent entry: the scope names it reads."""

    model_config = ConfigDict(extra="forbid")

    knowledge: list[str] = []


def _parse_knowledge_scopes(agent_name: str, raw: dict[str, Any]) -> list[str]:
    """Validate the ``knowledge:`` list on an agent entry and return its scope names.

    A key the agent leaves out, or sets to null, declares no scope. A scope name
    the knowledge map does not hold is not an error here: it resolves to nothing.

    Raises:
        ValueError: When ``knowledge`` is not a list, or an entry in it is not a
            name (``knowledge: [global, 5]``). The message names the agent and
            the entry's position (``knowledge.1``).
    """
    declared = {"knowledge": raw["knowledge"]} if raw.get("knowledge") is not None else {}
    return validate_declared(_DeclaredKnowledge, f"Agent '{agent_name}'", declared).knowledge


def _resolve_knowledge(
    scopes: list[str],
    knowledge: dict[str, str],
) -> str:
    """Concatenate knowledge content for the listed scopes."""
    if not scopes:
        return ""
    parts: list[str] = []
    for scope in scopes:
        text = knowledge.get(scope, "")
        if text:
            parts.append(text.strip())
    return "\n\n".join(parts)


class _DeclaredKnowledgeFile(BaseModel):
    """One ``knowledge/*.yaml`` file: the knowledge text of its scope."""

    model_config = ConfigDict(extra="forbid")

    content: str = ""


def _load_knowledge_dir(knowledge_dir: Path) -> dict[str, str]:
    """Load all YAML files from a knowledge directory.

    Each file's stem becomes the scope name (e.g., ``global.yaml`` -> ``"global"``).
    Each file is a mapping whose only key is ``content``, the knowledge text. An
    empty file, or an empty ``content``, declares no knowledge for its scope.

    Raises:
        ValueError: When a file is not a mapping, its ``content`` is not a string
            (``content: [x]``), or it carries any other key (a misspelt
            ``contents:``). The message names the file's scope and the key.
    """
    try:
        import yaml
    except ImportError:
        return {}

    if not knowledge_dir.is_dir():
        return {}

    knowledge: dict[str, str] = {}
    for yaml_file in sorted(knowledge_dir.glob("*.yaml")):
        with open(yaml_file, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        owner = f"Knowledge file '{yaml_file.stem}'"
        declared = {} if data is None else data
        content = validate_declared(_DeclaredKnowledgeFile, owner, declared).content
        if content:
            knowledge[yaml_file.stem] = content
    return knowledge


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


class _DeclaredAgentsFile(BaseModel):
    """The top level of ``agents.yaml``: the four blocks the catalog reads.

    Each block's value is left unchecked here: :class:`AgentCatalog` validates
    each one and names the block when it is malformed. This model guards the
    key set, so a misspelt block (``mcp_server:``) fails rather than being
    dropped.
    """

    model_config = ConfigDict(extra="forbid")

    tool_groups: Any = None
    agents: Any = None
    mcp_servers: Any = None
    defaults: Any = None


def load_agent_catalog(
    path: str | Path,
    knowledge_dir: str | Path | None = None,
) -> AgentCatalog:
    """Load agent catalog from a YAML file.

    Args:
        path: Path to the agents.yaml file.
        knowledge_dir: Optional path to a directory containing knowledge
            YAML files (one per scope). Each file holds a ``content`` key
            and nothing else. If relative, resolved against the agents.yaml
            parent dir.

    Returns:
        AgentCatalog with all agent entries and pre-loaded knowledge.

    Raises:
        ValueError: When the file is not a mapping, or declares a top-level key
            other than ``tool_groups``, ``agents``, ``mcp_servers`` and
            ``defaults`` (a misspelt ``mcp_server:``), naming the file and the
            key; when the ``tool_groups`` block is not a mapping of group
            names to lists of tool names, when the ``agents`` block is not a
            mapping of agent names to entry mappings, when an agent is missing its
            ``model`` or ``description`` or declares an invalid ``guardrails``, ``max_turns``,
            ``error_recovery``, ``invalid_output_recovery``, ``model_timeout``
            or ``tool_rules``, when the ``defaults:`` block is not a mapping,
            when it or an agent declares an invalid ``effort``, ``verbosity``
            or ``reasoning_summary``, an agent's ``tools`` list is malformed, an
            agent's ``hosted_tools`` is malformed,
            names an unknown hosted tool or carries invalid settings, or
            an agent's ``turn_budget``, ``model_retry`` or ``tool_output_trim``
            block is invalid, an agent's ``when`` is not a dot-path string, an
            agent entry carries a key the catalog does not read, or the
            ``mcp_servers`` block is not a mapping of
            server names to blocks, or a server's block, its ``tools`` and
            ``write_tools`` lists included, is invalid, or a knowledge file is
            not a mapping holding a string ``content`` and nothing else.
    """
    try:
        import yaml
    except ImportError:
        raise ImportError(
            "PyYAML is required for agent catalog loading. " "Install it with: pip install pyyaml"
        )

    path = Path(path)
    if not path.exists():
        logger.warning("agents.yaml not found at %s, using empty catalog", path)
        return AgentCatalog(tool_groups={}, raw_agents={})

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    declared = validate_declared(
        _DeclaredAgentsFile, f"Agents file '{path}'", {} if data is None else data
    )

    knowledge: dict[str, str] = {}
    if knowledge_dir is not None:
        kdir = Path(knowledge_dir)
        if not kdir.is_absolute():
            kdir = path.parent / kdir
        knowledge = _load_knowledge_dir(kdir)

    return AgentCatalog(
        tool_groups=declared.tool_groups,
        raw_agents=declared.agents,
        knowledge=knowledge,
        raw_mcp_servers=declared.mcp_servers,
        model_defaults=declared.defaults,
    )
