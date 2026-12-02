"""Hosted tools an agent declares in ``agents.yaml``.

OpenAI's hosted tools run on OpenAI's servers rather than in the consuming
process. An agent lists the ones it uses under ``hosted_tools:``, each by name
with optional settings::

    hosted_tools:
      - code_interpreter                # automatically created container
      - name: code_interpreter
        config:
          memory_limit: 4g
          file_ids: [file-abc]

Each declarable tool has a settings model here that validates its ``config:``
mapping and builds the SDK tool from it; :data:`HOSTED_TOOL_SETTINGS` maps the
YAML name to that model. Declaring another hosted tool is one more settings
class and one more entry in the mapping — the YAML shape does not change.

This module is the one place the SDK's hosted-tool classes and the ``openai``
parameter shapes they carry are named, so the catalog deals in typed settings
and never in vendor dicts. It also holds :func:`resolve_hosted_tools`, the one
resolution of ``AgentDefinition.hosted_tools`` both agent builders share, so a
hosted tool reaches an agent whichever path builds it.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Literal

from agents import CodeInterpreterTool, Tool
from openai.types.responses import (
    ContainerNetworkPolicyAllowlistParam,
    ContainerNetworkPolicyDisabledParam,
)
from openai.types.responses.tool_param import (
    CodeInterpreter,
    CodeInterpreterContainer,
    CodeInterpreterContainerCodeInterpreterToolAuto,
    CodeInterpreterContainerCodeInterpreterToolAutoNetworkPolicy,
)
from pydantic import BaseModel, ConfigDict, model_validator

logger = logging.getLogger(__name__)

# Memory a code interpreter container may use — the values the API accepts.
CodeInterpreterMemoryLimit = Literal["1g", "4g", "16g", "64g"]

# Contexts the model may call a hosted tool from — the values the API accepts.
HostedToolCaller = Literal["direct", "programmatic"]


class HostedToolSettings(BaseModel, ABC):
    """Validated settings for one declared hosted tool.

    Frozen and holding only immutable values, so a catalog can hand the same
    settings to every entry it resolves without one consumer's edit reaching
    another. Unknown keys are rejected, so a misspelt setting fails the load
    instead of being ignored.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    @abstractmethod
    def build(self) -> Tool:
        """Build a fresh SDK tool configured as declared."""


class CodeInterpreterNetworkPolicy(BaseModel):
    """Outbound network access for an automatically created container.

    ``disabled`` cuts it off; ``allowlist`` permits only ``allowed_domains``.
    Domain-scoped secrets are not declarable: credentials do not belong in
    ``agents.yaml``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["disabled", "allowlist"]
    allowed_domains: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _domains_match_type(self) -> "CodeInterpreterNetworkPolicy":
        if self.type == "allowlist" and not self.allowed_domains:
            raise ValueError("an 'allowlist' network policy needs at least one allowed_domains")
        if self.type == "disabled" and self.allowed_domains:
            raise ValueError("a 'disabled' network policy takes no allowed_domains")
        return self

    def to_param(self) -> CodeInterpreterContainerCodeInterpreterToolAutoNetworkPolicy:
        """The policy in the shape the Responses API takes."""
        if self.type == "disabled":
            disabled: ContainerNetworkPolicyDisabledParam = {"type": "disabled"}
            return disabled
        allowlist: ContainerNetworkPolicyAllowlistParam = {
            "type": "allowlist",
            "allowed_domains": list(self.allowed_domains),
        }
        return allowlist


class CodeInterpreterSettings(HostedToolSettings):
    """Settings for OpenAI's code interpreter.

    With no ``container_id`` the API creates a container automatically, and
    ``file_ids``, ``memory_limit`` and ``network_policy`` configure it. With a
    ``container_id`` the agent runs in that existing container, whose own
    settings apply, so those three are rejected beside it.
    """

    container_id: str | None = None
    file_ids: tuple[str, ...] = ()
    memory_limit: CodeInterpreterMemoryLimit | None = None
    network_policy: CodeInterpreterNetworkPolicy | None = None
    allowed_callers: tuple[HostedToolCaller, ...] | None = None

    @model_validator(mode="after")
    def _auto_options_need_an_auto_container(self) -> "CodeInterpreterSettings":
        if self.container_id is None:
            return self
        declared = [
            key
            for key, value in (
                ("file_ids", self.file_ids),
                ("memory_limit", self.memory_limit),
                ("network_policy", self.network_policy),
            )
            if value
        ]
        if declared:
            raise ValueError(
                f"{', '.join(declared)} configure an automatically created container "
                "and cannot be combined with container_id"
            )
        return self

    def build(self) -> CodeInterpreterTool:
        """Build a ``CodeInterpreterTool`` configured as declared."""
        container: CodeInterpreterContainer
        if self.container_id is not None:
            container = self.container_id
        else:
            auto: CodeInterpreterContainerCodeInterpreterToolAuto = {"type": "auto"}
            if self.file_ids:
                auto["file_ids"] = list(self.file_ids)
            if self.memory_limit is not None:
                auto["memory_limit"] = self.memory_limit
            if self.network_policy is not None:
                auto["network_policy"] = self.network_policy.to_param()
            container = auto

        tool_config: CodeInterpreter = {"type": "code_interpreter", "container": container}
        if self.allowed_callers is not None:
            tool_config["allowed_callers"] = list(self.allowed_callers)
        return CodeInterpreterTool(tool_config=tool_config)


# The hosted tools ``agents.yaml`` can declare, by the name an entry lists.
HOSTED_TOOL_SETTINGS: dict[str, type[HostedToolSettings]] = {
    "code_interpreter": CodeInterpreterSettings,
}


def resolve_hosted_tools(hosted_tools: list[Any]) -> list[Any]:
    """Resolve ``AgentDefinition.hosted_tools`` into the tool objects an agent carries.

    Each entry is either a tool instance — what
    :meth:`AgentYamlEntry.build_hosted_tools` returns — kept as-is, or a
    zero-argument factory called here. A factory that raises is logged and
    skipped, so one broken hosted tool does not stop the agent from building.

    Both agent builders call this — :meth:`BaseAgentRunner.create_agent` and
    :func:`create_agent_from_registry` — so a declared hosted tool reaches every
    execution path.
    """
    tools: list[Any] = []
    for entry in hosted_tools:
        try:
            tool = entry() if callable(entry) else entry
        except Exception as e:
            logger.error(f"Failed to create hosted tool: {e}")
            continue
        tools.append(tool)
        logger.info(f"Added hosted tool: {type(tool).__name__}")
    return tools
