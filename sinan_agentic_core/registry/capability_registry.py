"""Capability Registry — register and resolve named capability factories.

Mirrors :class:`ToolRegistry` for capabilities. A capability factory is a
callable that takes a ``config`` dict (parsed from YAML) and returns a
:class:`Capability` instance.

The two built-in factories — ``turn_budget`` and ``error_recovery`` — are
registered on import so users can refer to them from ``agents.yaml``
without writing any Python. Custom capabilities register via the
:func:`register_capability` decorator::

    from sinan_agentic_core import register_capability, Capability

    @register_capability("audit_log")
    def build_audit_log(config: dict) -> Capability:
        return MyAuditCapability(**config)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..core.capabilities import Capability
from .declared_config import validate_declared

CapabilityFactory = Callable[[dict[str, Any]], Capability]


class CapabilityNotFoundError(KeyError):
    """Raised when a YAML capability reference points to an unregistered name."""


def _detach(value: Any) -> Any:
    """Rebuild every mapping and list in *value*, leaving anything else shared.

    Mappings and lists are the two containers YAML produces, so rebuilding them
    all the way down detaches the whole declared payload. Everything else is
    handed over as-is: a scalar cannot be edited, and a live object a caller
    passes alongside its declaration — a tool registry, a tracer sink — is meant
    to stay that caller's object, which a copy would silently replace with a
    lookalike.
    """
    if isinstance(value, dict):
        return {key: _detach(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_detach(item) for item in value]
    return value


def _copy_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Copy a capability config all the way down before a factory receives it."""
    if not config:
        return {}
    return {key: _detach(value) for key, value in config.items()}


class CapabilityRegistry:
    """Central registry mapping capability names to factory callables."""

    def __init__(self) -> None:
        self._factories: dict[str, CapabilityFactory] = {}

    def register(self, name: str, factory: CapabilityFactory) -> None:
        """Register *factory* under *name*. Re-registration overwrites."""
        self._factories[name] = factory

    def is_registered(self, name: str) -> bool:
        return name in self._factories

    def list_names(self) -> list[str]:
        return sorted(self._factories.keys())

    def get(self, name: str) -> CapabilityFactory:
        """Return the factory for *name* or raise :class:`CapabilityNotFoundError`."""
        if name not in self._factories:
            available = ", ".join(self.list_names()) or "<none>"
            raise CapabilityNotFoundError(
                f"Capability '{name}' is not registered. Available: {available}"
            )
        return self._factories[name]

    def build(self, name: str, config: dict[str, Any] | None = None) -> Capability:
        """Resolve *name* through the registry and invoke its factory.

        The factory receives its own config: a capability that keeps what it was
        built with — ``MyCapability(**config)``, the shape this module documents
        — cannot write back into the declaration it came from, and two
        capabilities built from one declaration never share a value. The copy
        goes all the way down because ``config`` is typed ``dict[str, Any]`` and
        a declared value nests; a one-level copy would detach only the outer
        mapping and leave every value inside it the caller's own object.
        """
        factory = self.get(name)
        return factory(_copy_config(config))


_global_registry = CapabilityRegistry()


def get_capability_registry() -> CapabilityRegistry:
    """Return the process-wide capability registry."""
    return _global_registry


def register_capability(
    name: str,
) -> Callable[[CapabilityFactory], CapabilityFactory]:
    """Decorator: register *factory* under *name* in the global registry.

    Usage::

        @register_capability("audit_log")
        def build_audit_log(config: dict) -> Capability:
            return AuditLog(**config)
    """

    def decorator(factory: CapabilityFactory) -> CapabilityFactory:
        _global_registry.register(name, factory)
        return factory

    return decorator


# ---------------------------------------------------------------------------
# Built-in capability factories
# ---------------------------------------------------------------------------

_TURN_BUDGET = "turn_budget"
_ERROR_RECOVERY = "error_recovery"


def _config_owner(name: str) -> str:
    """Name a capability's declared config the way a validation failure reports it."""
    return f"Capability '{name}' config"


@register_capability(_TURN_BUDGET)
def _build_turn_budget(config: dict[str, Any]) -> Capability:
    """Build a :class:`TurnBudget` from YAML config.

    Goes through the same :class:`TurnBudgetConfig` translation as the
    ``turn_budget:`` shorthand on an agent entry, so both paths build the budget
    one way. ``absolute_max`` is the agent's hard ceiling rather than part of the
    declared budget, so it is read off the entry and passed alongside; on the
    shorthand path it comes from the agent's ``max_turns``.

    Raises:
        ValueError: When the config carries a key :class:`TurnBudgetConfig` does
            not define or a value it does not accept, naming the capability and
            the offending key.
    """
    from ..core.turn_budget import TurnBudgetConfig

    declared = dict(config)
    absolute_max = declared.pop("absolute_max", None)
    budget = validate_declared(TurnBudgetConfig, _config_owner(_TURN_BUDGET), declared)
    return budget.build(absolute_max)


@register_capability(_ERROR_RECOVERY)
def _build_error_recovery(config: dict[str, Any]) -> Capability:
    """Build a :class:`ToolErrorRecovery` from YAML config.

    Goes through the same :class:`ToolErrorRecoveryConfig` translation as the
    ``error_recovery:`` shorthand on an agent entry, so both paths build the
    capability one way — including the fallback to the global tool registry,
    which lives there rather than here so YAML users do not plumb it through.
    ``tool_registry`` is a live object rather than part of the declared config,
    so it is read off the config and passed alongside.

    Raises:
        ValueError: When the config carries a key
            :class:`ToolErrorRecoveryConfig` does not define or a value it does
            not accept, naming the capability and the offending key.
    """
    from ..core.tool_error_recovery import ToolErrorRecoveryConfig

    declared = dict(config)
    tool_registry = declared.pop("tool_registry", None)
    recovery = validate_declared(ToolErrorRecoveryConfig, _config_owner(_ERROR_RECOVERY), declared)
    return recovery.build(tool_registry)


@register_capability("tool_tracer")
def _build_tool_tracer(config: dict[str, Any]) -> Capability:
    """Build a :class:`ToolTracer` from YAML config.

    YAML keys map straight to the constructor: ``truncate_args``,
    ``truncate_result``, ``include_timestamps``. ``sink`` is not configurable
    from YAML — it falls back to :func:`print`. Callers wiring a custom sink
    should attach the tracer in code via ``capabilities=[ToolTracer(...)]``.
    """
    from ..core.tool_tracer import ToolTracer

    return ToolTracer(**config)
