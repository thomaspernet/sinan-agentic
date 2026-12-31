"""Accessors for the active turn budget carried on the run context.

The runner carries the active ``TurnBudget`` on the run context so that
instruction builders and the ``request_extension`` tool can locate it without
knowing the storage detail. Every write and read goes through this module, so
where a budget is stored is known here and nowhere else.

A budget belongs to one run, while a context can serve several. The runner,
``chat()``, ``chat_with_hooks()`` and ``chat_streamed()`` open a
:func:`turn_budget_scope` for each run they start, and inside it these accessors
answer for that run alone. A sub-agent wrapped as a tool, by the runner or by
``create_agent_from_registry()``, is called inside a
:func:`sub_agent_turn_budget_scope`, which does the same for it. The runner also
builds it inside one, because that is when it writes the instructions.
As a result:

- A run following another on the same context starts with no budget.
- A run started from a tool of another run, or a sub-agent called as a tool,
  neither shows that run's budget nor takes it away, even when several overlap.

The same scopes tell a capability that tracks something else about its run when
a sub-agent is at work instead (see :func:`is_sub_agent_at_work`). They also tell
the filter that delivers a run's capabilities when it serves a sub-agent of that
run (see :func:`is_steered_by_its_parent`), and which of the calls of one
sub-agent it serves (see :func:`run_in_progress`).

The context itself holds the budget of the outermost run, which is what stays
readable once that run has ended.

The functions operate on the raw (unwrapped) run context. Callers holding a
``RunContextWrapper`` unwrap it first (see ``utils.tool_helpers.unwrap_context``).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..core.turn_budget import TurnBudget

_TURN_BUDGET_ATTR = "turn_budget"


# Compared by identity: two runs are never the same one, however alike they look.
@dataclass(eq=False)
class _RunScope:
    """The budget of one run in progress, and the run it was started from.

    ``nested`` is True when a run further out works on the same context, so the
    budget the context holds is not this run's. ``sub_agent`` is True for the run
    of a sub-agent called as a tool, which may work on its parent's run config.
    """

    context: Any
    outer: _RunScope | None
    nested: bool
    budget: TurnBudget | None = None
    sub_agent: bool = False


# A context variable rather than a field on the run context: the SDK runs each
# tool call in its own task or thread, which inherits the scope of the run that
# called it, so runs nested in parallel tool calls never see one another's.
_current_scope: ContextVar[_RunScope | None] = ContextVar("turn_budget_scope", default=None)


def _scope_on(context: Any) -> _RunScope | None:
    """Return the innermost run in progress on *context* that the caller is part of."""
    scope = _current_scope.get()
    while scope is not None and scope.context is not context:
        scope = scope.outer
    return scope


@contextmanager
def _entered(scope: _RunScope) -> Iterator[None]:
    """Make *scope* the innermost run in progress inside the block."""
    token = _current_scope.set(scope)
    try:
        yield
    finally:
        _current_scope.reset(token)


@contextmanager
def turn_budget_scope(context: Any) -> Iterator[None]:
    """Give the run started inside the block a turn budget of its own, unset at first.

    Never hold it open across a ``yield`` of an async generator: it would apply to the
    code reading the generator, and could not be closed from another task.

    An outermost run also takes the budget an earlier one left off the context.
    The context is written only when it holds one, so a context that accepts no
    attribute (``None``, a plain dict) can still serve runs without a budget.
    """
    nested = _scope_on(context) is not None
    if not nested and get_turn_budget(context) is not None:
        setattr(context, _TURN_BUDGET_ATTR, None)

    with _entered(_RunScope(context, outer=_current_scope.get(), nested=nested)):
        yield


@contextmanager
def sub_agent_turn_budget_scope(context: Any, budget: TurnBudget | None) -> Iterator[None]:
    """Give the sub-agent built or called inside the block *budget*, or none.

    A sub-agent always works for a parent, even one the application builds or
    runs itself, for which no scope is open. So this never clears or replaces
    the budget the context holds, as an outermost :func:`turn_budget_scope` does.
    """
    scope = _RunScope(
        context, outer=_current_scope.get(), nested=True, budget=budget, sub_agent=True
    )
    with _entered(scope):
        yield


def run_in_progress(context: Any) -> object | None:
    """Return what identifies the run the caller is part of on *context*, or None.

    Each call of a sub-agent is a run of its own, so two calls that share a budget
    and a run config still answer differently, even in parallel. None means no scope
    is open, as when an application runs an agent itself. Key what you remember about
    a run on it weakly, so that it goes with the run.
    """
    return _scope_on(context)


def is_sub_agent_at_work(context: Any) -> bool:
    """Whether the caller is part of a sub-agent called as a tool on *context*.

    A sub-agent without a run config runs on its parent's, whose steering would
    otherwise report the parent's run to it. A run that a tool of the sub-agent
    starts is not the sub-agent's, so the answer is False inside it.
    """
    scope = _scope_on(context)
    return scope is not None and scope.sub_agent


def is_hidden_from_sub_agent(context: Any, budget: TurnBudget) -> bool:
    """Whether a sub-agent is at work on *context* and *budget* is not its own."""
    return is_sub_agent_at_work(context) and get_turn_budget(context) is not budget


def is_steered_by_its_parent(context: Any, capabilities: Iterable[object]) -> bool:
    """Whether a sub-agent is at work on *context* and *capabilities* are its parent's.

    A budget of its own is the one capability a sub-agent is steered with, so
    *capabilities* without it came with the run config of its parent.
    """
    budget = get_turn_budget(context)
    return is_sub_agent_at_work(context) and all(cap is not budget for cap in capabilities)


def set_turn_budget(context: Any, budget: TurnBudget) -> None:
    """Carry the active turn budget on the run context.

    The value lasts until the next run starts on this context: ``execute()``,
    ``run_agent()``, ``chat()``, ``chat_with_hooks()`` and ``chat_streamed()`` all
    clear it, whoever set it. To give a run a budget, pass
    ``execute(turn_budget=...)`` or declare it in ``AgentDefinition.capabilities``
    rather than setting it here beforehand.

    Called during a run, it replaces that run's budget only.
    """
    scope = _scope_on(context)
    if scope is not None:
        scope.budget = budget
        if scope.nested:
            return
    setattr(context, _TURN_BUDGET_ATTR, budget)


def get_turn_budget(context: Any) -> TurnBudget | None:
    """Return the active turn budget carried on the run context, or None.

    During a run this is the run's own budget. Otherwise it is the budget of the
    last run on this context, which stays readable until the next one starts.
    """
    scope = _scope_on(context)
    if scope is not None:
        return scope.budget
    return getattr(context, _TURN_BUDGET_ATTR, None)
