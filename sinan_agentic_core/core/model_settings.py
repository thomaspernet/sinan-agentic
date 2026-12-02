"""Overlays onto the ``ModelSettings`` an agent carries into its run.

Several things an agent *declares* land on the SDK's ``ModelSettings`` rather
than on a run argument: ``model_retry:``, an opt-in retry policy;
``model_timeout:``, a bound in seconds on each model-call attempt; and
``effort:``, ``verbosity:`` and ``reasoning_summary:``, how hard the model
thinks, how long it answers and whether it narrates its thinking. Riding on the
agent's settings is what makes them reach every execution path — ``execute()``
in all three modes, ``run_agent()``, handoffs, and ``as_tool()`` sub-agents —
without a per-run kwarg.

They are separate declarations because they answer separate questions. A timeout
bounds how long one attempt may hang; a retry policy decides whether to pay for
another one. Declaring retries without a timeout multiplies an unbounded wait
instead of capping it, and a consumer may well want the bound without the extra
billed requests — so neither key implies the other.

They share one overlay because they land on the same object. A second
``apply_*`` function would mean every agent-building path had to remember to
call both, and a path that forgot one would still build a working agent.

A caller may still change effort or verbosity for one run without restating the
rest. That overlay is separate because it is not a declaration: it is the last
and most specific layer, applied on top of whatever the agent declared and the
application supplied.

Each overlay merges field by field, ``reasoning`` included: an application that
supplies its own ``Reasoning(effort=...)`` keeps the declared reasoning summary,
and a per-run effort keeps it too. The SDK's own ``ModelSettings.resolve()``
replaces ``reasoning`` whole, so the merge here goes one level deeper.

A prompt cache key gets its own overlay because it is not declared: a caller
names the cache shard per run, and the same agent may legitimately run under
different keys. It lands on the same object because ``extra_args`` is what the
SDK forwards to the provider.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

from agents import ModelSettings
from openai.types.shared import Reasoning, ReasoningEffort

from .model_retry import ModelRetryConfig, build_model_retry_settings

# How long the model's answer is — the values ``ModelSettings.verbosity`` accepts.
Verbosity = Literal["low", "medium", "high"]

# Whether, and how fully, the model narrates its thinking — the values
# ``Reasoning.summary`` accepts. The reasoning stream events depend on it.
ReasoningSummary = Literal["auto", "concise", "detailed"]

# ``ReasoningEffort`` is re-exported as the effort vocabulary, so a declaration
# accepts exactly the levels the installed ``openai`` client can send.
__all__ = [
    "PROMPT_CACHE_KEY_FIELD",
    "ReasoningEffort",
    "ReasoningSummary",
    "Verbosity",
    "apply_declared_model_settings",
    "apply_prompt_cache_key",
    "apply_run_model_settings",
]

# The provider parameter that pins which prompt-cache shard a request routes to.
# Named here rather than imported: the SDK keeps its own copy inside
# ``agents.run_internal``, which is not public API, and the supported floor
# (``openai-agents`` 0.21.1) has no prompt-cache resolver at all.
PROMPT_CACHE_KEY_FIELD = "prompt_cache_key"


def apply_declared_model_settings(
    model_settings: ModelSettings | None = None,
    *,
    model_retry: ModelRetryConfig | None = None,
    model_timeout: float | None = None,
    effort: ReasoningEffort | None = None,
    verbosity: Verbosity | None = None,
    reasoning_summary: ReasoningSummary | None = None,
) -> ModelSettings | None:
    """Overlay an agent's declared model settings onto its settings.

    Both agent-building paths call this where they assemble ``ModelSettings`` —
    ``BaseAgentRunner.create_agent()`` and ``create_agent_from_registry()`` — so
    a declaration reaches the SDK the same way whichever path built the agent.

    Args:
        model_settings: Settings already computed for the agent, if any. They
            win over every declaration, field by field.
        model_retry: The agent's declared retry policy, or None when it opts out.
        model_timeout: Seconds each model-call attempt may take, or None when the
            agent declares no bound. Must be greater than zero; the SDK rejects
            anything else.
        effort: How hard the model reasons, or None when the agent declares none.
        verbosity: How long the model's answer is, or None when undeclared.
        reasoning_summary: Whether the model narrates its thinking, or None when
            undeclared.

    Returns:
        Settings carrying every declaration, *model_settings* untouched when
        there is none, or None when there is neither. Callers omit the
        ``model_settings=`` kwarg on None so the SDK default applies.
    """
    if all(
        value is None
        for value in (model_retry, model_timeout, effort, verbosity, reasoning_summary)
    ):
        return model_settings

    declared = ModelSettings(
        retry=build_model_retry_settings(model_retry),
        timeout=model_timeout,
        reasoning=_reasoning(effort, reasoning_summary),
        verbosity=verbosity,
    )
    # The settings in hand go on top of the declared ones, so a caller that sets
    # its own value still wins field-by-field while every other declared field
    # stays as declared.
    return _overlay(declared, model_settings)


def apply_run_model_settings(
    model_settings: ModelSettings | None,
    *,
    effort: ReasoningEffort | None = None,
    verbosity: Verbosity | None = None,
) -> ModelSettings | None:
    """Overlay one run's effort and verbosity on top of an agent's settings.

    The most specific layer: it wins over what the agent declared and what the
    application supplied, and changes only the fields it names — the declared
    reasoning summary, retry policy and timeout stay in place.

    Args:
        model_settings: Settings the agent already carries, if any.
        effort: How hard the model reasons on this run, or None to keep the
            agent's own.
        verbosity: How long the model answers on this run, or None to keep the
            agent's own.

    Returns:
        Settings carrying the run's choices, or *model_settings* untouched when
        the run names neither.
    """
    if effort is None and verbosity is None:
        return model_settings

    chosen = ModelSettings(reasoning=_reasoning(effort, None), verbosity=verbosity)
    return _overlay(model_settings or ModelSettings(), chosen)


def _reasoning(
    effort: ReasoningEffort | None, summary: ReasoningSummary | None
) -> Reasoning | None:
    """The ``Reasoning`` block for *effort* and *summary*, or None when neither is set."""
    if effort is None and summary is None:
        return None
    return Reasoning(effort=effort, summary=summary)


def _overlay(base: ModelSettings, override: ModelSettings | None) -> ModelSettings:
    """Put *override*'s non-None fields on top of *base*, ``reasoning`` field by field.

    ``ModelSettings.resolve()`` treats ``reasoning`` as one value, so an override
    naming only an effort would drop the summary *base* carries. The two
    ``Reasoning`` blocks are merged the same way ``resolve()`` merges the rest —
    every non-None field of the override wins.
    """
    if override is None:
        return base
    resolved = base.resolve(override)
    if base.reasoning is None or override.reasoning is None:
        return resolved
    merged = base.reasoning.model_copy(update=override.reasoning.model_dump(exclude_none=True))
    return replace(resolved, reasoning=merged)


def apply_prompt_cache_key(
    model_settings: ModelSettings | None,
    prompt_cache_key: str | None,
) -> ModelSettings | None:
    """Overlay a caller's prompt cache key onto the settings a run will use.

    OpenAI prompt caching is prefix-based, and the provider shards its cache by
    key: sibling calls that share a leading span reuse it only when they route to
    the same shard. The SDK generates a key of its own from the conversation,
    session, or group id, but only for an official OpenAI client — an Azure
    deployment gets none — so a caller that wants sibling calls to share a shard
    names the key itself.

    A key already present in ``extra_args`` or ``extra_body`` is left untouched
    and *prompt_cache_key* is dropped: those are the two places the SDK reads a
    caller-supplied key from, and writing a second one would send two conflicting
    values for the same provider parameter.

    Args:
        model_settings: Settings already computed for the agent, if any.
        prompt_cache_key: The cache shard this run should route to, or None when
            the caller names none.

    Returns:
        Settings carrying the key, or *model_settings* untouched when there is no
        key to add or one is already set.
    """
    if prompt_cache_key is None:
        return model_settings

    settings = model_settings if model_settings is not None else ModelSettings()
    if _has_prompt_cache_key(settings.extra_args) or _has_prompt_cache_key(settings.extra_body):
        return model_settings

    extra_args = dict(settings.extra_args or {})
    extra_args[PROMPT_CACHE_KEY_FIELD] = prompt_cache_key
    return replace(settings, extra_args=extra_args)


def _has_prompt_cache_key(mapping: object) -> bool:
    """Whether *mapping* is a mapping that already names a prompt cache key."""
    return isinstance(mapping, dict) and PROMPT_CACHE_KEY_FIELD in mapping
