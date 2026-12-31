"""Chat functions for API endpoints.

Three flavours of chat, from simplest to most granular:

- ``chat()``            — non-streaming, returns a dict
- ``chat_with_hooks()`` — yields SSE-style dicts with tool-call notifications
- ``chat_streamed()``   — yields token-level deltas via ``Runner.run_streamed()``

All three handle session history, error handling, and return structured
events so your API layer stays thin.  They also apply the run-level SDK
settings the resolved agent needs — an agent whose tools carry tool-input
guardrails runs them ahead of any human-approval interruption, an agent whose
definition declares ``tool_output_trim`` has its bulky older tool outputs
shrunk before each model call, and an agent with a structured ``output_type``
recovers a final message whose payload is valid but wrapped in prose or a
code fence instead of failing the run.

All three also accept ``prompt_cache_key``, which pins the provider's
prompt-cache shard the turn routes to. Turns of one conversation reuse a cached
prompt prefix only when they share a key, and the SDK generates one only for an
official OpenAI client — so a consumer on Azure, or one grouping turns its own
way, names it here.

All three accept ``effort`` and ``verbosity`` too, for a turn where the user
picks how hard the model thinks or how long it answers. Each replaces only the
field it names: what the agent declared — its reasoning summary, retry policy,
timeout — stays in place.

A failure never reaches the caller as an exception, so each of the three
reports *why* it failed: the caught error is classified into a
``RunErrorKind`` and travels as ``error_kind`` beside the rendered message.
An API layer branches on that kind — retry a ``max_turns``, surface a
``model_refusal`` — instead of matching the message text. A guardrail tripwire
carries a ``guardrail`` entry too, naming the check that stopped the run and
listing every guardrail that finished; all three functions report the same set,
which openai-agents populates uniformly from 0.19.2 on.

``chat_streamed()`` also reports *where* a run failed, as ``failure_stage``
beside ``error_kind``. A timeout raised by a guardrail and one raised by the
model are the same exception, and only a streamed run records which it was.

``chat_streamed()`` accepts an ``input_queue`` as well, through which the user
adds to or corrects a turn that is still running.

Each function accepts either ``agent_name`` (resolved via the registry)
or a pre-built ``agent`` instance.  Use the latter when you need
features that ``create_agent_from_registry`` does not support, such as
structured output.

Usage:
    from sinan_agentic_core.services.chat import chat, chat_with_hooks, chat_streamed
    from sinan_agentic_core import AgentSession

    session = AgentSession(session_id="user-123")

    # Simple — agent resolved from registry
    result = await chat("Hello!", agent_name="my_agent", session=session)

    # Streaming tokens — pre-built agent
    async for event in chat_streamed("Hello!", agent=my_agent, session=session, context=ctx):
        print(event)
"""

import asyncio
import logging
from collections.abc import AsyncGenerator
from typing import Any

from agents import Agent, ItemHelpers, RunInputQueue, Runner, RunResultStreaming
from openai.types.responses import ResponseTextDeltaEvent

from ..core.code_interpreter import request_code_interpreter_outputs
from ..core.live_input import PartialOutput, settle_live_input
from ..core.model_settings import (
    ReasoningEffort,
    Verbosity,
    apply_prompt_cache_key,
    apply_run_model_settings,
)
from ..core.output_recovery import build_error_handlers
from ..core.reasoning import (
    reasoning_event,
    reasoning_stream_event,
    reasoning_summary_texts,
    run_reasoning_texts,
)
from ..core.run_config import build_run_config
from ..core.run_errors import run_error_payload, streamed_failure_stage
from ..core.stream_preview import tool_output_preview
from ..core.streamed_run import end_run_task, end_streamed_run
from ..core.tool_call_events import tool_call_name, tool_call_stream_events
from ..core.usage import aggregate_usage
from ..registry.agent_factory import create_agent_from_registry
from ..session import AgentSession
from ..utils.turn_budget_context import turn_budget_scope
from .hooks import StreamingRunHooks

logger = logging.getLogger(__name__)


def _resolve_agent(
    agent: Agent | None,
    agent_name: str | None,
    model_override: str | None = None,
    prompt_cache_key: str | None = None,
    effort: ReasoningEffort | None = None,
    verbosity: Verbosity | None = None,
) -> Agent:
    """Return a ready-to-run Agent, either pre-built or from the registry.

    A prompt cache key, the turn's effort and verbosity, and the request for a
    code interpreter's outputs are applied after the agent is resolved, so they
    reach a pre-built agent and a registry-resolved one on the same terms. The
    caller's own agent is never mutated — they land on a clone.

    Args:
        agent: Pre-built Agent instance (takes priority).
        agent_name: Registry name, used when *agent* is ``None``.
        model_override: Override model (only applies to registry lookup).
        prompt_cache_key: Prompt-cache shard this agent's model calls route to.
        effort: Reasoning effort for this turn, or None to keep the agent's own.
        verbosity: Answer length for this turn, or None to keep the agent's own.

    Returns:
        An ``Agent`` instance.

    Raises:
        ValueError: If neither *agent* nor *agent_name* is provided.
    """
    if agent is not None:
        resolved = agent
    elif agent_name is not None:
        resolved = create_agent_from_registry(agent_name, model_override)
    else:
        raise ValueError("Provide either 'agent' (pre-built) or 'agent_name' (registry lookup)")

    model_settings = request_code_interpreter_outputs(resolved.model_settings, resolved.tools)
    model_settings = apply_run_model_settings(model_settings, effort=effort, verbosity=verbosity)
    model_settings = apply_prompt_cache_key(model_settings, prompt_cache_key)
    if model_settings is resolved.model_settings:
        return resolved
    return resolved.clone(model_settings=model_settings)


async def chat(
    message: str,
    agent_name: str | None = None,
    session: AgentSession | None = None,
    context: Any = None,
    model_override: str | None = None,
    agent: Agent | None = None,
    prompt_cache_key: str | None = None,
    effort: ReasoningEffort | None = None,
    verbosity: Verbosity | None = None,
) -> dict[str, Any]:
    """Run a single chat turn (non-streaming).

    Args:
        message: User message text.
        agent_name: Name of a registered agent (ignored when *agent* is set).
        session: ``AgentSession`` that tracks conversation history.
        context: Optional context object passed to agent instructions and tools
            via ``RunContextWrapper``. Can be any dataclass or object.
        model_override: Use a different model than the agent definition.
        agent: Pre-built ``Agent`` instance. When provided, *agent_name* and
            *model_override* are ignored.
        prompt_cache_key: Prompt-cache shard this turn's model calls route to.
            Turns of one conversation reuse the provider's cached prompt prefix
            only when they share a key.
        effort: Reasoning effort for this turn, replacing the agent's own. Its
            other settings stay as declared.
        verbosity: Answer length for this turn, on the same terms as *effort*.

    Returns:
        ``{"success": True, "response": str, "session_id": str, "tools_called": list,
        "usage": dict, "reasoning": list[str]}`` or
        ``{"success": False, "error": str, "error_kind": str, "session_id": str}``
        on failure, where ``error_kind`` is a ``RunErrorKind`` value naming why
        the run failed. A guardrail tripwire adds a ``guardrail`` entry naming
        the check that rejected the run.

        ``reasoning`` carries what the model said about its own thinking, one
        entry per thought. It is empty unless the agent asked for it — a
        reasoning model declaring ``reasoning_summary`` in ``agents.yaml``, or
        carrying ``Reasoning(summary="auto")`` in its ``model_settings`` — and
        empty on a turn the model had nothing to say about, which is normal
        rather than a loss.
    """
    if session is None:
        raise ValueError("'session' is required")
    try:
        with turn_budget_scope(context):
            resolved = _resolve_agent(
                agent, agent_name, model_override, prompt_cache_key, effort, verbosity
            )

            await session.add_items([{"role": "user", "content": message}])
            history = await session.get_items()

            run_kwargs: dict[str, Any] = {"starting_agent": resolved, "input": history}
            if context is not None:
                run_kwargs["context"] = context

            run_config = build_run_config(resolved)
            if run_config is not None:
                run_kwargs["run_config"] = run_config

            error_handlers = build_error_handlers(resolved)
            if error_handlers is not None:
                run_kwargs["error_handlers"] = error_handlers

            result = await Runner.run(**run_kwargs)

        response = result.final_output

        await session.add_items([{"role": "assistant", "content": response}])

        return {
            "success": True,
            "response": response,
            "session_id": session.session_id,
            "tools_called": [],
            "usage": aggregate_usage(result),
            "reasoning": run_reasoning_texts(result),
        }
    except Exception as e:
        payload = run_error_payload(e)
        logger.error("Chat error (%s): %s", payload["error_kind"], e, exc_info=True)
        return {"success": False, **payload, "session_id": session.session_id}


async def chat_with_hooks(
    message: str,
    agent_name: str | None = None,
    session: AgentSession | None = None,
    context: Any = None,
    tool_friendly_names: dict[str, str] | None = None,
    model_override: str | None = None,
    agent: Agent | None = None,
    prompt_cache_key: str | None = None,
    effort: ReasoningEffort | None = None,
    verbosity: Verbosity | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Chat with real-time tool-call notifications via ``RunHooks``.

    Uses ``Runner.run()`` internally — the answer comes whole, at the end, but
    ``StreamingRunHooks`` pushes events to an ``asyncio.Queue`` so you can
    stream progress to the client while it executes.

    Args:
        message: User message text.
        agent_name: Name of a registered agent (ignored when *agent* is set).
        session: ``AgentSession`` for conversation history.
        context: Optional context object passed to agent instructions and tools.
        tool_friendly_names: Optional ``tool_name → display name`` mapping.
        model_override: Use a different model than the agent definition.
        agent: Pre-built ``Agent`` instance.
        prompt_cache_key: Prompt-cache shard this turn's model calls route to.
            Turns of one conversation reuse the provider's cached prompt prefix
            only when they share a key.
        effort: Reasoning effort for this turn, replacing the agent's own. Its
            other settings stay as declared.
        verbosity: Answer length for this turn, on the same terms as *effort*.

    Yields:
        Event dicts with an ``"event"`` key and a ``"data"`` dict::

            {"event": "thinking",   "data": {"message": "..."}}
            {"event": "tool_start", "data": {"tool": "...", ...}}
            {"event": "tool_end",   "data": {"tool": "...", ...}}
            {"event": "finalizing", "data": {"message": "..."}}
            {"event": "reasoning",  "data": {"summary": ["...", "..."]}}
            {"event": "answer",     "data": {"response": "...", "tools_called": [...]}}
            {"event": "error",      "data": {"error": "...", "error_kind": "..."}}

        ``error_kind`` is a ``RunErrorKind`` value naming why the run failed; a
        guardrail tripwire adds a ``guardrail`` entry naming the check that
        rejected the run.

        The run does not outlive its reader. Closing this generator early, or
        cancelling the task waiting on it, cancels the run and returns once it
        has ended: the agent makes no further model or tool call, and its answer
        is not added to *session*. An async tool call in progress is cancelled. A
        synchronous one, or one that ignores cancellation, finishes on its own
        and its result is dropped.

        The ``reasoning`` event carries what the model said about its own
        thinking, one entry per thought. Because this path runs the agent to
        completion rather than streaming its tokens, the whole summary arrives
        at once, just before the answer — ``chat_streamed()`` is the path that
        delivers it as it is written. It is skipped entirely when the agent did
        not ask for a summary, or on a turn the model had nothing to say about.

        The ``answer`` payload owns its ``tools_called`` list: it is copied out
        of the hooks accumulator rather than aliased to it, so the payload is a
        fixed record of this run — the same guarantee ``chat()`` already gives,
        which yields a list it owns.  Only the container is copied; the entries
        are plain tool names.
    """
    if session is None:
        raise ValueError("'session' is required")
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    hooks = StreamingRunHooks(queue, tool_friendly_names)

    try:
        yield {"event": "thinking", "data": {"message": "Analyzing your question..."}}

        # An unknown agent clears an earlier run's budget too, as in chat(). The run opens
        # a scope of its own: one held across a yield would reach the code reading this.
        with turn_budget_scope(context):
            resolved = _resolve_agent(
                agent, agent_name, model_override, prompt_cache_key, effort, verbosity
            )
        await session.add_items([{"role": "user", "content": message}])
        history = await session.get_items()

        # Run agent with hooks in the background
        async def _run() -> Any:
            run_kwargs: dict[str, Any] = {
                "starting_agent": resolved,
                "input": history,
                "hooks": hooks,
            }
            if context is not None:
                run_kwargs["context"] = context

            run_config = build_run_config(resolved)
            if run_config is not None:
                run_kwargs["run_config"] = run_config

            error_handlers = build_error_handlers(resolved)
            if error_handlers is not None:
                run_kwargs["error_handlers"] = error_handlers

            with turn_budget_scope(context):
                return await Runner.run(**run_kwargs)

        task = asyncio.create_task(_run())
        # The hooks have queued every event by the time the run ends, so None comes last.
        task.add_done_callback(lambda _: queue.put_nowait(None))

        try:
            # Forward hook events as they arrive. Not through asyncio.wait_for(), which
            # drops a cancellation that lands with an event on Python 3.10 and 3.11.
            while (event := await queue.get()) is not None:
                yield event

            yield {"event": "finalizing", "data": {"message": "Generating response..."}}

            result = await task
        finally:
            await end_run_task(task)
        response = result.final_output
        await session.add_items([{"role": "assistant", "content": response}])

        summary = run_reasoning_texts(result)
        if summary:
            yield reasoning_event(summary)

        yield {
            "event": "answer",
            "data": {
                "response": response,
                "tools_called": list(hooks.tools_called),
                "usage": aggregate_usage(result),
            },
        }
    except Exception as e:
        payload = run_error_payload(e)
        logger.error("Chat hooks error (%s): %s", payload["error_kind"], e, exc_info=True)
        yield {"event": "error", "data": payload}


async def chat_streamed(
    message: str,
    agent_name: str | None = None,
    session: AgentSession | None = None,
    context: Any = None,
    model_override: str | None = None,
    agent: Agent | None = None,
    prompt_cache_key: str | None = None,
    effort: ReasoningEffort | None = None,
    verbosity: Verbosity | None = None,
    input_queue: RunInputQueue | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Chat with token-level streaming via ``Runner.run_streamed()``.

    Yields events for every text delta, tool invocation, tool output,
    agent handoff, and the final answer.  This is the most granular
    streaming option — ideal for rendering responses character-by-character.

    Args:
        message: User message text.
        agent_name: Name of a registered agent (ignored when *agent* is set).
        session: ``AgentSession`` for conversation history.
        context: Optional context object passed to agent instructions and tools.
        model_override: Use a different model than the agent definition.
        agent: Pre-built ``Agent`` instance. When provided, *agent_name* and
            *model_override* are ignored.
        prompt_cache_key: Prompt-cache shard this turn's model calls route to.
            Turns of one conversation reuse the provider's cached prompt prefix
            only when they share a key.
        effort: Reasoning effort for this turn, replacing the agent's own. Its
            other settings stay as declared.
        verbosity: Answer length for this turn, on the same terms as *effort*.
        input_queue: Where the user's messages reach this turn while it is
            running. ``add_input()`` queues one for the next model call;
            ``steer()`` also interrupts the call in progress when that is safe.
            One queue serves one active run. It follows the run: an agent handed
            off to takes from it, a sub-agent called as a tool does not.

    Yields:
        Event dicts::

            {"event": "text_delta",      "data": {"delta": "..."}}
            {"event": "output_discarded", "data": {"text": "..."}}
            {"event": "reasoning_part_added", "data": {"index": 0}}
            {"event": "reasoning_delta", "data": {"delta": "...", "index": 0}}
            {"event": "reasoning_part_done",  "data": {"index": 0, "text": "..."}}
            {"event": "reasoning",       "data": {"summary": ["...", "..."]}}
            {"event": "tool_call",       "data": {"tool": "...", "message": "..."}}
            {"event": "tool_output",     "data": {"output": "..."}}
            {"event": "code_interpreter_image",
             "data": {"url": "...", "call_id": "...", "container_id": "..."}}
            {"event": "message_output",  "data": {"text": "..."}}
            {"event": "agent_updated",   "data": {"agent": "..."}}
            {"event": "answer",          "data": {"response": "...", "tools_called": [...]}}
            {"event": "error",
             "data": {"error": "...", "error_kind": "...", "failure_stage": "..."}}

        ``error_kind`` is a ``RunErrorKind`` value naming why the run failed; a
        guardrail tripwire adds a ``guardrail`` entry naming the check that
        rejected the run. ``failure_stage`` is a ``RunFailureStage`` value naming
        which part of the run raised — ``model``, ``input_guardrail`` or
        ``output_guardrail`` — and is left out when the error came from anywhere
        else, such as a tool, the session or an answer the run could not use.

        ``output_discarded`` says that a message sent through *input_queue*
        interrupted a response partway. ``text`` is what that response had
        streamed: remove it, along with any reasoning since the last
        ``reasoning`` event, because neither will be confirmed. A message taken
        after an answer starts another one, so ``message_output`` can close
        several answers in one turn; ``answer`` comes once and carries the last.
        The messages the run took and the answers they followed are added to
        *session*, whether or not the run then fails. A message it never took
        stays in the queue, for ``input_queue.take_pending_input()`` once the
        run has ended.

        The run does not outlive its reader, with or without a queue. Closing
        this generator early, or cancelling the task waiting on it, cancels the
        run and returns once it has ended: the agent makes no further model or
        tool call, and its answer is not added to *session*. An async tool call
        in progress is cancelled. A synchronous one, or one that ignores cancellation,
        finishes on its own and its result is dropped.

        The ``answer`` payload owns its ``tools_called`` list: it is copied out
        of the accumulator this run appends to rather than aliased to it, so the
        payload is a fixed record of this run — the same guarantee
        ``chat_with_hooks()`` gives.  Only the container is copied; the entries
        are plain tool names.

        A code interpreter step is reported under the tool name
        ``code_interpreter``, in its ``tool_call`` event and in ``answer``'s
        ``tools_called``. Its ``tool_call`` event also carries ``code`` — what
        the model ran, ``None`` when the provider sent none — and the
        ``call_id`` and ``container_id`` of the call. What the call produced
        follows it in order: each text log as a ``tool_output`` event, and each
        image as a ``code_interpreter_image`` event carrying the image's
        ``url`` and the ``call_id`` and ``container_id`` of the call that drew
        it. Fetching the image and placing it in the reply is the consuming
        app's choice.

        The reasoning events carry what the model says about its own thinking.
        They appear only when the agent asked for it — a reasoning model
        declaring ``reasoning_summary`` in ``agents.yaml``, or carrying
        ``Reasoning(summary="auto")`` in its ``model_settings`` — and a turn the
        model had nothing to say about yields none, which is normal rather than
        a dropped event. A summary arrives one thought per part: ``index`` names
        the part a delta belongs to, and the ``reasoning_part_added`` /
        ``reasoning_part_done`` pair brackets it, so a consumer rendering a step
        log knows where one thought ends and the next begins. The terminal
        ``reasoning`` event repeats every finished part — the same guarantee
        ``answer`` gives for the response text.
    """
    if session is None:
        raise ValueError("'session' is required")
    result: RunResultStreaming | None = None
    try:
        # An unknown agent clears an earlier run's budget too, as in chat().
        with turn_budget_scope(context):
            resolved = _resolve_agent(
                agent, agent_name, model_override, prompt_cache_key, effort, verbosity
            )
        await session.add_items([{"role": "user", "content": message}])
        history = await session.get_items()

        run_kwargs: dict[str, Any] = {"starting_agent": resolved, "input": history}
        if context is not None:
            run_kwargs["context"] = context

        run_config = build_run_config(resolved, input_queue=input_queue)
        if run_config is not None:
            run_kwargs["run_config"] = run_config

        error_handlers = build_error_handlers(resolved)
        if error_handlers is not None:
            run_kwargs["error_handlers"] = error_handlers

        # The run works in a task of its own, which inherits the scope, so the scope closes
        # before the first event: held across a yield, it would reach the code reading this.
        with turn_budget_scope(context):
            result = Runner.run_streamed(**run_kwargs)

        partial_output = PartialOutput()
        tools_called: list[str] = []

        try:
            async for event in result.stream_events():
                # Token-level text deltas, and the model's own account of its thinking
                if event.type == "raw_response_event":
                    discarded = partial_output.observe(event.data)
                    if discarded:
                        yield discarded
                    if isinstance(event.data, ResponseTextDeltaEvent):
                        yield {"event": "text_delta", "data": {"delta": event.data.delta}}
                    else:
                        reasoning = reasoning_stream_event(event.data)
                        if reasoning:
                            yield reasoning

                # Higher-level run-item events
                elif event.type == "run_item_stream_event":
                    item = event.item

                    if item.type == "tool_call_item":
                        tools_called.append(tool_call_name(item))
                        for tool_event in tool_call_stream_events(item):
                            yield tool_event
                    elif item.type == "tool_call_output_item":
                        yield {
                            "event": "tool_output",
                            "data": {"output": tool_output_preview(item.output)},
                        }
                    elif item.type == "message_output_item":
                        yield {
                            "event": "message_output",
                            "data": {"text": ItemHelpers.text_message_output(item)},
                        }
                    elif item.type == "reasoning_item":
                        summary = reasoning_summary_texts(item)
                        if summary:
                            yield reasoning_event(summary)

                # Agent handoff
                elif event.type == "agent_updated_stream_event":
                    yield {
                        "event": "agent_updated",
                        "data": {"agent": event.new_agent.name},
                    }
        finally:
            if input_queue is None:
                await end_streamed_run(result)
            else:
                await settle_live_input(result, session, resolved)

        # Final answer
        response = result.final_output
        await session.add_items([{"role": "assistant", "content": response}])

        yield {
            "event": "answer",
            "data": {
                "response": response,
                "tools_called": list(tools_called),
                "usage": aggregate_usage(result),
            },
        }
    except Exception as e:
        payload = run_error_payload(e, streamed_failure_stage(result))
        logger.error("Streaming error (%s): %s", payload["error_kind"], e, exc_info=True)
        yield {"event": "error", "data": payload}
