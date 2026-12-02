"""Stream events for one tool call the model made.

Both streaming paths — ``BaseAgentRunner._execute_streamed`` and
``services.chat.chat_streamed`` — turn each ``tool_call_item`` into events
through :func:`tool_call_stream_events`, and record the step under
:func:`tool_call_name`, so the two paths name a step and shape its events the
same way rather than each deciding for itself.

A function tool's call carries the tool's name. A code interpreter call carries
none, and reports what it ran and produced on the call itself — see
:mod:`.code_interpreter` — so it is named and reported from there.
"""

from __future__ import annotations

from typing import Any

from openai.types.responses import ResponseCodeInterpreterToolCall

from .code_interpreter import (
    CODE_INTERPRETER_TOOL_NAME,
    code_interpreter_call_details,
    code_interpreter_output_events,
)

__all__ = [
    "UNKNOWN_TOOL_NAME",
    "tool_call_name",
    "tool_call_stream_events",
]

# The name a tool call is reported under when nothing on it says which tool ran.
UNKNOWN_TOOL_NAME = "unknown"


def tool_call_name(item: Any) -> str:
    """The name a ``tool_call_item`` is reported and recorded under."""
    raw = getattr(item, "raw_item", None)
    if isinstance(raw, ResponseCodeInterpreterToolCall):
        return CODE_INTERPRETER_TOOL_NAME
    name: str = getattr(item, "name", None) or getattr(raw, "name", None) or UNKNOWN_TOOL_NAME
    return name


def tool_call_stream_events(item: Any) -> list[dict[str, Any]]:
    """The stream events one ``tool_call_item`` reports, the ``tool_call`` event first.

    Every call yields a ``tool_call`` event naming the tool with a readable
    progress line. A code interpreter call's event also carries the code it ran
    and the identifiers of the call, and is followed by one event per output it
    produced.

    Args:
        item: The SDK's ``tool_call_item`` off a ``run_item_stream_event``.

    Returns:
        The events, in the order they are delivered.
    """
    name = tool_call_name(item)
    data: dict[str, Any] = {"tool": name, "message": f"Calling {name.replace('_', ' ')}..."}
    raw = getattr(item, "raw_item", None)
    if not isinstance(raw, ResponseCodeInterpreterToolCall):
        return [{"event": "tool_call", "data": data}]
    data.update(code_interpreter_call_details(raw))
    return [{"event": "tool_call", "data": data}, *code_interpreter_output_events(raw)]
