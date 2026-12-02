"""OpenAI's code interpreter, as a run sees it and as a stream reports it.

Code interpreter is a hosted tool: the model's code runs inside OpenAI's own
container, so the call never passes through a function tool Sinan could watch.
What happened comes back on the call item itself — the code the model ran, the
container it ran in, and its outputs: text logs, and the images the code drew.

Two things follow from that, and both live here.

The outputs are only on the item when the request asks for them. The Responses
API leaves them off unless ``include`` names
:data:`CODE_INTERPRETER_OUTPUTS_INCLUDE`, and the SDK does not add it, so an
agent carrying the tool runs with :func:`request_code_interpreter_outputs`
applied — whichever way the tool was attached.

The call carries no ``name``, so a stream that read the step's name off it would
report ``unknown``. The stream reports it under
:data:`CODE_INTERPRETER_TOOL_NAME`, with what
:func:`code_interpreter_call_details` reads off it — the code it ran — and
:func:`code_interpreter_output_events` turns each output into an event: logs
into the ``tool_output`` every tool reports through, and each image into its
own :data:`CODE_INTERPRETER_IMAGE_EVENT` carrying the URL and the call it
belongs to. Fetching and placing the image is the consuming app's choice.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from agents import CodeInterpreterTool, ModelSettings
from openai.types.responses import ResponseCodeInterpreterToolCall
from openai.types.responses.response_code_interpreter_tool_call import OutputLogs

from .stream_preview import tool_output_preview

__all__ = [
    "CODE_INTERPRETER_IMAGE_EVENT",
    "CODE_INTERPRETER_OUTPUTS_INCLUDE",
    "CODE_INTERPRETER_TOOL_NAME",
    "code_interpreter_call_details",
    "code_interpreter_output_events",
    "request_code_interpreter_outputs",
]

# The name a code interpreter step is reported under — on its ``tool_call``
# event and in the ``answer`` event's ``tools_called`` — the same name the SDK
# gives the tool and records it under.
CODE_INTERPRETER_TOOL_NAME = "code_interpreter"

# The stream event one image a code interpreter call produced travels as.
CODE_INTERPRETER_IMAGE_EVENT = "code_interpreter_image"

# The Responses API ``include`` value that puts a call's logs and images on it.
CODE_INTERPRETER_OUTPUTS_INCLUDE = "code_interpreter_call.outputs"


def request_code_interpreter_outputs(
    model_settings: ModelSettings | None,
    tools: Sequence[object],
) -> ModelSettings | None:
    """Ask for a code interpreter call's outputs when *tools* carry the tool.

    Args:
        model_settings: Settings the agent already carries, if any.
        tools: The agent's tools, however they were attached.

    Returns:
        Settings whose ``response_include`` names
        :data:`CODE_INTERPRETER_OUTPUTS_INCLUDE` beside whatever it already
        named, or *model_settings* untouched when the agent has no code
        interpreter or already asks for its outputs.
    """
    if not any(isinstance(tool, CodeInterpreterTool) for tool in tools):
        return model_settings

    settings = model_settings if model_settings is not None else ModelSettings()
    included = list(settings.response_include or [])
    if CODE_INTERPRETER_OUTPUTS_INCLUDE in included:
        return model_settings
    return replace(settings, response_include=[*included, CODE_INTERPRETER_OUTPUTS_INCLUDE])


def code_interpreter_call_details(call: ResponseCodeInterpreterToolCall) -> dict[str, Any]:
    """What a code interpreter step's ``tool_call`` event carries beside its name.

    The code the model ran (``None`` when the provider sent none), and the
    ``call_id`` and ``container_id`` every image event of the call repeats, so a
    consumer can place an image under the step that drew it.
    """
    return {"call_id": call.id, "container_id": call.container_id, "code": call.code}


def code_interpreter_output_events(call: ResponseCodeInterpreterToolCall) -> list[dict[str, Any]]:
    """The events a finished code interpreter call's outputs report, in order.

    Logs travel as the ``tool_output`` preview every tool reports through — an
    empty log says nothing and is skipped. Each image travels as a
    :data:`CODE_INTERPRETER_IMAGE_EVENT` carrying its URL and the call it
    belongs to.

    Args:
        call: The code interpreter call item the model response carried.

    Returns:
        One event per output worth reporting, in the order the call produced them.
    """
    events: list[dict[str, Any]] = []
    for output in call.outputs or []:
        if isinstance(output, OutputLogs):
            if output.logs:
                events.append(
                    {"event": "tool_output", "data": {"output": tool_output_preview(output.logs)}}
                )
            continue
        events.append(
            {
                "event": CODE_INTERPRETER_IMAGE_EVENT,
                "data": {
                    "url": output.url,
                    "call_id": call.id,
                    "container_id": call.container_id,
                },
            }
        )
    return events
