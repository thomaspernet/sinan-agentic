"""The tool-input example an editor shows for ``register_guardrail`` works when copied.

The input example of the same docstring is run in ``tests/core/test_input_guardrail_format.py``.
"""

import pytest
from agents import Agent, function_tool

from sinan_agentic_core.registry.guardrail_registry import (
    GuardrailCategory,
    GuardrailRegistry,
    attach_tool_input_guardrails,
    get_guardrail_registry,
    register_guardrail,
)
from tests.conftest import docstring_example
from tests.examples.conftest import isolate_registries, run_tool_call

GUARDRAIL_NAME = "block_destructive_cypher"

# The line of prose that introduces the example.
LEAD_IN = "never reaches the tool or a human approver:"

ROWS = "3 rows"
REJECTION = "Destructive Cypher is not allowed. Use a read-only MATCH query."


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> GuardrailRegistry:
    """What the example registers, executed on its own exactly as it is published."""
    isolate_registries(monkeypatch)
    exec(docstring_example(register_guardrail, LEAD_IN), {})
    return get_guardrail_registry()


def test_it_registers_a_tool_input_guardrail(registry: GuardrailRegistry) -> None:
    assert registry.list_names() == [GUARDRAIL_NAME]
    assert registry.has_category([GUARDRAIL_NAME], GuardrailCategory.TOOL_INPUT)


@pytest.mark.parametrize(
    ("query", "times_run", "answer"),
    [
        pytest.param("MATCH (n) RETURN n", 1, ROWS, id="read"),
        pytest.param("MATCH (n) DELETE n", 0, REJECTION, id="delete"),
    ],
)
async def test_only_a_read_reaches_the_tool(
    registry: GuardrailRegistry, query: str, times_run: int, answer: str
) -> None:
    executed: list[str] = []

    @function_tool
    def run_cypher(query: str) -> str:
        executed.append(query)
        return ROWS

    guardrails = registry.resolve([GUARDRAIL_NAME]).tool_input_guardrails
    agent = Agent(name="graph", tools=attach_tool_input_guardrails([run_cypher], guardrails))

    assert await run_tool_call(agent, run_cypher.name, {"query": query}) == answer
    assert len(executed) == times_run
