"""Tests that a retried model call leaves the committed session untouched.

A model retry re-issues the request that failed; it must not re-write the
conversation that request was built from. Before openai-agents 0.19.0 the
non-streamed retry rewound session items unconditionally, so a retry popped the
turn's prepared input — history already committed to a plain local session
included — and the run continued against a session missing earlier turns.

The shape the bug needs is what this framework wires:
``apply_declared_model_settings`` overlays a declared policy onto the
``ModelSettings`` every agent-building path assembles, and every run path passes a session into ``Runner.run``. The SDK
skips the rewind for a session without ``pop_item``, but both session objects
that reach a run here implement it — ``AgentSession`` and, on the recovery
branch, ``_CollectingSessionWrapper``. These tests drive the real SDK loop
against a model that fails once, so the retry is asserted where the two meet
rather than against a mocked ``Runner``.

The streamed path is not covered: its rewind only ever touched the server
conversation tracker, never the session.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from agents import Agent, ModelResponse, Runner, Usage
from agents.models.interface import Model

from sinan_agentic_core.core.base_runner import _CollectingSessionWrapper
from sinan_agentic_core.core.model_retry import ModelRetryConfig, RetryBackoffConfig
from sinan_agentic_core.core.model_settings import apply_declared_model_settings
from sinan_agentic_core.session.agent_session import AgentSession
from tests.conftest import make_connection_error
from tests.core.conftest import assistant_message

# A turn committed to the session before the run under test. This is what an
# unconditional rewind pops, and it is not part of the failed request.
COMMITTED_INPUT = "the turn already in the session"

USER_INPUT = "the turn that fails once"

SECOND_USER_INPUT = "the next turn, which also fails once"

RECOVERED_OUTPUT = "the answer the second attempt produces"

USER_ROLE = "user"


class FailsOnceModel(Model):
    """A model whose first request fails on the transport, and whose second answers.

    ``APIConnectionError`` is what the ``network_error`` trigger matches, so the
    declared policy schedules exactly one retry and the run completes.
    """

    def __init__(self) -> None:
        self.attempts = 0

    async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
        """Fail the first attempt, answer every later one."""
        self.attempts += 1
        if self.attempts == 1:
            raise make_connection_error()
        return ModelResponse(
            output=[assistant_message(RECOVERED_OUTPUT, message_id="msg_recovered")],
            usage=Usage(),
            response_id="resp_recovered",
        )

    async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        """Unused — the streamed retry never rewound session items."""
        raise NotImplementedError


def _retrying_agent(model: Model) -> Agent[Any]:
    """An agent on the declared retry path, with the backoff wait taken out.

    The triggers and attempt budget are the declared defaults — the policy an
    ``agents.yaml`` entry gets from a bare ``model_retry:``. Only the delay
    schedule is overridden, so the retry is immediate instead of waiting out the
    SDK's default backoff.
    """
    retry = ModelRetryConfig(
        backoff=RetryBackoffConfig(initial_delay=0.0, max_delay=0.0, jitter=False)
    )
    return Agent(
        name="retrying",
        instructions="answer",
        model=model,
        model_settings=apply_declared_model_settings(model_retry=retry),
    )


def _contents(items: list[Any]) -> list[str]:
    """The content of every item in *items*, in session order."""
    return [item["content"] for item in items]


async def _session_with_committed_turn(session_id: str) -> AgentSession:
    """A session already holding one committed turn before the run starts."""
    session = AgentSession(session_id=session_id)
    await session.add_items([{"role": USER_ROLE, "content": COMMITTED_INPUT}])
    return session


class TestNonStreamedRetry:
    """``Runner.run`` — the path ``_execute_basic`` and ``run_agent`` take."""

    async def test_the_retry_happens(self) -> None:
        """Without this the retention assertions below would hold vacuously."""
        session = await _session_with_committed_turn("retry-taken")
        model = FailsOnceModel()

        result = await Runner.run(_retrying_agent(model), USER_INPUT, session=session)

        assert model.attempts == 2
        assert result.final_output == RECOVERED_OUTPUT

    async def test_a_retry_keeps_the_already_committed_turn(self) -> None:
        session = await _session_with_committed_turn("committed-retained")
        model = FailsOnceModel()

        await Runner.run(_retrying_agent(model), USER_INPUT, session=session)

        assert _contents(await session.get_items()) == [
            COMMITTED_INPUT,
            USER_INPUT,
            RECOVERED_OUTPUT,
        ]

    async def test_a_second_retried_turn_keeps_every_earlier_turn(self) -> None:
        """A rewind cuts deeper the longer the conversation behind the retry is.

        The first turn leaves three items in the session, so the second turn's
        retry sits on accumulated history rather than on one committed turn.
        That is the state an unconditional rewind takes the most out of.
        """
        session = await _session_with_committed_turn("two-retried-turns")
        first, second = FailsOnceModel(), FailsOnceModel()

        await Runner.run(_retrying_agent(first), USER_INPUT, session=session)
        await Runner.run(_retrying_agent(second), SECOND_USER_INPUT, session=session)

        assert (first.attempts, second.attempts) == (2, 2)

        assert _contents(await session.get_items()) == [
            COMMITTED_INPUT,
            USER_INPUT,
            RECOVERED_OUTPUT,
            SECOND_USER_INPUT,
            RECOVERED_OUTPUT,
        ]


class TestFallbackSessionWrapper:
    """The recovery branch runs against ``_CollectingSessionWrapper``, not the session.

    The wrapper forwards ``pop_item``, so the SDK's "no ``pop_item``, no rewind"
    guard does not spare it — the session behind it is reachable by a rewind.
    """

    async def test_a_retry_keeps_the_already_committed_turn(self) -> None:
        session = await _session_with_committed_turn("committed-retained-fallback")
        collecting = _CollectingSessionWrapper(session)
        model = FailsOnceModel()

        await Runner.run(_retrying_agent(model), USER_INPUT, session=collecting)

        assert model.attempts == 2
        assert _contents(await session.get_items()) == [
            COMMITTED_INPUT,
            USER_INPUT,
            RECOVERED_OUTPUT,
        ]
