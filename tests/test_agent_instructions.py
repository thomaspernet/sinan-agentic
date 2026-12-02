"""Tests for the one resolution of an agent's instructions against its definition."""

from typing import Any

from agents import Agent, RunContextWrapper

from sinan_agentic_core.registry.agent_instructions import (
    bind_instructions,
    resolve_instructions,
)
from sinan_agentic_core.registry.agent_registry import AgentDefinition


def _definition(instructions: Any) -> AgentDefinition:
    return AgentDefinition(name="writer", description="Writes records", instructions=instructions)


class TestResolveInstructions:
    async def test_static_text_passes_through(self) -> None:
        agent_def = _definition("static instructions")

        assert await resolve_instructions(agent_def, RunContextWrapper(None)) == (
            "static instructions"
        )

    async def test_callable_receives_the_context_and_the_definition(self) -> None:
        calls: list[tuple[Any, Any]] = []

        def build(ctx: Any, agent_def: Any) -> str:
            calls.append((ctx, agent_def))
            return "dynamic"

        agent_def = _definition(build)
        ctx_wrapper: RunContextWrapper[Any] = RunContextWrapper(None)

        assert await resolve_instructions(agent_def, ctx_wrapper) == "dynamic"
        assert calls == [(ctx_wrapper, agent_def)]

    async def test_async_callable_is_awaited(self) -> None:
        async def build(ctx: Any, agent_def: Any) -> str:
            return "awaited"

        assert await resolve_instructions(_definition(build), RunContextWrapper(None)) == "awaited"

    async def test_async_callable_object_is_awaited(self) -> None:
        # A builder object with an async __call__ is the shape that used to
        # stringify a coroutine into the system prompt.
        class AsyncBuilder:
            async def __call__(self, ctx: Any, agent_def: Any) -> str:
                return "from async object"

        result = await resolve_instructions(_definition(AsyncBuilder()), RunContextWrapper(None))

        assert result == "from async object"

    async def test_sync_callable_object_is_called(self) -> None:
        class SyncBuilder:
            def __call__(self, ctx: Any, agent_def: Any) -> str:
                return "from sync object"

        result = await resolve_instructions(_definition(SyncBuilder()), RunContextWrapper(None))

        assert result == "from sync object"

    async def test_callable_is_called_once(self) -> None:
        calls: list[Any] = []

        async def build(ctx: Any, agent_def: Any) -> str:
            calls.append(ctx)
            return "once"

        ctx_wrapper: RunContextWrapper[Any] = RunContextWrapper(None)
        await resolve_instructions(_definition(build), ctx_wrapper)

        assert calls == [ctx_wrapper]


class TestBindInstructions:
    def test_static_text_is_handed_to_the_agent_as_is(self) -> None:
        assert bind_instructions(_definition("You write.")) == "You write."

    async def test_bound_callable_resolves_against_the_definition_not_the_sdk_agent(
        self,
    ) -> None:
        received: list[Any] = []

        def build(ctx: Any, agent_def: Any) -> str:
            received.append(agent_def)
            return f"{agent_def.name} instructions"

        agent_def = _definition(build)
        agent = Agent(name="writer", instructions=bind_instructions(agent_def))

        prompt = await agent.get_system_prompt(RunContextWrapper(None))

        assert prompt == "writer instructions"
        assert received == [agent_def]

    async def test_bound_async_callable_is_awaited(self) -> None:
        async def build(ctx: Any, agent_def: Any) -> str:
            return "awaited"

        agent = Agent(name="writer", instructions=bind_instructions(_definition(build)))

        assert await agent.get_system_prompt(RunContextWrapper(None)) == "awaited"
