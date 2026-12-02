"""Tests for the hosted-tool settings ``agents.yaml`` declares and the SDK tools they build."""

from unittest.mock import Mock

import pytest
from agents import CodeInterpreterTool
from pydantic import ValidationError

from sinan_agentic_core.registry.hosted_tools import (
    HOSTED_TOOL_SETTINGS,
    CodeInterpreterNetworkPolicy,
    CodeInterpreterSettings,
    resolve_hosted_tools,
)


class TestCodeInterpreterSettingsBuild:
    def test_no_settings_builds_an_automatically_created_container(self) -> None:
        tool = CodeInterpreterSettings().build()

        assert isinstance(tool, CodeInterpreterTool)
        assert tool.tool_config == {"type": "code_interpreter", "container": {"type": "auto"}}

    def test_auto_container_options_reach_the_container(self) -> None:
        tool = CodeInterpreterSettings(
            file_ids=("file-a", "file-b"),
            memory_limit="4g",
            network_policy=CodeInterpreterNetworkPolicy(
                type="allowlist", allowed_domains=("pypi.org",)
            ),
        ).build()

        assert tool.tool_config["container"] == {
            "type": "auto",
            "file_ids": ["file-a", "file-b"],
            "memory_limit": "4g",
            "network_policy": {"type": "allowlist", "allowed_domains": ["pypi.org"]},
        }

    def test_a_disabled_network_policy_carries_no_domains(self) -> None:
        tool = CodeInterpreterSettings(
            network_policy=CodeInterpreterNetworkPolicy(type="disabled")
        ).build()

        assert tool.tool_config["container"] == {
            "type": "auto",
            "network_policy": {"type": "disabled"},
        }

    def test_a_container_id_is_passed_as_the_container(self) -> None:
        tool = CodeInterpreterSettings(container_id="cntr_123").build()

        assert tool.tool_config == {"type": "code_interpreter", "container": "cntr_123"}

    def test_allowed_callers_reach_the_tool_config(self) -> None:
        tool = CodeInterpreterSettings(allowed_callers=("direct",)).build()

        assert tool.tool_config["allowed_callers"] == ["direct"]

    def test_each_build_returns_a_fresh_tool(self) -> None:
        settings = CodeInterpreterSettings(file_ids=("file-a",))

        first, second = settings.build(), settings.build()

        assert first is not second
        assert first.tool_config["container"] is not second.tool_config["container"]


class TestCodeInterpreterSettingsValidation:
    @pytest.mark.parametrize(
        "auto_option",
        [
            {"file_ids": ["file-a"]},
            {"memory_limit": "1g"},
            {"network_policy": {"type": "disabled"}},
        ],
    )
    def test_auto_container_options_are_rejected_beside_a_container_id(
        self, auto_option: dict
    ) -> None:
        with pytest.raises(ValidationError, match="cannot be combined with container_id"):
            CodeInterpreterSettings.model_validate({"container_id": "cntr_123", **auto_option})

    def test_an_unknown_memory_limit_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="memory_limit"):
            CodeInterpreterSettings.model_validate({"memory_limit": "2g"})

    def test_an_unknown_setting_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="memroy_limit"):
            CodeInterpreterSettings.model_validate({"memroy_limit": "4g"})

    def test_an_allowlist_needs_a_domain(self) -> None:
        with pytest.raises(ValidationError, match="at least one allowed_domains"):
            CodeInterpreterNetworkPolicy(type="allowlist")

    def test_a_disabled_policy_rejects_domains(self) -> None:
        with pytest.raises(ValidationError, match="takes no allowed_domains"):
            CodeInterpreterNetworkPolicy(type="disabled", allowed_domains=("pypi.org",))

    def test_settings_are_frozen(self) -> None:
        settings = CodeInterpreterSettings()

        with pytest.raises(ValidationError):
            settings.memory_limit = "4g"  # type: ignore[misc]


def test_code_interpreter_is_declarable_by_the_sdk_tools_name() -> None:
    assert HOSTED_TOOL_SETTINGS["code_interpreter"] is CodeInterpreterSettings
    assert CodeInterpreterSettings().build().name == "code_interpreter"


class TestResolveHostedTools:
    def test_a_factory_is_called(self) -> None:
        tool = Mock()

        assert resolve_hosted_tools([lambda: tool]) == [tool]

    def test_an_instance_is_kept_as_is(self) -> None:
        tool = CodeInterpreterSettings().build()

        (resolved,) = resolve_hosted_tools([tool])

        assert resolved is tool

    def test_a_failing_factory_is_skipped(self) -> None:
        def broken() -> None:
            raise RuntimeError("broken")

        tool = Mock()

        assert resolve_hosted_tools([broken, lambda: tool]) == [tool]

    def test_empty_list(self) -> None:
        assert resolve_hosted_tools([]) == []
