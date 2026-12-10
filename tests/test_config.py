"""Tests for settings loading and the guards that catch silent mistakes."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest
import streamlit.runtime.secrets as streamlit_secrets
from pydantic import ValidationError

from study_assistant.config import Settings, export_secrets_to_env, get_price, get_settings


def test_settings_read_from_environment() -> None:
    settings = get_settings()
    assert settings.llm_model == "gpt-4o-mini"
    assert settings.chunk_size_tokens == 220
    assert settings.chunk_overlap_tokens == 35
    assert settings.top_k == 6


def test_api_key_is_not_exposed_by_repr() -> None:
    """A stray print() or log of Settings must never leak the key."""
    settings = get_settings()
    assert "not-a-real-key" not in repr(settings)
    assert settings.llm_api_key.get_secret_value() == "not-a-real-key"


def test_usage_log_lives_under_the_data_dir() -> None:
    settings = get_settings()
    assert settings.usage_log_path == settings.data_dir / "usage_log.jsonl"


def test_judge_model_falls_back_to_the_chat_model() -> None:
    assert get_settings().judge_model_name == "gpt-4o-mini"
    assert Settings(judge_model="gpt-4o").judge_model_name == "gpt-4o"


def test_overlap_larger_than_chunk_is_rejected() -> None:
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP_TOKENS"):
        Settings(chunk_size_tokens=200, chunk_overlap_tokens=200)


def test_chunk_larger_than_the_embedding_window_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The bug this project started with: 500-token chunks, a 256-token model."""
    with caplog.at_level(logging.WARNING, logger="study_assistant.config"):
        Settings(embedding_model="all-MiniLM-L6-v2", chunk_size_tokens=500)
    assert "larger than what" in caplog.text


def test_chunk_within_the_embedding_window_is_quiet(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="study_assistant.config"):
        Settings(embedding_model="all-MiniLM-L6-v2", chunk_size_tokens=220)
    assert caplog.text == ""


def test_unknown_embedding_model_is_not_second_guessed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """We only warn about limits we actually know."""
    with caplog.at_level(logging.WARNING, logger="study_assistant.config"):
        Settings(embedding_model="some/new-model", chunk_size_tokens=2000)
    assert caplog.text == ""


def test_price_lookup() -> None:
    price = get_price("gpt-4o-mini")
    assert price is not None
    assert price.input_per_m == 0.15
    assert price.output_per_m == 0.60
    assert get_price("no-such-model") is None


def test_secrets_are_exported_as_text_settings_can_read() -> None:
    environ: dict[str, str] = {}
    secrets = {
        "PUBLIC_DEMO": True,
        "OTHER_FLAG": False,
        "BUDGET_LIMIT_USD": 0.5,
        "TOP_K": 4,
        "LLM_MODEL": "gpt-4o-mini",
        "connections": {"db": {"url": "x"}},  # a table, not a setting
    }
    exported = export_secrets_to_env(secrets, environ)
    assert environ == {
        "PUBLIC_DEMO": "true",
        "OTHER_FLAG": "false",
        "BUDGET_LIMIT_USD": "0.5",
        "TOP_K": "4",
        "LLM_MODEL": "gpt-4o-mini",
    }
    assert exported == list(environ)


def test_secrets_never_override_a_variable_that_is_already_set() -> None:
    environ = {"PUBLIC_DEMO": "false"}
    assert export_secrets_to_env({"PUBLIC_DEMO": True}, environ) == []
    assert environ == {"PUBLIC_DEMO": "false"}


def test_streamlit_cloud_secrets_reach_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real path on Streamlit Community Cloud: secrets.toml -> env -> Settings."""
    secrets_file = tmp_path / "secrets.toml"
    secrets_file.write_text(
        'LLM_API_KEY = "test-placeholder-key"\n'
        "PUBLIC_DEMO = true\n"
        "BUDGET_WARN_USD = 0.40\n"
        "BUDGET_LIMIT_USD = 0.50\n",
        encoding="utf-8",
    )
    # conftest sets all four, so monkeypatch restores them after the test.
    for name in ("LLM_API_KEY", "PUBLIC_DEMO", "BUDGET_WARN_USD", "BUDGET_LIMIT_USD"):
        monkeypatch.delenv(name)
    real_get_option = streamlit_secrets.config.get_option
    monkeypatch.setattr(
        streamlit_secrets.config,
        "get_option",
        lambda key: [str(secrets_file)] if key == "secrets.files" else real_get_option(key),
    )
    monkeypatch.setattr(streamlit_secrets.Secrets, "_maybe_install_file_watchers", lambda _: None)

    secrets = streamlit_secrets.Secrets()
    assert secrets.load_if_toml_exists()
    # Streamlit exports text and numbers itself, but not booleans. If this
    # ever fails, Streamlit started exporting them and the helper can go.
    assert os.environ["BUDGET_LIMIT_USD"] == "0.5"
    assert "PUBLIC_DEMO" not in os.environ

    export_secrets_to_env(secrets.to_dict())
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.public_demo is True
    assert settings.budget_warn_usd == 0.40
    assert settings.budget_limit_usd == 0.50
    assert settings.llm_api_key.get_secret_value() == "test-placeholder-key"
