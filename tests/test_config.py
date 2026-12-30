from dataclasses import replace
from pathlib import Path

import pytest

from cyberkb.config import Settings, redact_secret

FAKE_KEY = "fake-siliconflow-key-for-tests-0001"
FAKE_TOKEN = "fake-auth-token-for-tests-0123456789abcdef"


def _serve_env(**overrides: str) -> dict[str, str]:
    env = {"SILICONFLOW_API_KEY": FAKE_KEY, "KB_AUTH_TOKEN": FAKE_TOKEN}
    env.update(overrides)
    return env


def test_config_repr_redacts_secrets():
    settings = Settings.from_env("serve", _serve_env())
    text = repr(settings)
    assert FAKE_KEY not in text
    assert FAKE_TOKEN not in text
    assert settings.siliconflow_api_key == FAKE_KEY
    assert settings.auth_token == FAKE_TOKEN


def test_redact_secret_keeps_only_last_four_or_full_mask():
    assert redact_secret("") == ""
    assert redact_secret("short") == "****"
    assert redact_secret("abcdefgh") == "****"
    masked = redact_secret("abcdefghijkl")
    assert masked == "****ijkl"
    assert "abcdefgh" not in masked


def test_pack_mode_defaults_without_secrets():
    settings = Settings.from_env("pack", {})
    assert settings.mode == "pack"
    assert settings.data_dir == Path("/data/kb")
    assert settings.package_dir is None
    assert settings.port == 8080
    assert settings.siliconflow_api_key == ""
    assert settings.auth_token == ""
    assert settings.free_embed_model == "BAAI/bge-m3"
    assert settings.pro_embed_model == "Pro/BAAI/bge-m3"
    assert settings.free_rerank_model == "BAAI/bge-reranker-v2-m3"
    assert settings.pro_rerank_model == "Pro/BAAI/bge-reranker-v2-m3"
    assert settings.embed_dim == 1024
    assert settings.free_tpm == 600_000
    assert settings.pro_tpm == 1_000_000
    assert settings.query_embed_timeout_s == 3.0
    assert settings.query_rerank_timeout_s == 4.0
    assert settings.ingest_timeout_s == 60.0


def test_ingest_only_requires_siliconflow_key():
    settings = Settings.from_env("ingest", {"SILICONFLOW_API_KEY": FAKE_KEY})
    assert settings.mode == "ingest"
    assert settings.auth_token == ""
    with pytest.raises(ValueError):
        Settings.from_env("ingest", {})
    with pytest.raises(ValueError):
        Settings.from_env("ingest", {"SILICONFLOW_API_KEY": "   "})


def test_serve_requires_key_and_long_auth_token():
    with pytest.raises(ValueError):
        Settings.from_env("serve", {"SILICONFLOW_API_KEY": FAKE_KEY})
    with pytest.raises(ValueError):
        Settings.from_env(
            "serve",
            {"SILICONFLOW_API_KEY": FAKE_KEY, "KB_AUTH_TOKEN": "x" * 31},
        )
    settings = Settings.from_env(
        "serve",
        {"SILICONFLOW_API_KEY": FAKE_KEY, "KB_AUTH_TOKEN": "x" * 32},
    )
    assert settings.auth_token == "x" * 32
    with pytest.raises(ValueError):
        Settings.from_env("serve", {"KB_AUTH_TOKEN": "x" * 40})


def test_error_messages_do_not_contain_secrets():
    short_token = "short-fake-token"
    with pytest.raises(ValueError) as exc:
        Settings.from_env(
            "serve",
            {"SILICONFLOW_API_KEY": FAKE_KEY, "KB_AUTH_TOKEN": short_token},
        )
    assert FAKE_KEY not in str(exc.value)
    assert short_token not in str(exc.value)


def test_optional_env_parsing_for_port_and_paths():
    env = {
        "KB_PORT": "9123",
        "KB_DATA_DIR": "/tmp/kb-data",
        "KB_PACKAGE_DIR": "/tmp/kb-pkg",
    }
    settings = Settings.from_env("pack", env)
    assert settings.port == 9123
    assert settings.data_dir == Path("/tmp/kb-data")
    assert settings.package_dir == Path("/tmp/kb-pkg")

    with pytest.raises(ValueError):
        Settings.from_env("pack", {"KB_PORT": "not-a-port"})
    with pytest.raises(ValueError):
        Settings.from_env("pack", {"KB_PORT": "70000"})
    with pytest.raises(ValueError):
        Settings.from_env("unknown", {})  # type: ignore[arg-type]


def test_settings_is_frozen_and_replaceable():
    settings = Settings.from_env("pack", {})
    with pytest.raises(Exception):
        settings.mode = "serve"  # type: ignore[misc]
    assert replace(settings, embed_dim=768).embed_dim == 768
