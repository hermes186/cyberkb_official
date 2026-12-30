"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Mapping

Mode = Literal["serve", "ingest", "pack"]

_MODES = frozenset({"serve", "ingest", "pack"})
_DEFAULT_DATA_DIR = "/data/kb"
_DEFAULT_PORT = 8080
_MIN_AUTH_TOKEN_LENGTH = 32


def redact_secret(value: str) -> str:
    """Return a log/repr-safe representation of a secret.

    Only the last four characters of a sufficiently long secret are kept;
    short or empty values are fully masked.
    """

    if not value:
        return ""
    if len(value) <= 8:
        return "****"
    return f"****{value[-4:]}"


@dataclass(frozen=True)
class Settings:
    mode: Mode
    data_dir: Path = Path(_DEFAULT_DATA_DIR)
    package_dir: Path | None = None
    port: int = _DEFAULT_PORT
    siliconflow_api_key: str = field(default="", repr=False)
    auth_token: str = field(default="", repr=False)
    free_embed_model: str = "BAAI/bge-m3"
    pro_embed_model: str = "Pro/BAAI/bge-m3"
    free_rerank_model: str = "BAAI/bge-reranker-v2-m3"
    pro_rerank_model: str = "Pro/BAAI/bge-reranker-v2-m3"
    embed_dim: int = 1024
    free_tpm: int = 600_000
    pro_tpm: int = 1_000_000
    query_embed_timeout_s: float = 3.0
    query_rerank_timeout_s: float = 4.0
    ingest_timeout_s: float = 60.0

    @classmethod
    def from_env(
        cls,
        mode: Mode,
        env: Mapping[str, str] = os.environ,
    ) -> "Settings":
        if mode not in _MODES:
            raise ValueError(f"unsupported mode: {mode!r}")

        siliconflow_api_key = (env.get("SILICONFLOW_API_KEY") or "").strip()
        auth_token = (env.get("KB_AUTH_TOKEN") or "").strip()

        if mode == "serve":
            if not siliconflow_api_key:
                raise ValueError(
                    "SILICONFLOW_API_KEY must be set and non-empty in serve mode"
                )
            if len(auth_token) < _MIN_AUTH_TOKEN_LENGTH:
                raise ValueError(
                    "KB_AUTH_TOKEN must be at least "
                    f"{_MIN_AUTH_TOKEN_LENGTH} characters in serve mode"
                )
        elif mode == "ingest":
            if not siliconflow_api_key:
                raise ValueError(
                    "SILICONFLOW_API_KEY must be set and non-empty in ingest mode"
                )

        raw_port = (env.get("KB_PORT") or "").strip()
        if raw_port:
            try:
                port = int(raw_port)
            except ValueError as exc:
                raise ValueError("KB_PORT must be an integer") from exc
            if not 1 <= port <= 65535:
                raise ValueError("KB_PORT must be between 1 and 65535")
        else:
            port = _DEFAULT_PORT

        raw_data_dir = (env.get("KB_DATA_DIR") or "").strip()
        data_dir = Path(raw_data_dir) if raw_data_dir else Path(_DEFAULT_DATA_DIR)

        raw_package_dir = (env.get("KB_PACKAGE_DIR") or "").strip()
        package_dir = Path(raw_package_dir) if raw_package_dir else None

        return cls(
            mode=mode,
            data_dir=data_dir,
            package_dir=package_dir,
            port=port,
            siliconflow_api_key=siliconflow_api_key,
            auth_token=auth_token,
        )
