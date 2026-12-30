"""Source registry loaded from ``sources.toml``.

Rules are evaluated in file order (first match wins). The custom ``pathglob``
syntax gives ``*`` the "does not cross ``/``" semantics; ``**`` may cross
directory separators.
"""

from __future__ import annotations

import re
import tomllib
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Iterable, Protocol, Sequence

from .models import AUTHORITY_WEIGHTS, Route, SourceFileRef, SourceSpec

ALLOWED_FORMATS: frozenset[str] = frozenset(
    {
        "json",
        "auto",
        "jsonl-messages",
        "jsonl-instruction",
        "json-rows",
        "defect-tree",
        "jsonl-sharegpt",
    }
)

DEFECT_TREE_FILES: frozenset[str] = frozenset(
    {"description.txt", "error.txt", "patch.diff"}
)

_ROUTES = frozenset(AUTHORITY_WEIGHTS)
_SCOPES = frozenset({"file", "defect-tree"})
_RULE_KEYS = frozenset({"source_id", "match", "scope", "format", "kind", "route"})
_REQUIRED_RULE_KEYS = frozenset({"source_id", "match", "format", "kind", "route"})


@lru_cache(maxsize=512)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    parts: list[str] = []
    index = 0
    length = len(pattern)
    while index < length:
        char = pattern[index]
        if char == "*":
            if index + 1 < length and pattern[index + 1] == "*":
                if index + 2 < length and pattern[index + 2] == "/":
                    # "**/" matches zero or more directory segments.
                    parts.append("(?:.*/)?")
                    index += 3
                else:
                    parts.append(".*")
                    index += 2
            else:
                parts.append("[^/]*")
                index += 1
        elif char == "?":
            parts.append("[^/]")
            index += 1
        else:
            parts.append(re.escape(char))
            index += 1
    return re.compile("".join(parts))


def pathglob(pattern: str, path: str) -> bool:
    """Match ``path`` against ``pattern`` where ``*`` never crosses ``/``."""

    return _compile_glob(pattern).fullmatch(path) is not None


class TreeEntryLike(Protocol):
    path: str
    size: int
    xet_hash: str
    uploaded_at: str | None


class Registry:
    def __init__(
        self,
        rules: Sequence[SourceSpec],
        exclude: Sequence[str] = (),
    ) -> None:
        self._rules = tuple(rules)
        self._exclude_patterns = tuple(exclude)
        self._exclude = tuple(_compile_glob(pattern) for pattern in exclude)
        self._compiled = tuple(
            (spec, _compile_glob(spec.match)) for spec in self._rules
        )

    @property
    def rules(self) -> tuple[SourceSpec, ...]:
        return self._rules

    @property
    def exclude(self) -> tuple[str, ...]:
        return self._exclude_patterns

    @classmethod
    def load(cls, path: Path) -> "Registry":
        source_path = Path(path)
        try:
            raw = tomllib.loads(source_path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"invalid sources TOML at {source_path}: {exc}") from exc

        unknown_tables = set(raw) - {"exclude", "rules"}
        if unknown_tables:
            raise ValueError(
                f"unknown top-level keys in {source_path}: {sorted(unknown_tables)}"
            )

        raw_exclude = raw.get("exclude", [])
        if not isinstance(raw_exclude, list) or not all(
            isinstance(item, str) for item in raw_exclude
        ):
            raise ValueError(f"exclude must be a list of strings in {source_path}")

        raw_rules = raw.get("rules", [])
        if not isinstance(raw_rules, list):
            raise ValueError(f"rules must be an array of tables in {source_path}")

        rules: list[SourceSpec] = []
        for index, item in enumerate(raw_rules):
            if not isinstance(item, dict):
                raise ValueError(f"rule #{index} must be a table in {source_path}")
            keys = set(item)
            missing = _REQUIRED_RULE_KEYS - keys
            extra = keys - _RULE_KEYS
            if missing:
                raise ValueError(
                    f"rule #{index} missing keys {sorted(missing)} in {source_path}"
                )
            if extra:
                raise ValueError(
                    f"rule #{index} has unknown keys {sorted(extra)} in {source_path}"
                )

            values: dict[str, str] = {}
            for key in ("source_id", "match", "format", "kind", "route"):
                value = item[key]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"rule #{index} field {key!r} must be a non-empty string"
                    )
                values[key] = value

            scope = item.get("scope", "file")
            if not isinstance(scope, str) or scope not in _SCOPES:
                raise ValueError(f"rule #{index} has invalid scope: {scope!r}")

            if values["route"] not in _ROUTES:
                raise ValueError(
                    f"rule #{index} has invalid route: {values['route']!r}"
                )
            if values["format"] not in ALLOWED_FORMATS:
                raise ValueError(
                    f"rule #{index} has invalid format: {values['format']!r}"
                )

            spec = SourceSpec(
                source_id=values["source_id"],
                match=values["match"],
                scope=scope,  # type: ignore[arg-type]
                format=values["format"],
                kind=values["kind"],
                route=values["route"],  # type: ignore[arg-type]
            )
            _compile_glob(spec.match)
            rules.append(spec)

        return cls(rules, raw_exclude)

    def match(self, path: str) -> SourceSpec | None:
        if not path:
            return None
        for pattern in self._exclude:
            if pattern.fullmatch(path):
                return None
        for spec, pattern in self._compiled:
            if pattern.fullmatch(path):
                if (
                    spec.scope == "defect-tree"
                    and PurePosixPath(path).name not in DEFECT_TREE_FILES
                ):
                    return None
                return spec
        return None

    def resolve(self, entries: Iterable[TreeEntryLike]) -> list[SourceFileRef]:
        refs: dict[tuple[str, str], SourceFileRef] = {}
        for entry in entries:
            entry_path = entry.path
            spec = self.match(entry_path)
            if spec is None:
                continue
            if (
                spec.scope == "defect-tree"
                and PurePosixPath(entry_path).name not in DEFECT_TREE_FILES
            ):
                continue
            key = (spec.source_id, entry_path)
            if key in refs:
                continue
            refs[key] = SourceFileRef(
                source_id=spec.source_id,
                path=entry_path,
                size=int(entry.size),
                xet_hash=entry.xet_hash,
                uploaded_at=getattr(entry, "uploaded_at", None),
            )
        return sorted(refs.values(), key=lambda ref: (ref.source_id, ref.path))
