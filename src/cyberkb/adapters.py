"""Record adapters, streaming readers, defect-tree merging and exact dedup.

All adapters are network-free pure transformations once a response stream is
opened through ``client.open_stream(path, expected=ref)``. Record bodies are
cleaned with :func:`cyberkb.clean.clean_text` before being yielded as
``RawRecord`` values so fingerprints, quarantine checks and chunking all see the
same normalized text.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

import ijson
from ijson.common import JSONError

from .clean import clean_text, normalized_fingerprint, quarantine_reason
from .models import RawRecord, SourceFileRef, SourceSpec
from .sources import Registry

ERROR_PART_LIMIT = 16_000
TITLE_LIMIT = 200
INSTRUCTION_TITLE_LIMIT = 200

_DEFECT_PARTS: tuple[str, ...] = ("description.txt", "error.txt", "patch.diff")
_DEFECT_PART_SET = frozenset(_DEFECT_PARTS)
_MITRE_KINDS = frozenset(
    {
        "mitre-technique",
        "mitre-group",
        "mitre-malware",
        "mitre-tool",
        "mitre-tactic",
    }
)
_JSONL_FORMATS = frozenset({"jsonl-messages", "jsonl-instruction", "jsonl-sharegpt"})
_JSON_FORMATS = frozenset({"auto", "json", "json-rows"})
_CVE_RE = re.compile(r"CVE-\d{4}-\d{4,}", re.IGNORECASE)
_WRAPPER_HEAD_RE = re.compile(rb'^\{\s*"(data|items)"\s*:\s*\[', re.DOTALL)
_BOM = b"\xef\xbb\xbf"


class UnsupportedRecordShape(ValueError):
    """A record could not be recognized by any adapter shape."""


class DuplicateParentId(ValueError):
    """Same ``parent_id`` observed with conflicting normalized content."""

    def __init__(self, parent_id: str, *, first_path: str, path: str) -> None:
        self.parent_id = parent_id
        self.first_path = first_path
        self.path = path
        super().__init__(
            f"duplicate parent_id {parent_id!r} with conflicting content "
            f"between {first_path!r} and {path!r}"
        )


@dataclass
class AdapterStats:
    """Counters reported by :func:`iter_records` when ``stats`` is passed."""

    invalid_lines: int = 0
    unsupported_records: int = 0
    duplicates_dropped: int = 0
    missing_segments: int = 0
    skipped_defects: int = 0
    ignored_files: int = 0


def _spec_signature(spec: SourceSpec) -> tuple[str, str, str, str, str]:
    return (spec.source_id, spec.scope, spec.format, spec.kind, spec.route)


def _unsupported(path: str, line: int | None) -> UnsupportedRecordShape:
    where = f"{path} at line {line}" if line is not None else path
    return UnsupportedRecordShape(f"unsupported record shape in {where}")


def _ci_lookup(obj: dict, name: str) -> tuple[str | None, Any]:
    target = name.lower()
    for key, value in obj.items():
        if isinstance(key, str) and key.lower() == target:
            return key, value
    return None, None


def _ci_has(obj: dict, name: str) -> bool:
    return _ci_lookup(obj, name)[0] is not None


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def _base_metadata(obj: dict, path: str) -> dict:
    metadata: dict = {}
    _, raw_metadata = _ci_lookup(obj, "metadata")
    if isinstance(raw_metadata, dict):
        metadata.update(raw_metadata)
    metadata["path"] = path
    return metadata


def _generic_parent_id(spec: SourceSpec, record_index: int) -> str:
    return f"{spec.source_id}:{record_index:07d}"


def _first_line(value: str) -> str:
    for line in value.splitlines():
        if line.strip():
            return line
    return ""


def _clean_title(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        text = str(value)
    else:
        return None
    cleaned = clean_text(text)
    if not cleaned:
        return None
    collapsed = " ".join(cleaned.split())
    if not collapsed:
        return None
    # Derived titles can come from user questions or instructions that are
    # outside the record body checked during ingest quarantine; scan the full
    # candidate before truncating so secret-like/injection titles never land in
    # chunks.title or parents.title (the caller falls through to parent_id).
    if quarantine_reason(collapsed) is not None:
        return None
    return collapsed[:TITLE_LIMIT]


def _choose_title(
    obj: dict,
    metadata: dict,
    *,
    fallbacks: Sequence[Any] = (),
) -> str:
    candidates: list[Any] = []
    for key in ("name", "title", "id"):
        _, value = _ci_lookup(obj, key)
        candidates.append(value)
    candidates.append(metadata.get("source"))
    candidates.extend(fallbacks)
    for candidate in candidates:
        title = _clean_title(candidate)
        if title:
            return title
    return ""


def _render_field(key: str, value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            return None
        rendered = value
    elif isinstance(value, (list, tuple)):
        if not value:
            return None
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        rendered = ", ".join(parts)
    else:
        rendered = json.dumps(value, ensure_ascii=False)
    return f"{key}: {rendered}"


def _render_fields(obj: dict) -> str:
    lines: list[str] = []
    for key, value in obj.items():
        if isinstance(key, str) and key.lower() == "instruction":
            continue
        line = _render_field(str(key), value)
        if line is not None:
            lines.append(line)
    return "\n".join(lines)


_PREFERRED_STRUCTURED_KEYS: tuple[str, ...] = (
    "id",
    "name",
    "description",
    "tactics",
    "platforms",
)


def _render_preferred_fields(obj: dict) -> str:
    ordered: list[tuple[str, Any]] = []
    used_keys: set[str] = set()
    for preferred in _PREFERRED_STRUCTURED_KEYS:
        actual, value = _ci_lookup(obj, preferred)
        if actual is not None and actual not in used_keys:
            ordered.append((actual, value))
            used_keys.add(actual)
    for key, value in obj.items():
        if not isinstance(key, str):
            ordered.append((str(key), value))
            continue
        if key in used_keys or key.lower() == "instruction":
            continue
        ordered.append((key, value))
    lines: list[str] = []
    for key, value in ordered:
        line = _render_field(key, value)
        if line is not None:
            lines.append(line)
    return "\n".join(lines)


def _has_instruction_shape(obj: dict) -> bool:
    return all(_ci_has(obj, key) for key in ("instruction", "input", "output"))


def _has_structured_narrative(obj: dict) -> bool:
    return any(
        _ci_has(obj, key) for key in ("name", "description", "tactics", "platforms")
    )


def _instruction_values(obj: dict) -> tuple[str, str, str]:
    instruction = _as_text(_ci_lookup(obj, "instruction")[1])
    input_text = _as_text(_ci_lookup(obj, "input")[1])
    output_text = _as_text(_ci_lookup(obj, "output")[1])
    return instruction, input_text, output_text


def _adapt_plain(
    obj: dict,
    spec: SourceSpec,
    record_index: int,
    *,
    path: str,
    line: int | None,
) -> RawRecord:
    metadata = _base_metadata(obj, path)
    parent_id = _generic_parent_id(spec, record_index)
    text = clean_text(_render_fields(obj))
    if not text:
        raise _unsupported(path, line)
    title = _choose_title(obj, metadata, fallbacks=(parent_id,))
    return RawRecord(
        parent_id=parent_id,
        source_id=spec.source_id,
        kind=spec.kind,
        title=title,
        text=text,
        metadata=metadata,
    )


def _adapt_messages(
    obj: dict,
    spec: SourceSpec,
    record_index: int,
    *,
    path: str,
    line: int | None,
) -> RawRecord:
    key, messages = _ci_lookup(obj, "messages")
    if key is None or not isinstance(messages, list):
        raise _unsupported(path, line)
    assistant_parts: list[str] = []
    user_parts: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role_value = message.get("role")
        role = role_value.strip().lower() if isinstance(role_value, str) else ""
        content = _as_text(message.get("content"))
        if not content.strip():
            continue
        if role == "assistant":
            assistant_parts.append(content)
        elif role == "user":
            user_parts.append(content)
        # system and any other roles are dropped from body and metadata.
    metadata = _base_metadata(obj, path)
    question = clean_text("\n\n".join(user_parts))
    if question:
        if quarantine_reason(question) is None:
            metadata["question"] = question
        else:
            question = ""
    parent_id = _generic_parent_id(spec, record_index)
    text = clean_text("\n\n".join(assistant_parts))
    title = _choose_title(
        obj, metadata, fallbacks=(_first_line(question), parent_id)
    )
    return RawRecord(
        parent_id=parent_id,
        source_id=spec.source_id,
        kind=spec.kind,
        title=title,
        text=text,
        metadata=metadata,
    )


def _adapt_sharegpt(
    obj: dict,
    spec: SourceSpec,
    record_index: int,
    *,
    path: str,
    line: int | None,
) -> RawRecord:
    key, conversations = _ci_lookup(obj, "conversations")
    if key is None or not isinstance(conversations, list):
        raise _unsupported(path, line)
    answer_parts: list[str] = []
    question_parts: list[str] = []
    for turn in conversations:
        if not isinstance(turn, dict):
            continue
        sender_value = _ci_lookup(turn, "from")[1]
        sender = sender_value.strip().lower() if isinstance(sender_value, str) else ""
        content = _as_text(_ci_lookup(turn, "value")[1])
        if not content.strip():
            continue
        if sender in {"gpt", "assistant"}:
            answer_parts.append(content)
        elif sender in {"human", "user"}:
            question_parts.append(content)
        # system and other senders are dropped.
    metadata = _base_metadata(obj, path)
    question = clean_text("\n\n".join(question_parts))
    if question:
        if quarantine_reason(question) is None:
            metadata["question"] = question
        else:
            question = ""
    parent_id = _generic_parent_id(spec, record_index)
    text = clean_text("\n\n".join(answer_parts))
    title = _choose_title(
        obj, metadata, fallbacks=(_first_line(question), parent_id)
    )
    return RawRecord(
        parent_id=parent_id,
        source_id=spec.source_id,
        kind=spec.kind,
        title=title,
        text=text,
        metadata=metadata,
    )


def _adapt_instruction(
    obj: dict,
    spec: SourceSpec,
    record_index: int,
    *,
    path: str,
    line: int | None,
    require_any_key: bool = True,
) -> RawRecord:
    if require_any_key and not any(
        _ci_has(obj, key) for key in ("instruction", "input", "output")
    ):
        raise _unsupported(path, line)
    instruction, input_text, output_text = _instruction_values(obj)
    metadata = _base_metadata(obj, path)
    parent_id = _generic_parent_id(spec, record_index)
    text = clean_text(f"{input_text}\n\n{output_text}")
    title = _choose_title(obj, metadata, fallbacks=(instruction, parent_id))
    return RawRecord(
        parent_id=parent_id,
        source_id=spec.source_id,
        kind=spec.kind,
        title=title,
        text=text,
        metadata=metadata,
    )


def _structured_body_and_fallback(obj: dict, item_id: str) -> tuple[str, Any]:
    """Render MITRE/CVE body and its title fallback without changing behavior."""

    if _has_instruction_shape(obj) and not _has_structured_narrative(obj):
        instruction, input_text, output_text = _instruction_values(obj)
        text = clean_text(f"{input_text}\n\n{output_text}")
        return text, instruction
    text = clean_text(_render_preferred_fields(obj))
    return text, item_id


def _adapt_mitre(
    obj: dict,
    spec: SourceSpec,
    record_index: int,
    *,
    path: str,
    line: int | None,
) -> RawRecord:
    metadata = _base_metadata(obj, path)
    _, raw_id = _ci_lookup(obj, "id")
    item_id = raw_id.strip() if isinstance(raw_id, str) else ""
    parent_id = (
        f"{spec.kind}:{item_id}" if item_id else _generic_parent_id(spec, record_index)
    )
    text, fallback_title = _structured_body_and_fallback(obj, item_id)
    if not text:
        raise _unsupported(path, line)
    title = _choose_title(obj, metadata, fallbacks=(fallback_title, parent_id))
    return RawRecord(
        parent_id=parent_id,
        source_id=spec.source_id,
        kind=spec.kind,
        title=title,
        text=text,
        metadata=metadata,
    )


def _adapt_cve(
    obj: dict,
    spec: SourceSpec,
    record_index: int,
    *,
    path: str,
    line: int | None,
) -> RawRecord:
    metadata = _base_metadata(obj, path)
    _, raw_id = _ci_lookup(obj, "id")
    id_text = raw_id.strip() if isinstance(raw_id, str) else ""
    text, fallback_title = _structured_body_and_fallback(obj, id_text)
    if not text:
        raise _unsupported(path, line)
    match = _CVE_RE.search(id_text) if id_text else None
    if match is not None:
        parent_id = f"cve:{match.group(0).upper()}"
    else:
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
        parent_id = f"cve:{digest}"
    title = _choose_title(obj, metadata, fallbacks=(fallback_title, parent_id))
    return RawRecord(
        parent_id=parent_id,
        source_id=spec.source_id,
        kind=spec.kind,
        title=title,
        text=text,
        metadata=metadata,
    )


def _adapt_auto(
    obj: dict,
    spec: SourceSpec,
    record_index: int,
    *,
    path: str,
    line: int | None,
) -> RawRecord:
    key, messages = _ci_lookup(obj, "messages")
    if key is not None and isinstance(messages, list):
        return _adapt_messages(obj, spec, record_index, path=path, line=line)
    key, conversations = _ci_lookup(obj, "conversations")
    if key is not None and isinstance(conversations, list):
        return _adapt_sharegpt(obj, spec, record_index, path=path, line=line)
    if _has_instruction_shape(obj):
        return _adapt_instruction(
            obj, spec, record_index, path=path, line=line, require_any_key=False
        )
    return _adapt_plain(obj, spec, record_index, path=path, line=line)


def _adapt_object(
    obj: Any,
    spec: SourceSpec,
    record_index: int,
    *,
    path: str,
    line: int | None,
) -> RawRecord:
    if not isinstance(obj, dict):
        raise _unsupported(path, line)
    fmt = spec.format
    if fmt == "json-rows":
        return _adapt_plain(obj, spec, record_index, path=path, line=line)
    if fmt == "json" and spec.kind in _MITRE_KINDS:
        return _adapt_mitre(obj, spec, record_index, path=path, line=line)
    if fmt == "json" and spec.kind == "cve":
        return _adapt_cve(obj, spec, record_index, path=path, line=line)
    if fmt == "jsonl-messages":
        return _adapt_messages(obj, spec, record_index, path=path, line=line)
    if fmt == "jsonl-instruction":
        return _adapt_instruction(obj, spec, record_index, path=path, line=line)
    if fmt == "jsonl-sharegpt":
        return _adapt_sharegpt(obj, spec, record_index, path=path, line=line)
    return _adapt_auto(obj, spec, record_index, path=path, line=line)


class _StreamReader:
    """File-like byte reader over ``response.iter_bytes()`` for ijson."""

    def __init__(self, chunks: Iterator[bytes]) -> None:
        self._chunks = iter(chunks)
        self._buffer = bytearray()
        self._done = False

    def _fill(self, target: int | None) -> None:
        while not self._done and (target is None or len(self._buffer) < target):
            try:
                chunk = next(self._chunks)
            except StopIteration:
                self._done = True
                break
            if chunk:
                self._buffer.extend(chunk)

    def peek(self, size: int) -> bytes:
        self._fill(size)
        return bytes(self._buffer[:size])

    def read(self, size: int = -1) -> bytes:
        if size is None:
            size = -1
        if size < 0:
            self._fill(None)
            data = bytes(self._buffer)
            self._buffer.clear()
            return data
        if size == 0:
            return b""
        self._fill(size)
        data = bytes(self._buffer[:size])
        del self._buffer[:size]
        return data


def _response_chunks(response: Any) -> Iterator[bytes]:
    for chunk in response.iter_bytes():
        if chunk:
            yield chunk


def _iter_decoded_lines(response: Any, path: str) -> Iterator[tuple[int, str]]:
    del path
    decoder = codecs.getincrementaldecoder("utf-8-sig")(errors="replace")
    buffer = ""
    line_no = 0
    for chunk in _response_chunks(response):
        buffer += decoder.decode(chunk)
        while True:
            newline = buffer.find("\n")
            if newline < 0:
                break
            line = buffer[:newline]
            buffer = buffer[newline + 1 :]
            line_no += 1
            yield line_no, line.rstrip("\r")
    buffer += decoder.decode(b"", final=True)
    if buffer:
        line_no += 1
        yield line_no, buffer.rstrip("\r")


def _strip_leading_json_bytes(data: bytes) -> bytes:
    if data.startswith(_BOM):
        data = data[len(_BOM) :]
    return data.lstrip(b" \t\r\n\f\v")


def _document_items(document: Any, path: str) -> Iterator[Any]:
    if isinstance(document, list):
        yield from document
        return
    if isinstance(document, dict):
        for key in ("data", "items"):
            value = document.get(key)
            if isinstance(value, list):
                yield from value
                return
        yield document
        return
    raise UnsupportedRecordShape(f"unsupported top-level JSON shape in {path}")


def _iter_json_document(response: Any, path: str) -> Iterator[Any]:
    reader = _StreamReader(_response_chunks(response))
    head = reader.peek(4096)
    stripped = _strip_leading_json_bytes(head)
    if not stripped:
        raise ValueError(f"empty JSON document in {path}")
    if stripped.startswith(b"["):
        try:
            for item in ijson.items(reader, "item", use_float=True):
                yield item
        except JSONError:
            raise ValueError(f"invalid JSON in {path}") from None
        return
    if stripped.startswith(b"{"):
        wrapper_match = _WRAPPER_HEAD_RE.match(stripped)
        if wrapper_match is not None:
            key = wrapper_match.group(1).decode("ascii")
            try:
                for item in ijson.items(reader, f"{key}.item", use_float=True):
                    yield item
            except JSONError:
                raise ValueError(f"invalid JSON in {path}") from None
            return
    data = reader.read()
    text = data.decode("utf-8-sig", errors="replace")
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path} at line {exc.lineno}") from None
    yield from _document_items(document, path)


def _read_text(client: Any, ref: SourceFileRef) -> str:
    with client.open_stream(ref.path, expected=ref) as response:
        data = b"".join(_response_chunks(response))
    return data.decode("utf-8", errors="replace")


def _iter_file_objects(
    client: Any,
    spec: SourceSpec,
    refs: Sequence[SourceFileRef],
    *,
    stats: AdapterStats,
) -> Iterator[tuple[Any, str, int | None]]:
    for ref in refs:
        fmt = spec.format
        is_jsonl = fmt in _JSONL_FORMATS or (
            fmt == "auto" and PurePosixPath(ref.path).suffix.lower() != ".json"
        )
        if is_jsonl:
            with client.open_stream(ref.path, expected=ref) as response:
                for line_no, line in _iter_decoded_lines(response, ref.path):
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except (json.JSONDecodeError, ValueError):
                        stats.invalid_lines += 1
                        continue
                    yield obj, ref.path, line_no
            continue
        if fmt in _JSON_FORMATS:
            with client.open_stream(ref.path, expected=ref) as response:
                for obj in _iter_json_document(response, ref.path):
                    yield obj, ref.path, None
            continue
        raise ValueError(f"unsupported source format {fmt!r} for {ref.path}")


def _iter_defect_records(
    client: Any,
    spec: SourceSpec,
    refs: Sequence[SourceFileRef],
    *,
    error_part_limit: int,
    stats: AdapterStats,
) -> Iterator[RawRecord]:
    defects: dict[str, dict[str, SourceFileRef]] = {}
    order: list[str] = []
    for ref in refs:
        path = PurePosixPath(ref.path)
        if path.name not in _DEFECT_PART_SET:
            stats.ignored_files += 1
            continue
        defect_id = path.parent.name
        if not defect_id:
            stats.ignored_files += 1
            continue
        if defect_id not in defects:
            defects[defect_id] = {}
            order.append(defect_id)
        defects[defect_id].setdefault(path.name, ref)

    for defect_id in order:
        part_refs = defects[defect_id]
        parts: dict[str, str] = {}
        part_paths: dict[str, str] = {}
        for name in _DEFECT_PARTS:
            ref = part_refs.get(name)
            if ref is None:
                stats.missing_segments += 1
                continue
            content = clean_text(_read_text(client, ref))
            if name == "error.txt":
                content = content[:error_part_limit]
            if not content:
                stats.missing_segments += 1
                continue
            parts[name] = content
            part_paths[name] = ref.path
        if not parts:
            stats.skipped_defects += 1
            continue
        present = [name for name in _DEFECT_PARTS if name in parts]
        text = "\n\n".join(f"[{name}]\n{parts[name]}" for name in present)
        parent_id = f"{spec.kind}:{defect_id}"
        metadata = {
            "path": part_paths[present[0]],
            "parts": present,
            "defect_id": defect_id,
        }
        first_description_line = ""
        if "description.txt" in parts:
            first_description_line = next(
                (line for line in parts["description.txt"].splitlines() if line.strip()),
                "",
            )
        title = _choose_title(
            {}, metadata, fallbacks=(first_description_line, parent_id)
        )
        yield RawRecord(
            parent_id=parent_id,
            source_id=spec.source_id,
            kind=spec.kind,
            title=title,
            text=text,
            metadata=metadata,
        )


def _record_is_new(
    record: RawRecord,
    stats: AdapterStats,
    seen: dict[str, tuple[str, str]],
) -> bool:
    fingerprint = normalized_fingerprint(record.text)
    path = str(record.metadata.get("path", ""))
    previous = seen.get(record.parent_id)
    if previous is not None:
        previous_fingerprint, previous_path = previous
        if previous_fingerprint == fingerprint:
            stats.duplicates_dropped += 1
            return False
        raise DuplicateParentId(
            record.parent_id, first_path=previous_path, path=path
        )
    seen[record.parent_id] = (fingerprint, path)
    return True


def iter_records(
    client: Any,
    refs: Sequence[SourceFileRef],
    registry: Registry,
    *,
    error_part_limit: int = ERROR_PART_LIMIT,
    stats: AdapterStats | None = None,
) -> Iterator[tuple[int, int, RawRecord]]:
    """Yield ``(source_index, record_index, RawRecord)`` in snapshot order.

    ``source_index`` groups files by ``source_id`` in order of first
    appearance. ``record_index`` counts emitted records continuously from 0
    within each source group. Identical duplicate parent records are skipped
    and counted in ``stats.duplicates_dropped``; conflicting content for the
    same parent raises :class:`DuplicateParentId`.
    """

    tracker = stats if stats is not None else AdapterStats()
    refs_list = list(refs)

    specs_by_source: dict[str, SourceSpec] = {}
    for spec in registry.rules:
        existing = specs_by_source.get(spec.source_id)
        if existing is not None and _spec_signature(existing) != _spec_signature(spec):
            raise ValueError(
                f"conflicting registry specs for source_id {spec.source_id!r}"
            )
        specs_by_source.setdefault(spec.source_id, spec)

    source_order: list[str] = []
    grouped: dict[str, list[SourceFileRef]] = {}
    spec_by_group: dict[str, SourceSpec] = {}
    for ref in refs_list:
        spec = specs_by_source.get(ref.source_id)
        if spec is None:
            matched = registry.match(ref.path)
            if matched is None or matched.source_id != ref.source_id:
                raise ValueError(
                    f"unknown source_id {ref.source_id!r} for {ref.path!r}"
                )
            spec = matched
            specs_by_source[ref.source_id] = spec
        if ref.source_id not in grouped:
            source_order.append(ref.source_id)
            grouped[ref.source_id] = []
            spec_by_group[ref.source_id] = spec
        grouped[ref.source_id].append(ref)

    seen_parents: dict[str, tuple[str, str]] = {}

    for source_index, source_id in enumerate(source_order):
        spec = spec_by_group[source_id]
        source_refs = grouped[source_id]
        record_index = 0
        if spec.format == "defect-tree" or spec.scope == "defect-tree":
            defect_stream = _iter_defect_records(
                client,
                spec,
                source_refs,
                error_part_limit=error_part_limit,
                stats=tracker,
            )
            try:
                for raw_record in defect_stream:
                    if not _record_is_new(raw_record, tracker, seen_parents):
                        continue
                    yield source_index, record_index, raw_record
                    record_index += 1
            finally:
                defect_stream.close()
        else:
            file_stream = _iter_file_objects(
                client, spec, source_refs, stats=tracker
            )
            try:
                while True:
                    try:
                        obj, path, line = next(file_stream)
                    except StopIteration:
                        break
                    except UnsupportedRecordShape:
                        tracker.unsupported_records += 1
                        raise
                    try:
                        raw_record = _adapt_object(
                            obj,
                            spec,
                            record_index,
                            path=path,
                            line=line,
                        )
                    except UnsupportedRecordShape:
                        tracker.unsupported_records += 1
                        raise
                    if not _record_is_new(raw_record, tracker, seen_parents):
                        continue
                    yield source_index, record_index, raw_record
                    record_index += 1
            finally:
                file_stream.close()
