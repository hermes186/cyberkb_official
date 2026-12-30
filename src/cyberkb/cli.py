"""Command line entry point for snapshot, ingest and (later) package commands."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from .checkpoint import (
    _atomic_write_text,
    config_fingerprint,
    registry_digest,
    run_paths,
)
from .chunker import ChunkingConfig, HfTokenCounter
from .config import Settings
from .eval import (
    REQUIRE_HEALTHY_MIN_HIT_AT_8,
    EvalInputError,
    run_eval,
)
from .hf_source import DEFAULT_BASES, BucketClient, build_snapshot
from .ingest import IngestConfig, _sanitize, run_ingest
from .package import (
    PackageInvalid,
    activate_package,
    active_package,
    build_package,
    install_package,
    validate_package,
)
from .retrieve import KnowledgeBase
from .server import serve
from .siliconflow import ModelRouter
from .sources import Registry

DEFAULT_REPO_ID = "Vyber07/Cybersecurity-data"
DEFAULT_SOURCES = "sources.toml"


def _build_bucket(repo_id: str, bases: Sequence[str]):
    return BucketClient(repo_id, bases=tuple(bases))


def _build_router(settings: Settings) -> ModelRouter:
    return ModelRouter(
        settings.siliconflow_api_key, settings, mode="ingest"
    )


def _build_counter(chunking: ChunkingConfig) -> HfTokenCounter:
    return HfTokenCounter(chunking.tokenizer_repo)


def _write_run_json(
    paths,
    *,
    run_id: str,
    snapshot_sha256: str,
    fingerprint: str,
) -> None:
    payload = {
        "run_id": run_id,
        "snapshot_sha256": snapshot_sha256,
        "config_fingerprint": fingerprint,
    }
    _atomic_write_text(
        paths.run_json,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )


def _cmd_snapshot(args: argparse.Namespace) -> int:
    try:
        paths = run_paths(Path(args.work_dir), args.run_id)
        registry = Registry.load(Path(args.sources))
    except (ValueError, OSError) as exc:
        print(f"snapshot failed: {exc}", file=sys.stderr)
        return 2

    bases = tuple(args.base_url) if args.base_url else DEFAULT_BASES
    client = _build_bucket(args.repo_id, bases)
    try:
        build_snapshot(client, registry, paths.root / "snapshot.json")
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(
            f"snapshot failed run_id={args.run_id}: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()

    snapshot_raw = (paths.root / "snapshot.json").read_bytes()
    snapshot_sha256 = hashlib.sha256(snapshot_raw).hexdigest()
    fingerprint = config_fingerprint(
        snapshot_sha256,
        ChunkingConfig(),
        commit_chunks=500,
        commit_tokens=200_000,
        registry_sha256=registry_digest(registry),
    )
    _write_run_json(
        paths,
        run_id=args.run_id,
        snapshot_sha256=snapshot_sha256,
        fingerprint=fingerprint,
    )
    print(
        f"snapshot run_id={args.run_id} files={len(json.loads(snapshot_raw)['files'])} "
        f"snapshot={paths.root / 'snapshot.json'}"
    )
    return 0


def _completed_chunks(paths) -> int:
    try:
        payload = json.loads(paths.checkpoint_json.read_text(encoding="utf-8"))
        return int(payload.get("counts", {}).get("chunks", 0))
    except Exception:  # noqa: BLE001 - best effort diagnostics only
        return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    try:
        if args.resume:
            resume_path = Path(args.resume)
            work_dir = resume_path.parent.parent
            run_id = resume_path.name
            paths = run_paths(work_dir, run_id)
            if paths.root.resolve() != resume_path.resolve():
                print(
                    f"ingest failed: --resume path {resume_path} is not a "
                    f"run directory under <work-dir>/runs/<run-id>",
                    file=sys.stderr,
                )
                return 2
        else:
            if not args.work_dir or not args.run_id:
                print(
                    "ingest failed: --work-dir and --run-id are required "
                    "unless --resume is used",
                    file=sys.stderr,
                )
                return 2
            work_dir = Path(args.work_dir)
            run_id = args.run_id
            paths = run_paths(work_dir, run_id)
        registry = Registry.load(Path(args.sources))
        snapshot_path = paths.root / "snapshot.json"
        snapshot_data = json.loads(snapshot_path.read_text(encoding="utf-8"))
        repo_id = str(snapshot_data.get("repo_id") or "")
        if not repo_id:
            raise ValueError(f"snapshot {snapshot_path} has no repo_id")
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"ingest failed: {exc}", file=sys.stderr)
        return 2

    try:
        settings = Settings.from_env("ingest")
    except ValueError as exc:
        print(f"ingest failed run_id={run_id}: {exc}", file=sys.stderr)
        return 2
    if args.free_tpm is not None or args.pro_tpm is not None:
        settings = replace(
            settings,
            free_tpm=(
                args.free_tpm
                if args.free_tpm is not None
                else settings.free_tpm
            ),
            pro_tpm=(
                args.pro_tpm
                if args.pro_tpm is not None
                else settings.pro_tpm
            ),
        )

    chunking = ChunkingConfig()
    bases = tuple(args.base_url) if args.base_url else DEFAULT_BASES
    router = None
    client = None
    try:
        router = _build_router(settings)
        counter = _build_counter(chunking)
        client = _build_bucket(repo_id, bases)
        config = IngestConfig(
            snapshot_path=snapshot_path,
            work_dir=work_dir,
            run_id=run_id,
            free_tpm=settings.free_tpm,
            pro_tpm=settings.pro_tpm,
            max_chunks=args.max_chunks,
            max_sources=args.max_sources,
        )
        report = run_ingest(
            config,
            registry=registry,
            client=client,
            router=router,
            counter=counter,
            settings=settings,
            chunking=chunking,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        message = _sanitize(str(exc), settings)
        print(
            f"ingest failed run_id={run_id} "
            f"completed_chunks={_completed_chunks(paths)}: {message}",
            file=sys.stderr,
        )
        return 1
    finally:
        if client is not None:
            close = getattr(client, "close", None)
            if callable(close):
                close()
        if router is not None:
            close = getattr(router, "close", None)
            if callable(close):
                close()

    print(
        f"ingest run_id={run_id} completed={report.completed} "
        f"partial_run={report.partial_run} stop_reason={report.stop_reason} "
        f"chunks={report.counts.chunks} report={paths.root / 'report.json'}"
    )
    return 0


def _sanitize_serve_error(message: str, settings: Settings) -> str:
    text = str(message)
    token = settings.auth_token or ""
    if token:
        text = text.replace(token, "[REDACTED]")
    return _sanitize(text, settings)


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        settings = Settings.from_env("serve")
    except ValueError as exc:
        print(f"serve failed: {exc}", file=sys.stderr)
        return 2
    try:
        serve(settings)
    except KeyboardInterrupt:
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        message = _sanitize_serve_error(str(exc), settings)
        print(
            f"serve failed: {type(exc).__name__}: {message}",
            file=sys.stderr,
        )
        return 1
    return 0


def _open_eval_kb(
    package_dir: Path, settings: Settings
) -> tuple[KnowledgeBase, ModelRouter]:
    router = ModelRouter(
        settings.siliconflow_api_key, settings, mode="query"
    )
    try:
        kb = KnowledgeBase.open(
            package_dir, router=router, settings=settings
        )
    except Exception:
        router.close()
        raise
    return kb, router


def _cmd_eval(args: argparse.Namespace) -> int:
    try:
        # Settings.from_env has no "eval" mode (only serve/ingest/pack). Reuse
        # "pack", which requires no env vars, so eval can parse optional KB_PORT
        # and still exit 2 on invalid env; the SILICONFLOW_API_KEY requirement
        # for eval is enforced explicitly right below with an eval-specific
        # message (query embedding/rerank needs the key).
        settings = Settings.from_env("pack")
    except ValueError as exc:
        print(f"eval failed: {exc}", file=sys.stderr)
        return 2
    if not (settings.siliconflow_api_key or "").strip():
        print(
            "eval failed: SILICONFLOW_API_KEY must be set and non-empty "
            "for eval",
            file=sys.stderr,
        )
        return 2
    try:
        kb, router = _open_eval_kb(Path(args.package), settings)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(
            f"eval failed: {type(exc).__name__}: "
            f"{_sanitize(str(exc), settings)}",
            file=sys.stderr,
        )
        return 1
    try:
        report = run_eval(
            kb, Path(args.queries), Path(args.report)
        )
    except EvalInputError as exc:
        print(f"eval failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(
            f"eval failed: {type(exc).__name__}: "
            f"{_sanitize(str(exc), settings)}",
            file=sys.stderr,
        )
        return 1
    finally:
        kb.close()
        router.close()

    overall = report.get("overall", {})
    gate = report.get("gate", {})
    print(
        f"eval ok queries={overall.get('n', 0)} "
        f"hit@1={overall.get('hit@1', 0.0)} "
        f"hit@8={overall.get('hit@8', 0.0)} "
        f"title_hit@8={overall.get('title_hit@8', 0.0)} "
        f"degraded_rate={overall.get('degraded_rate', 0.0)} "
        f"p50_ms={overall.get('p50_ms', 0.0)} "
        f"p95_ms={overall.get('p95_ms', 0.0)} "
        f"healthy={gate.get('healthy', False)} report={args.report}"
    )
    if args.require_healthy and not gate.get("healthy", False):
        reasons: list[str] = []
        if gate.get("degraded_queries"):
            reasons.append(
                f"degraded_queries={gate['degraded_queries']}"
            )
        if not gate.get("hit_at_8_pass", False):
            reasons.append(
                f"hit@8={overall.get('hit@8', 0.0)} < "
                f"{REQUIRE_HEALTHY_MIN_HIT_AT_8}"
            )
        print(
            "eval gate failed: " + ", ".join(reasons or ["unhealthy"]),
            file=sys.stderr,
        )
        return 1
    return 0


def _print_package_errors(prefix: str, exc: PackageInvalid) -> None:
    for error in exc.errors:
        print(f"{prefix}: {error}", file=sys.stderr)


def _cmd_pack(args: argparse.Namespace) -> int:
    try:
        registry = Registry.load(Path(args.sources))
    except (ValueError, OSError) as exc:
        print(f"pack failed: {exc}", file=sys.stderr)
        return 2
    try:
        package_dir = build_package(
            Path(args.run_dir),
            Path(args.out_dir),
            args.version,
            registry,
        )
    except PackageInvalid as exc:
        _print_package_errors("pack failed", exc)
        return 1
    except (ValueError, OSError) as exc:
        print(
            f"pack failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    print(
        f"pack ok version={args.version} package={package_dir}"
    )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    # ``--full`` enables sha256 verification of package files; without it
    # only manifest.sha256, sizes, SQLite and sampled vector norms are checked.
    try:
        report = validate_package(
            Path(args.package), full=bool(args.full)
        )
    except PackageInvalid as exc:
        _print_package_errors("validate failed", exc)
        return 1
    except OSError as exc:
        print(
            f"validate failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    print(
        f"validate ok package={report.package_dir} "
        f"kb_version={report.kb_version} chunks={report.chunks} "
        f"parents={report.parents} sources={report.sources} "
        f"full={report.full}"
    )
    return 0


def _cmd_install_package(args: argparse.Namespace) -> int:
    try:
        installed = install_package(
            Path(args.tar), Path(args.sha256), Path(args.data_dir)
        )
        active = active_package(Path(args.data_dir))
    except PackageInvalid as exc:
        _print_package_errors("install failed", exc)
        return 1
    except (ValueError, OSError) as exc:
        print(
            f"install failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    print(
        f"install ok package={installed} active={active}"
    )
    return 0


def _cmd_activate(args: argparse.Namespace) -> int:
    try:
        activate_package(Path(args.data_dir), args.version)
        active = active_package(Path(args.data_dir))
    except PackageInvalid as exc:
        _print_package_errors("activate failed", exc)
        return 1
    except (ValueError, OSError) as exc:
        print(
            f"activate failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    print(f"activate ok version={args.version} active={active}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cyberkb")
    subparsers = parser.add_subparsers(dest="command", required=True)

    snapshot = subparsers.add_parser("snapshot", help="pin a bucket snapshot")
    snapshot.add_argument("--work-dir", required=True)
    snapshot.add_argument("--run-id", required=True)
    snapshot.add_argument("--sources", default=DEFAULT_SOURCES)
    snapshot.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    snapshot.add_argument("--base-url", action="append", default=None)
    snapshot.set_defaults(handler=_cmd_snapshot)

    ingest = subparsers.add_parser("ingest", help="run or resume ingest")
    ingest.add_argument("--work-dir", default=None)
    ingest.add_argument("--run-id", default=None)
    ingest.add_argument("--resume", default=None)
    ingest.add_argument("--sources", default=DEFAULT_SOURCES)
    ingest.add_argument("--free-tpm", type=int, default=None)
    ingest.add_argument("--pro-tpm", type=int, default=None)
    ingest.add_argument("--max-chunks", type=int, default=None)
    ingest.add_argument("--max-sources", type=int, default=None)
    ingest.add_argument("--base-url", action="append", default=None)
    ingest.set_defaults(handler=_cmd_ingest)

    pack = subparsers.add_parser(
        "pack", help="assemble an immutable index package from a run"
    )
    pack.add_argument("--run-dir", required=True)
    pack.add_argument("--out-dir", required=True)
    pack.add_argument("--version", required=True)
    pack.add_argument("--sources", default=DEFAULT_SOURCES)
    pack.set_defaults(handler=_cmd_pack)

    validate = subparsers.add_parser(
        "validate", help="validate an extracted package directory"
    )
    validate.add_argument("--package", required=True)
    validate.add_argument(
        "--full",
        action="store_true",
        default=False,
        help="verify sha256 checksums of all package files",
    )
    validate.set_defaults(handler=_cmd_validate)

    install = subparsers.add_parser(
        "install-package",
        help="verify and install a .tar.zst package archive",
    )
    install.add_argument("tar")
    install.add_argument("--sha256", required=True)
    install.add_argument("--data-dir", required=True)
    install.set_defaults(handler=_cmd_install_package)

    activate = subparsers.add_parser(
        "activate", help="atomically point current.json at an installed package"
    )
    activate.add_argument("--data-dir", required=True)
    activate.add_argument("--version", required=True)
    activate.set_defaults(handler=_cmd_activate)

    serve_cmd = subparsers.add_parser(
        "serve",
        help="serve the knowledge base over authenticated MCP Streamable HTTP",
    )
    serve_cmd.set_defaults(handler=_cmd_serve)

    eval_cmd = subparsers.add_parser(
        "eval",
        help="evaluate retrieval over a JSONL query set and write a report",
    )
    eval_cmd.add_argument("--package", required=True)
    eval_cmd.add_argument("--queries", required=True)
    eval_cmd.add_argument("--report", required=True)
    eval_cmd.add_argument(
        "--require-healthy",
        action="store_true",
        default=False,
        help=(
            "exit 1 when any query is degraded or overall strict hit@8 is "
            f"below {REQUIRE_HEALTHY_MIN_HIT_AT_8}"
        ),
    )
    eval_cmd.set_defaults(handler=_cmd_eval)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help(sys.stderr)
        return 2
    return int(handler(args))
