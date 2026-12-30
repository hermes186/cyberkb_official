#!/usr/bin/env bash
# Live small-scale smoke test for CyberKB (real HF bucket listing + real
# SiliconFlow embedding for a small set of sources).
#
# Requires SILICONFLOW_API_KEY to be exported by the operator. The value is
# never printed; only a temporary KB_AUTH_TOKEN is generated for the local
# `serve` process and neither value is written to logs or reports.
#
# Sequence: snapshot -> ingest (--max-chunks 1000 --max-sources 3) -> pack ->
# validate --full -> background `serve` (KB_PACKAGE_DIR pointing at the new
# package) -> /healthz -> MCP kb_stats + kb_search -> shutdown + temp cleanup.
#
# Partial-run handling: ingest marks a run that stops on --max-chunks or
# --max-sources as partial_run=true, and `cyberkb pack` refuses partial runs
# (Task 7 contract). After the bounded first pass this script parses
# report.json; if partial_run is true it re-runs `ingest` on the same run
# without limits, then requires completed=true and partial_run=false before
# `pack`. It also snapshots a temporary 3-source registry built from
# kb/sources.toml (three small authoritative MITRE files) so the bounded
# first pass normally completes well under 1000 chunks by itself.
#
# Shell support: full runs require Linux/WSL/macOS bash with pkill+pgrep.
# Windows Git Bash cannot reliably terminate the uv/python serve process tree,
# so there it refuses to run (use `bash -n` for syntax checking only, or run
# the script via WSL).
#
# Everything runs inside a mktemp directory; nothing is written to the repo.
# Set KB_SMOKE_KEEP=1 to keep the temp directory for debugging.

set -euo pipefail

if [ -z "${SILICONFLOW_API_KEY:-}" ]; then
  echo "live_smoke: SILICONFLOW_API_KEY is not set; export it in the calling process before running (value is never printed)." >&2
  exit 2
fi

case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    echo "live_smoke: run this script under WSL/Linux/macOS bash; Windows Git Bash cannot reliably terminate the uv/python serve process tree (use Git Bash only for 'bash -n')." >&2
    exit 2
    ;;
esac
if ! command -v pkill >/dev/null 2>&1 || ! command -v pgrep >/dev/null 2>&1; then
  echo "live_smoke: requires pkill and pgrep to clean up the serve process tree; run under WSL/Linux/macOS." >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/cyberkb-smoke.XXXXXX")"
WORK_DIR="$TMP_ROOT/work"
PACKAGES_DIR="$TMP_ROOT/packages"
DATA_DIR="$TMP_ROOT/data"
SOURCES_TOML="$TMP_ROOT/smoke-sources.toml"
RUN_ID="smoke"
REPORT_FILE="$WORK_DIR/runs/$RUN_ID/report.json"
VERSION="smoke-$(date -u +%Y%m%d%H%M%S)"
PKG_DIR="$PACKAGES_DIR/kb-$VERSION"
SERVER_LOG="$TMP_ROOT/serve.log"
SERVER_PID=""
SERVER_CHILD_PIDS=""
TOKEN=""

stop_server() {
  local pid alive
  for pid in $SERVER_CHILD_PIDS "$SERVER_PID"; do
    if [ -n "$pid" ]; then
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    alive=0
    for pid in $SERVER_CHILD_PIDS "$SERVER_PID"; do
      if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        alive=1
      fi
    done
    if [ "$alive" -eq 0 ]; then
      break
    fi
    sleep 0.2
  done
  for pid in $SERVER_CHILD_PIDS "$SERVER_PID"; do
    if [ -n "$pid" ]; then
      pkill -KILL -P "$pid" 2>/dev/null || true
      kill -KILL "$pid" 2>/dev/null || true
    fi
  done
  if [ -n "$SERVER_PID" ]; then
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
  SERVER_CHILD_PIDS=""
}

cleanup() {
  local status=$?
  stop_server
  if [ -n "$TMP_ROOT" ] && [ -d "$TMP_ROOT" ]; then
    if [ "${KB_SMOKE_KEEP:-0}" = "1" ]; then
      echo "live_smoke: KB_SMOKE_KEEP=1, keeping temp dir $TMP_ROOT" >&2
    else
      rm -rf "$TMP_ROOT"
    fi
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

report_summary() {
  uv run --directory kb python - "$REPORT_FILE" "$1" <<'PY'
import json
import sys

path, label = sys.argv[1], sys.argv[2]
report = json.loads(open(path, encoding="utf-8").read())
summary = {
    "completed": report.get("completed"),
    "partial_run": report.get("partial_run"),
    "stop_reason": report.get("stop_reason"),
    "counts": report.get("counts"),
    "models_used": report.get("models_used"),
    "tokens_by_model": report.get("tokens_by_model"),
    "cost_cny": report.get("cost_cny"),
}
print(f"live_smoke: ingest report ({label}) " + json.dumps(summary, ensure_ascii=False))
PY
}

ingest_partial_flag() {
  uv run --directory kb python - "$REPORT_FILE" <<'PY'
import json
import sys

report = json.loads(open(sys.argv[1], encoding="utf-8").read())
print("1" if report.get("partial_run") is True else "0")
PY
}

require_completed_ingest() {
  uv run --directory kb python - "$REPORT_FILE" <<'PY'
import json
import sys

report = json.loads(open(sys.argv[1], encoding="utf-8").read())
if report.get("completed") is not True or report.get("partial_run") is not False:
    raise SystemExit(
        "live_smoke: ingest did not complete cleanly "
        f"(completed={report.get('completed')!r}, "
        f"partial_run={report.get('partial_run')!r}, "
        f"stop_reason={report.get('stop_reason')!r})"
    )
PY
}

echo "live_smoke: tmp_dir=$TMP_ROOT run_id=$RUN_ID version=$VERSION"

# Build a temporary 3-source registry from kb/sources.toml (same rules, only
# three small authoritative sources) so the bounded pass normally completes
# under 1000 chunks without hitting the partial-run limit.
uv run --directory kb python - "$REPO_ROOT/kb/sources.toml" "$SOURCES_TOML" <<'PY'
import json
import sys
import tomllib
from pathlib import Path

source = Path(sys.argv[1])
destination = Path(sys.argv[2])
data = tomllib.loads(source.read_text(encoding="utf-8"))
keep = ["mitre-attack-groups", "mitre-attack-tactics", "mitre-attack-tools"]
rules = [rule for rule in data.get("rules", []) if rule.get("source_id") in keep]
found = {rule["source_id"] for rule in rules}
if found != set(keep):
    raise SystemExit(
        "temporary registry missing rules: "
        + ",".join(sorted(set(keep) - found))
    )


def quote(value):
    return json.dumps(value, ensure_ascii=False)


lines = []
if data.get("exclude"):
    lines.append(
        "exclude = [" + ", ".join(quote(item) for item in data["exclude"]) + "]"
    )
for rule in rules:
    lines.append("")
    lines.append("[[rules]]")
    for key in ("source_id", "match", "scope", "format", "kind", "route"):
        if key in rule:
            lines.append(f"{key} = {quote(rule[key])}")
destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

uv run --directory kb cyberkb snapshot \
  --work-dir "$WORK_DIR" --run-id "$RUN_ID" --sources "$SOURCES_TOML"

uv run --directory kb cyberkb ingest \
  --work-dir "$WORK_DIR" --run-id "$RUN_ID" --sources "$SOURCES_TOML" \
  --max-chunks 1000 --max-sources 3
report_summary "bounded pass"

if [ "$(ingest_partial_flag)" = "1" ]; then
  echo "live_smoke: bounded ingest stopped at its limit (partial_run=true); resuming the same run without limits" >&2
  uv run --directory kb cyberkb ingest \
    --work-dir "$WORK_DIR" --run-id "$RUN_ID" --sources "$SOURCES_TOML"
  report_summary "resumed to completion"
fi
require_completed_ingest

uv run --directory kb cyberkb pack \
  --run-dir "$WORK_DIR/runs/$RUN_ID" --out-dir "$PACKAGES_DIR" \
  --version "$VERSION" --sources "$SOURCES_TOML"

uv run --directory kb cyberkb validate --package "$PKG_DIR" --full

TOKEN="$(uv run --directory kb python -c 'import secrets; print(secrets.token_hex(24))')"
PORT="$(uv run --directory kb python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')"

KB_DATA_DIR="$DATA_DIR" \
KB_PACKAGE_DIR="$PKG_DIR" \
KB_PORT="$PORT" \
KB_AUTH_TOKEN="$TOKEN" \
SILICONFLOW_API_KEY="$SILICONFLOW_API_KEY" \
  uv run --directory kb python -m cyberkb serve >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!
for _ in 1 2 3 4 5 6 7 8 9 10; do
  SERVER_CHILD_PIDS="$(pgrep -P "$SERVER_PID" 2>/dev/null | tr '\n' ' ' || true)"
  if [ -n "${SERVER_CHILD_PIDS// /}" ] || ! kill -0 "$SERVER_PID" 2>/dev/null; then
    break
  fi
  sleep 0.1
done

if ! HEALTH_JSON="$(uv run --directory kb python - "$PORT" "$VERSION" <<'PY'
import json
import sys
import time
import urllib.request

port = int(sys.argv[1])
expected_version = sys.argv[2]
deadline = time.monotonic() + 90.0
last = "no response"
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/healthz", timeout=2
        ) as response:
            body = json.loads(response.read().decode("utf-8"))
            if (
                response.status == 200
                and body.get("ready") is True
                and body.get("kb_version") == expected_version
            ):
                print(json.dumps(body, ensure_ascii=False))
                sys.exit(0)
            last = f"unexpected payload status={response.status}"
    except Exception as exc:  # noqa: BLE001 - polling wrapper
        last = type(exc).__name__
    time.sleep(0.5)
print(f"healthz not ready within timeout: {last}", file=sys.stderr)
sys.exit(1)
PY
)"; then
  echo "live_smoke: server did not become healthy; redacted log follows" >&2
  if [ -f "$SERVER_LOG" ]; then
    KB_SMOKE_LOG="$SERVER_LOG" \
    KB_SMOKE_REDACT_TOKEN="$TOKEN" \
    KB_SMOKE_REDACT_KEY="${SILICONFLOW_API_KEY:-}" \
      uv run --directory kb python - <<'PY' >&2 || true
import os
import sys

text = open(
    os.environ["KB_SMOKE_LOG"], encoding="utf-8", errors="replace"
).read()
for name in ("KB_SMOKE_REDACT_TOKEN", "KB_SMOKE_REDACT_KEY"):
    value = os.environ.get(name, "")
    if value:
        text = text.replace(value, "[REDACTED]")
sys.stderr.write(text[-8000:])
PY
  fi
  exit 1
fi
echo "live_smoke: healthz $HEALTH_JSON"

KB_SMOKE_MCP_URL="http://127.0.0.1:$PORT/mcp" \
KB_SMOKE_TOKEN="$TOKEN" \
  uv run --directory kb python - <<'PY'
import asyncio
import json
import os

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

EXPECTED_TOOLS = [
    "kb_bug",
    "kb_get",
    "kb_list_sources",
    "kb_search",
    "kb_stats",
]


async def run() -> None:
    url = os.environ["KB_SMOKE_MCP_URL"]
    token = os.environ["KB_SMOKE_TOKEN"]
    async with httpx2.AsyncClient(
        headers={"Authorization": f"Bearer {token}"}
    ) as client:
        async with streamable_http_client(
            url, http_client=client
        ) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools_result = await session.list_tools()
                names = sorted(tool.name for tool in tools_result.tools)
                if names != EXPECTED_TOOLS:
                    raise SystemExit(f"unexpected tool list: {names}")

                stats_result = await session.call_tool("kb_stats", {})
                if stats_result.is_error:
                    raise SystemExit("kb_stats returned a tool error")
                stats = json.loads(stats_result.content[0].text)

                search_result = await session.call_tool(
                    "kb_search", {"query": "MITRE ATT&CK", "top_k": 3}
                )
                if search_result.is_error:
                    raise SystemExit("kb_search returned a tool error")
                search = json.loads(search_result.content[0].text)

                print(
                    "live_smoke: mcp "
                    + json.dumps(
                        {
                            "tools": names,
                            "kb_version": stats.get("kb_version"),
                            "chunks": stats.get("counts", {}).get("chunks"),
                            "hits": len(search.get("hits", [])),
                            "degraded": [
                                item.get("code")
                                for item in search.get("degraded", [])
                            ],
                        },
                        ensure_ascii=False,
                    )
                )


asyncio.run(run())
PY

echo "live_smoke: OK version=$VERSION"
