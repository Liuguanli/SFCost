#!/usr/bin/env bash
# One-command macOS / Linux smoke & full experiment runner.
# Usage:
#   ./scripts/run_unix.sh smoke
#   ./scripts/run_unix.sh full
set -euo pipefail

MODE="${1:-smoke}"
shift || true
if [[ $# -gt 0 && "$1" != -* ]]; then
  WORKSPACE="$1"
  shift
else
  WORKSPACE="artifacts/devbox_workspace"
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Auto-detect JDK 17 on macOS Homebrew if JAVA_HOME is unset
if [[ -z "${JAVA_HOME:-}" ]] && command -v brew >/dev/null 2>&1; then
  BREW_JDK="$(brew --prefix openjdk@17 2>/dev/null || true)"
  if [[ -n "$BREW_JDK" && -d "$BREW_JDK/libexec/openjdk.jdk/Contents/Home" ]]; then
    export JAVA_HOME="$BREW_JDK/libexec/openjdk.jdk/Contents/Home"
    export PATH="$JAVA_HOME/bin:$PATH"
  fi
fi

PYTHON_BIN="python3"
if [[ -x "$ROOT/sfc_crossings_lib/.venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT/sfc_crossings_lib/.venv/bin/python"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT/.venv/bin/python"
else
  python3 -m venv "$ROOT/.venv"
  PYTHON_BIN="$ROOT/.venv/bin/python"
  "$PYTHON_BIN" -m pip install --upgrade pip
  "$PYTHON_BIN" -m pip install -r requirements-dev.txt
fi

exec "$PYTHON_BIN" -B -m tools.eval_devbox_suite run --mode "$MODE" --workspace "$WORKSPACE" "$@"
