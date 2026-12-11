#!/usr/bin/env bash
# Release disconnected notebook kernels so restricted Symbolica instances do not linger.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -eq 0 ]]; then set -- notebooks; fi
uv run --all-extras marimo edit --session-ttl 30 --watch "$@"
