#!/usr/bin/env bash
# Install the published Symbolica wheel, notebook tools and development checks.
set -euo pipefail
cd "$(dirname "$0")/.."

sync_args=(--all-extras)

# The retired custom host also owns symbolica.core; remove it before syncing.
if [[ -x .venv/bin/python ]] && uv pip show --python .venv/bin/python oneloop-symbolica-host >/dev/null 2>&1; then
    uv pip uninstall --python .venv/bin/python oneloop-symbolica-host
    sync_args+=(--reinstall-package symbolica)
fi
uv sync "${sync_args[@]}"
