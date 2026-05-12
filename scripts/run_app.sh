#!/usr/bin/env bash
# Launch the worldcup-bayes Streamlit demo.
set -euo pipefail
cd "$(dirname "$0")/.."

# Resolve `uv` — try PATH first, then common per-user install locations,
# finally `python3 -m uv` if the package is importable. This makes the
# script work whether the user installed uv via shell installer, pipx,
# `pip install --user uv`, or Homebrew.
if command -v uv >/dev/null 2>&1; then
    UV=(uv)
elif [ -x "$HOME/.local/bin/uv" ]; then
    UV=("$HOME/.local/bin/uv")
elif [ -x "$HOME/Library/Python/3.11/bin/uv" ]; then
    UV=("$HOME/Library/Python/3.11/bin/uv")
elif command -v python3 >/dev/null 2>&1 && python3 -c 'import uv' 2>/dev/null; then
    UV=(python3 -m uv)
else
    echo "uv not found. Install with: pip install --user uv" >&2
    echo "or:                          curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi

exec "${UV[@]}" run streamlit run src/wcb/app.py "$@"
