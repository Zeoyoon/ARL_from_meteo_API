#!/usr/bin/env bash
# Rebuild the tested ARL dependencies after unpacking on Linux x86_64.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "This lockfile targets Linux x86_64 only." >&2
    exit 1
fi
for tool in uv micromamba; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
for path in .venv .venv312 .eccodes; do
    if [[ -e $path || -L $path ]]; then
        echo "Refusing to replace existing $here/$path; use a fresh extraction." >&2
        exit 1
    fi
done

uv python install 3.10.20 3.12.13
uv venv --python 3.10.20 .venv
uv pip sync --python .venv/bin/python requirements-py310.txt
uv venv --python 3.12.13 .venv312
uv pip sync --python .venv312/bin/python requirements-py312.txt
micromamba create -y -p "$here/.eccodes" -f eccodes-explicit-linux-64.txt
bash build_converters.sh

echo "Rebuilt. Check with: .venv/bin/python -m unittest test_arl -q"
