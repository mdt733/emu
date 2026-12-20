#!/usr/bin/env bash
# The caller fetches research/emu-gen3 once. Leave the developer's working tree untouched.
set -euo pipefail
{
repo="$HOME/emu"
sha=$(git -C "$repo" rev-parse 'FETCH_HEAD^{commit}')
dir="$HOME/.local/share/emu-gen3/checkouts/$sha"
python="$repo/.venv/bin/python"
[[ -x "$python" ]] || { echo "Missing $python. See docs/INSTALL.md."; exit 1; }
if [[ ! -d "$dir" ]]; then
    mkdir -p "$(dirname "$dir")"
    git -C "$repo" worktree add --detach "$dir" "$sha"
fi
cd "$dir"
[[ "$(git rev-parse HEAD)" == "$sha" && -z "$(git status --porcelain)" ]] || {
    echo "Unexpected local changes in $dir. Leaving them untouched."
    exit 1
}
export PYTHONPATH="$dir"
echo "EMU Gen3 $sha"
"$python" -u -m scripts.gen3 run
folder="$HOME/emu-data/studies/gen3-${sha:0:12}/SEND-THIS"
test -s "$folder/EMU-gen3-summary.zip"
if command -v explorer.exe >/dev/null && command -v wslpath >/dev/null; then
    explorer.exe "$(wslpath -w "$folder")" || true
fi
} </dev/null
