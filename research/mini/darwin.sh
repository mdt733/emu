#!/usr/bin/env bash
set -euo pipefail
{
repo="$HOME/emu"
python="$repo/.venv/bin/python"
[[ -x "$python" ]] || { echo "Missing EMU GPU environment in $repo/.venv"; exit 1; }
sha=$(git -C "$repo" rev-parse 'FETCH_HEAD^{commit}')
dir="$HOME/.local/share/emu-mini/$sha"
if [[ ! -d "$dir" ]]; then
    mkdir -p "$(dirname "$dir")"
    git -C "$repo" worktree add --detach "$dir" "$sha"
fi
cd "$dir"
[[ "$(git rev-parse HEAD)" == "$sha" && -z "$(git status --porcelain)" ]] || {
    echo "Unexpected local changes in $dir. Leaving them untouched."
    exit 1
}
echo "EMU Mini $sha"
echo "Cold start. 920,125,440 training steps."
cd research/mini
hash=$(cat bench.py world.py learn.py train.py pace.py endurance.py darwin.py | sha256sum)
folder="$HOME/emu-data/studies/darwin-gpu-${hash:0:12}-2701"
echo "Results in $folder"
"$python" -u darwin.py
test -s "$folder/Darwin-results.zip"
if command -v explorer.exe >/dev/null && command -v wslpath >/dev/null; then
    explorer.exe "$(wslpath -w "$folder")" || true
fi
} </dev/null
