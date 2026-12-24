#!/usr/bin/env bash
# The caller fetches research/emu-gen3 once. Leave the developer's working tree untouched.
set -euo pipefail
{
repo="$HOME/emu"
sha=$(git -C "$repo" rev-parse 'FETCH_HEAD^{commit}')
mode=${1:-}
# The published Round 5 launcher must keep resuming the original training
# directory even when an audit or viewer change advances the branch.
if [[ "$mode" == audit ]]; then
    # Already downloaded Free-736 audit launchers need their original tools.
    sha=1e8ba1bf182956c1927afbbec68118d6fbeec9ae
elif [[ "$mode" == run ]]; then
    sha=c97363d5e1efb64d826e701bb1ca765f53572ee0
elif [[ "$mode" == valley ]]; then
    # Keep resuming the natural-edge study across viewer updates.
    sha=8e4284aa109105b76ef8795171c54703437b66cb
elif [[ "$mode" == texture ]]; then
    # Preserve the original paired study and its existing checkpoints.
    sha=e77cece2c51c36f449c64058927de0d1ef7f3af9
elif [[ "$mode" != view && "$mode" != export ]]; then
    echo "Expected valley, view or export" >&2
    exit 2
fi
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
if [[ "$mode" == export ]]; then
    "$python" -u -m scripts.export_texture
    folder="$HOME/emu-data/studies/gen3-8e4284aa1091-valley/SEND-THIS"
elif [[ "$mode" == view || "$mode" == audit ]]; then
    if [[ -s "$HOME/.nvm/nvm.sh" ]]; then
        set +u
        source "$HOME/.nvm/nvm.sh"
        nvm use --silent || nvm install
        set -u
    fi
    cd emu/viewer_src
    [[ -x node_modules/.bin/vite ]] || npm ci --no-audit --no-fund
    if [[ "$mode" == view ]]; then npm run build:lab; fi
    cd "$dir"
    if [[ "$mode" == view ]]; then exec "$python" -u -m scripts.candidate; fi
    "$python" -u -m scripts.transfer_audit
    folder="$HOME/emu-data/studies/transfer-${sha:0:12}/SEND-THIS"
    test -s "$folder/EMU-transfer-audit.zip"
else
    "$python" -u -m scripts.gen3 "$mode"
    suffix=""
    if [[ "$mode" == texture || "$mode" == valley ]]; then suffix="-$mode"; fi
    folder="$HOME/emu-data/studies/gen3-${sha:0:12}$suffix/SEND-THIS"
    test -s "$folder/EMU-gen3-summary.zip"
fi
if command -v explorer.exe >/dev/null && command -v wslpath >/dev/null; then
    explorer.exe "$(wslpath -w "$folder")" || true
fi
} </dev/null
