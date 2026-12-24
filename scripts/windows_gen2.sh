#!/usr/bin/env bash
# The caller fetches main once. Leave the developer's working tree untouched.
set -euo pipefail
{
repo="$HOME/emu"
sha=$(git -C "$repo" rev-parse 'FETCH_HEAD^{commit}')
dir="$HOME/.local/share/emu-gen2/checkouts/$sha"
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
echo "EMU Gen2 main $sha"
case "${1:-}" in
    view)
        if [[ -s "$HOME/.nvm/nvm.sh" ]]; then
            source "$HOME/.nvm/nvm.sh"
            nvm use --silent
        fi
        "$python" -m emu.cli viewer showcase/gen2/champion.emupolicy --no-open
        ;;
    train) "$python" -u -m scripts.school run ;;
    *) echo "Expected view or train"; exit 2 ;;
esac
} </dev/null
