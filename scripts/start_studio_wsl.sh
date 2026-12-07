#!/usr/bin/env bash
# Always run the latest Studio from a separate, source-pinned checkout.
set -euo pipefail
repo="${1:-$HOME/emu}"
case "$(git -C "$repo" remote get-url origin)" in
  https://github.com/mdt733/emu|https://github.com/mdt733/emu.git|git@github.com:mdt733/emu.git|ssh://git@github.com/mdt733/emu.git) ;;
  *) echo "Not the trusted EMU origin" >&2; exit 1 ;;
esac
git -C "$repo" fetch --no-tags origin refs/heads/research/ks150-live-skill-school-v1
sha="$(git -C "$repo" rev-parse 'FETCH_HEAD^{commit}')"
dir="$HOME/.local/share/emu-studio/ui-checkouts/$sha"
mkdir -p "$(dirname "$dir")"
if [[ ! -d "$dir" ]]; then git -C "$repo" worktree add --detach "$dir" "$sha"; fi
[[ "$(git -C "$dir" rev-parse HEAD)" == "$sha" && -z "$(git -C "$dir" status --porcelain)" ]] || { echo "Studio checkout is not clean/pinned" >&2; exit 1; }
cd "$dir"
exec "$repo/.venv/bin/python" -m scripts.studio --repo "$repo"
