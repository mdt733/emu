@echo off
setlocal
title EMU Mini - Darwin
echo Cold start - 12 designs, 5 specialists, 920,125,440 steps.
wsl.exe -- bash -lc "set -eo pipefail; cd ~/emu; git fetch --no-tags https://github.com/mdt733/emu.git refs/heads/research/mini-darwin; git show FETCH_HEAD:research/mini/darwin.sh | bash -s"
if errorlevel 1 (
  echo Mini stopped. See the error above. Reopen to resume a saved block.
  pause
  exit /b 1
)
echo Mini complete. Share Darwin-results.zip from the folder shown above.
pause
