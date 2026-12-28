@echo off
setlocal
title EMU Mini - Preview Endurance
echo Round Rhythm - 6 continuations, 576 worlds each, 679,477,248 new steps.
wsl.exe -- bash -lc "set -eo pipefail; cd ~/emu; git fetch --no-tags https://github.com/mdt733/emu.git refs/heads/research/mini-endurance; git show FETCH_HEAD:research/mini/endurance.sh | bash -s"
if errorlevel 1 (
  echo Mini stopped. See the error above. Reopen to resume a saved block.
  pause
  exit /b 1
)
echo Mini complete. Share Endurance-results.zip from the folder shown above.
pause
