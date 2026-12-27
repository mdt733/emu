@echo off
setlocal
title EMU Mini - Round Rhythm Pace
echo Round Rhythm - 3 continuations, 576 worlds each, 226,492,416 new steps.
wsl.exe -- bash -lc "set -eo pipefail; cd ~/emu; git fetch --no-tags https://github.com/mdt733/emu.git refs/heads/research/mini-round-pace; git show FETCH_HEAD:research/mini/pace.sh | bash -s"
if errorlevel 1 (
  echo Mini stopped. See the error above. Reopen to resume a saved block.
  pause
  exit /b 1
)
echo Mini complete. Share Pace-results.zip from the folder shown above.
pause
