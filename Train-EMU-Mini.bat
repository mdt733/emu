@echo off
setlocal
title EMU Mini - first steps
echo Perfect Leg Mini - 576 worlds, 150,994,944 steps, four exams.
wsl.exe -- bash -lc "set -eo pipefail; cd ~/emu; git fetch --no-tags https://github.com/mdt733/emu.git refs/heads/research/perfect-leg-mini; git show FETCH_HEAD:research/mini/windows.sh | bash -s"
if errorlevel 1 (
  echo Mini stopped. See the error above. Reopen to resume a saved block.
  pause
  exit /b 1
)
echo Mini complete. Share Mini-results.zip from the folder shown above.
pause
