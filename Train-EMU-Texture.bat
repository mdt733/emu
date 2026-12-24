@echo off
setlocal
title EMU Gen3 - Physical texture study
echo Long GRU from scratch. Matched smooth and textured PPO, then independent exams.
wsl.exe -- bash -lc "set -eo pipefail; cd ~/emu; git fetch --no-tags https://github.com/mdt733/emu.git refs/heads/research/emu-gen3; git show FETCH_HEAD:scripts/windows_gen3.sh | bash -s -- texture"
if errorlevel 1 (
  echo Gen3 stopped. See the error above.
  pause
  exit /b 1
)
echo Upload EMU-gen3-summary.zip from SEND-THIS.
pause
