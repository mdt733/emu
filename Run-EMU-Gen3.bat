@echo off
setlocal
title EMU Gen3 - Trail pilot
echo Six PPO runs - 14,745,600 training steps plus matched exams.
echo Relaunching resumes this revision. Results open in Explorer when verified.
wsl.exe -- bash -lc "set -eo pipefail; cd ~/emu; git fetch --no-tags https://github.com/mdt733/emu.git refs/heads/research/emu-gen3; git show FETCH_HEAD:scripts/windows_gen3.sh | bash -s"
if errorlevel 1 (
  echo Gen3 stopped. See the error above.
  pause
  exit /b 1
)
echo Upload EMU-gen3-summary.zip from SEND-THIS.
pause
