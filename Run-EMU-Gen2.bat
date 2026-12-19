@echo off
setlocal
title EMU Gen2 - Run
echo Train one learner or resume this revision. 193,462,272 world steps plus exams.
wsl.exe -- bash -lc "set -eo pipefail; cd ~/emu; git fetch --no-tags https://github.com/mdt733/emu.git refs/heads/main; git show FETCH_HEAD:scripts/windows_gen2.sh | bash -s -- train"
if errorlevel 1 (
  echo EMU stopped. See the error above.
  pause
  exit /b 1
)
echo Upload EMU-qualification-summary.zip from SEND-THIS.
pause
