@echo off
setlocal
title EMU Gen3 - Transfer audit
echo Free-736 and Coach-735. GPU exam and browser comparison. No training.
wsl.exe -- bash -lc "set -eo pipefail; cd ~/emu; git fetch --no-tags https://github.com/mdt733/emu.git refs/heads/research/emu-gen3; git show FETCH_HEAD:scripts/windows_gen3.sh | bash -s -- audit"
if errorlevel 1 (
  echo Gen3 stopped. See the error above.
  pause
  exit /b 1
)
echo Upload EMU-transfer-audit.zip from SEND-THIS.
pause
