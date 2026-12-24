@echo off
setlocal
title EMU Gen3 - Texture export
echo Texture export - Exporting the reviewed checkpoint. No training.
wsl.exe -- bash -lc "set -eo pipefail; cd ~/emu; git fetch --no-tags https://github.com/mdt733/emu.git refs/heads/main; git show FETCH_HEAD:scripts/windows_gen3.sh | bash -s -- export"
if errorlevel 1 (
  echo Gen3 stopped. See the error above.
  pause
  exit /b 1
)
pause
