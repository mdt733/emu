@echo off
setlocal
title EMU Gen2 - View
echo Watch Coach-735 at http://127.0.0.1:8765/ when the server is ready
wsl.exe -- bash -lc "set -eo pipefail; cd ~/emu; git fetch --no-tags https://github.com/mdt733/emu.git refs/heads/main; git show FETCH_HEAD:scripts/windows_gen2.sh | bash -s -- view"
if errorlevel 1 (
  echo EMU stopped. See the error above.
  pause
  exit /b 1
)
pause
