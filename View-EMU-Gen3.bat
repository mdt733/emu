@echo off
setlocal
title EMU Gen3 - Terrain Lab
echo Terrain Lab - Keep this window open. Viewer at http://127.0.0.1:8766/lab.html
wsl.exe -- bash -lc "set -eo pipefail; cd ~/emu; git fetch --no-tags https://github.com/mdt733/emu.git refs/heads/research/emu-gen3; git show FETCH_HEAD:scripts/windows_gen3.sh | bash -s -- view"
if errorlevel 1 (
  echo Gen3 stopped. See the error above.
  pause
  exit /b 1
)
pause
