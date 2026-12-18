@echo off
setlocal
title EMU Gen2 - training and paired research
wsl.exe -- bash -lc "set -eo pipefail; cd ~/emu; git fetch --no-tags https://github.com/mdt733/emu.git refs/heads/research/emu-gen2; git show FETCH_HEAD:scripts/run_gen2.sh | bash -s"
if errorlevel 1 (
  echo Gen2 stopped. See the error above. Rerun to resume the same version.
  pause
  exit /b 1
)
echo Gen2 results verified.
pause
