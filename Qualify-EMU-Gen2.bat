@echo off
setlocal
title EMU Gen2 - frozen qualification
wsl.exe -- bash -lc "set -eo pipefail; cd ~/emu; git fetch --no-tags https://github.com/mdt733/emu.git refs/heads/research/emu-gen2-qualification; git show FETCH_HEAD:scripts/run_gen2.sh | bash -s -- --qualify"
if errorlevel 1 (
  echo Gen2 stopped. See the error above. Rerun to resume the same version.
  pause
  exit /b 1
)
echo Evaluation finished. Read report.md for the decision.
pause
