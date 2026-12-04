@echo off
rem Back in Memories: double-click to start the viewer and open it in your browser.
rem The server runs inside WSL (Ubuntu-24.04). Close this window to stop it.
title Back in Memories
curl.exe -s -o nul http://localhost:8152/api/places && (
  echo The viewer is already running. Opening it...
  start "" http://localhost:8152/
  exit /b 0
)
set "HERE=%~dp0."
set "HERE=%HERE:\=/%"
for /f "usebackq delims=" %%p in (`wsl -d Ubuntu-24.04 -- wslpath -a "%HERE%"`) do set "ROOT=%%p"
if not defined ROOT (
  echo Could not start WSL Ubuntu-24.04. Open Ubuntu once from the Start menu, then try again.
  pause
  exit /b 1
)
echo Starting Back in Memories at http://localhost:8152/
echo Your browser opens in a moment. Close this window to stop the viewer.
wsl -d Ubuntu-24.04 -- env OPEN_BROWSER=1 bash "%ROOT%/scripts/serve.sh"
pause
