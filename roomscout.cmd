@echo off
rem Room Scout: plug the phone in (USB debugging on), then double-click this. It opens the app on the phone and the live
rem page on the PC, and copies every recording into captures\live. Close this window to stop the link.
title Room Scout
cd /d "%~dp0"
start "" /min cmd /c "timeout /t 4 /nobreak >nul & start http://localhost:8161/"
python -u link\roomscout.py live
pause
