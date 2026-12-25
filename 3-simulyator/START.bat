@echo off
chcp 65001 >nul
cd /d "%~dp0"
python okno\server.py %*
if errorlevel 1 type okno\ne_zapustilos.txt
pause
