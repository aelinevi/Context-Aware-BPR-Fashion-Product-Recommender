@echo off
cd /d "%~dp0"
call _cari_python.bat
%PY% server.py
pause
