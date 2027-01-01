@echo off
cd /d "%~dp0"
call _cari_python.bat
set "CKPT="
set /p "CKPT=Path lengkap checkpoint Recent180 (.npz): "
%PY% prepare_assets.py --root "E:\TA" --recent90 "%CKPT%" --output models_export_recent180
pause
