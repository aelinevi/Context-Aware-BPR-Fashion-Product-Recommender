@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo Jalankan 1_JALANKAN_FASHIONLAB.bat dahulu.
 pause
 exit /b 1
)
set "TA_ROOT=E:\TA"
set /p "TA_ROOT=Folder TA (default E:\TA): "
.venv\Scripts\python.exe prepare_assets.py --root "%TA_ROOT%"
pause
