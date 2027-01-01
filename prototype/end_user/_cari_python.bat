@echo off
set "PY="
for %%P in ("%~dp0.venv\Scripts\python.exe" "E:\TA\.venv\Scripts\python.exe" "%USERPROFILE%\anaconda3\python.exe" "%USERPROFILE%\miniconda3\python.exe" "%LOCALAPPDATA%\anaconda3\python.exe" "%ProgramData%\anaconda3\python.exe" "%ProgramData%\miniconda3\python.exe") do if not defined PY if exist %%P set PY=%%P
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*" "%ProgramFiles%\Python3*") do if not defined PY if exist "%%D\python.exe" set PY="%%D\python.exe"
if not defined PY py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if defined PY goto ok
echo Python tidak ditemukan otomatis.
echo Di notebook TA jalankan: import sys; print(sys.executable)
set /p "P=Tempel path python.exe di sini: "
set PY="%P:"=%"
:ok
%PY% -c "import numpy" >nul 2>&1 || %PY% -m pip install -r "%~dp0requirements.txt"
echo Pakai Python: %PY%
