@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  where py >nul 2>&1
  if errorlevel 1 (
    python -m venv .venv
  ) else (
    py -3 -m venv .venv
  )
  if errorlevel 1 goto fail
)
.venv\Scripts\python.exe -c "import numpy,pandas,streamlit" >nul 2>&1
if errorlevel 1 (
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  if errorlevel 1 goto fail
)
.venv\Scripts\python.exe -m streamlit run app.py --server.port 8503
pause
exit /b 0
:fail
echo Gagal menyiapkan Python. Pastikan Python 3.10+ tersedia dan koneksi instalasi aktif.
pause
exit /b 1
