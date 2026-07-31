@echo off
setlocal
cd /d "%~dp0"

set "WORKBENCH_PYTHON=%CD%\.venv\Scripts\python.exe"

if not exist "%WORKBENCH_PYTHON%" (
  echo.
  echo First-time setup: creating a private Python environment...
  where py >nul 2>nul
  if %errorlevel% equ 0 (
    py -3 -m venv ".venv"
  ) else (
    where python >nul 2>nul
    if not %errorlevel% equ 0 (
      echo Python 3 was not found. Install Python from https://www.python.org/
      echo and then run this file again.
      pause
      exit /b 1
    )
    python -m venv ".venv"
  )
  if not exist "%WORKBENCH_PYTHON%" (
    echo The Python environment could not be created.
    pause
    exit /b 1
  )
  echo Installing the workbench requirements...
  "%WORKBENCH_PYTHON%" -m pip install --disable-pip-version-check -r requirements.txt
  if not %errorlevel% equ 0 (
    echo Package installation did not complete.
    pause
    exit /b 1
  )
)

echo.
echo Starting GCxGC Chemical Insight Workbench - Public Release 1.2.0...
echo Keep this window open while using the workbench.
echo Close this window to stop the local server.
echo.

start "" powershell.exe -NoProfile -WindowStyle Hidden -Command "$health='http://127.0.0.1:8518/_stcore/health'; for($attempt=0; $attempt -lt 90; $attempt++){ try { $response=Invoke-WebRequest -UseBasicParsing -Uri $health -TimeoutSec 1; if($response.StatusCode -eq 200){ Start-Process 'http://localhost:8518'; exit } } catch {}; Start-Sleep -Milliseconds 500 }"

"%WORKBENCH_PYTHON%" -m streamlit run app.py --server.port 8518 --server.address 127.0.0.1
endlocal
