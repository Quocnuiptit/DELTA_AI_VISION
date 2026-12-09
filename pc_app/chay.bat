@echo off
rem Bam dup = chay giao dien pc_app. Module AI that (ai_delta) dung code o thu muc cha (repo DELTA_AI_VISION).
rem Gia lap khong can model/camera:  chay.bat --ai ai_gia      Cua so thuong: bo --fullscreen trong dong cuoi.
rem Lan dau: tao ..\.venv (Python 3.13) va cai requirements_ai.txt + requirements.txt (~1 GB, can Internet).
cd /d "%~dp0"
set "PY=..\.venv\Scripts\python.exe"

if not exist "%PY%" (
  echo Tao moi truong ..\.venv bang Python 3.13 ...
  py -3.13 -m venv ..\.venv
  if errorlevel 1 (
    echo LOI: khong tao duoc .venv. Cai Python 3.13 tu python.org ^(tick "py launcher"^) roi chay lai.
    pause
    exit /b 1
  )
)

if not exist "..\.venv\.da_cai_pc_app" (
  echo Cai thu vien lan dau - co the mat 5-15 phut ...
  "%PY%" -m pip install --upgrade pip
  "%PY%" -m pip install -r requirements_ai.txt -r requirements.txt
  if errorlevel 1 (
    echo LOI: cai thu vien that bai. Kiem tra Internet roi chay lai chay.bat.
    pause
    exit /b 1
  )
  echo ok> "..\.venv\.da_cai_pc_app"
)

if not exist "..\weights\checkpoint_best_ema.pth" (
  echo CANH BAO: chua co ..\weights\checkpoint_best_ema.pth ^(xin file model tu nhom^).
  echo           Van chay thu duoc giao dien gia lap: chay.bat --ai ai_gia
)

"%PY%" main.py --fullscreen %*
pause
