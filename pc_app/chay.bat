@echo off
rem Bam dup = chay giao dien pc_app. Module AI that (ai_delta) dung code o thu muc cha (repo DELTA_AI_VISION).
rem Gia lap khong can model/camera:  chay.bat --ai ai_gia      Cua so thuong: bo --fullscreen trong dong cuoi.
rem Model: YOLO11s-seg V7 mac dinh (weights\yolo11s_seg_v7.pt). RF-DETR: chay.bat --model rfdetr
rem Lan dau: tao ..\.venv (Python 3.13) va cai requirements_ai.txt + requirements.txt (~1 GB, can Internet).
rem Doi danh sach thu vien -> doi ten file danh dau .da_cai_pc_app_vN de may da cai tu cai bo sung.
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

if not exist "..\.venv\.da_cai_pc_app_v2" (
  echo Cai thu vien lan dau - co the mat 5-15 phut ...
  "%PY%" -m pip install --upgrade pip
  "%PY%" -m pip install -r requirements_ai.txt -r requirements.txt
  if errorlevel 1 (
    echo LOI: cai thu vien that bai. Kiem tra Internet roi chay lai chay.bat.
    pause
    exit /b 1
  )
  echo ok> "..\.venv\.da_cai_pc_app_v2"
)

if not exist "..\weights\yolo11s_seg_v7.pt" (
  echo CANH BAO: chua co ..\weights\yolo11s_seg_v7.pt ^(xin file model tu nhom^).
  echo           Van chay thu duoc giao dien gia lap: chay.bat --ai ai_gia
)

"%PY%" main.py --fullscreen %*
pause
