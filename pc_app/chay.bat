@echo off
rem Bam dup = chay giao dien (module AI: ai_delta -> ..\DELTA_AI_VISION). Module gia lap: chay.bat --ai ai_gia
cd /d "%~dp0"
if not exist ..\DELTA_AI_VISION\src\detector.py (
  echo CANH BAO: khong thay thu muc ..\DELTA_AI_VISION - dat thu muc AI canh thu muc pc_app.
)
if not exist .venv\Scripts\python.exe (
  echo Tao moi truong .venv lan dau bang Python 3.13 ...
  py -3.13 -m venv .venv
  .venv\Scripts\python -m pip install --use-feature=truststore -r requirements.txt
)
.venv\Scripts\python main.py --fullscreen %*
pause
