# CLAUDE.md (pc_app)

`pc_app/` is the PySide6 desktop GUI that operators use. It opens the STM32 COM port and runs an "AI module" in a background thread. By default that module is the vision code in the parent folder (the `DELTA_AI_VISION` repo root), imported as a library. Read [../CLAUDE.md](../CLAUDE.md) for the vision side. Its working rules apply here too: reply in Vietnamese, don't open the webcam or a serial port and don't install packages without permission, and never invent protocol details, ports, baud rates or robot coordinates. The setup guide for teammates is [../HUONG_DAN_CAI_DAT.md](../HUONG_DAN_CAI_DAT.md).

## Commands (Windows, from `pc_app/`)

```powershell
.\chay.bat                    # double-click entry point: first run creates ..\.venv with `py -3.13`, installs requirements_ai.txt + requirements.txt (marker ..\.venv\.da_cai_pc_app_v2); runs main.py --fullscreen
.\chay.bat --ai ai_gia        # same, with the simulated AI module (no model/camera needed)
.\chay.bat --model rfdetr     # real AI with RF-DETR instead of the default YOLO11s-seg V7
..\.venv\Scripts\python main.py                 # windowed; default module ai_delta
..\.venv\Scripts\python main.py --ai ai_gia --fullscreen   # Esc leaves fullscreen
..\.venv\Scripts\python ai_gia.py               # run the fake module alone in a cv2 window (s=START, x=STOP, h=HOME, q=quit)
```

pc_app and the vision code share one interpreter, the repo-root `.venv` (Python 3.13.9). `requirements_ai.txt` pins the vision stack (torch CPU, rfdetr, ultralytics…), and `requirements.txt` pins the GUI deps. pc_app has no tests and no linter; the repo tests (`python -m unittest discover -s tests` from the root) cover the vision side only. Session logs go to `pc_app/logs/nhat_ky_<time>.txt`, and pick logs to `../logs/picks_*.csv`.

## Architecture

**Pluggable AI module.** `main.py --ai <name>` imports `<name>.py` and uses its `ModuleAI` class. The contract:
- `__init__(cam_index=0)`: may take seconds (model load, camera open). It runs inside the AI thread.
- `xu_ly() -> (anh, chuoi)`: one pipeline step. `anh` is a BGR frame or `None`. `chuoi` holds newline-separated command lines for the STM32, or `""`.
- `lenh(ten)`: `ten` is HOME, START or STOP. It may return its own ACK string; otherwise the GUI assumes `"ACK <ten>"`.
- `nhan_tu_stm32(dong)` (optional): every line received from the STM32.
- `dong()`: release resources.
- Optional class attributes: `ten` (display name), `ket_thuc_dong` (line terminator sent to the STM32, default `"\n"`), `cho_ack_s` (ACK timeout, default 2 s).

**Threads in [main.py](main.py):**
- `AiWorker` (QThread) constructs the module, then loops: drain its own command queue (`ai.lenh` / `ai.nhan_tu_stm32`), call `xu_ly()`, emit signals.
- `SerialReader` (QThread) splits UART bytes on CR or LF into a `queue.Queue`.
- The GUI thread drains that queue every 20 ms (`_xu_ly_hang_doi`) and checks ACK timeouts.

**Single in-flight command queue (`xep_lenh` / `_xu_ly_tiep` / `_nhan_ack`).** Only one command is pending at a time. It waits for ACKs from every party it was sent to (`"STM32"`, `"AI"`, or both), up to `cho_ack_s`. On timeout the GUI logs an error and drops the command, without resending, to avoid a double pick. STOP clears the queue and goes first. The AI's ACK timer doesn't start until the module reports `san_sang` (loaded).

The firmware protocol is [../docs/LOG_PHAN_HOI_LENH_UART.md](../docs/LOG_PHAN_HOI_LENH_UART.md). `PHAN_HOI_STM32` maps each command the PC sends to the reply that acknowledges it, and `HAN_CHO_STM32_S` sets a 30 s timeout for HOME and 2 s for STOP. An `ERR ...` line fails the pending command at once.

Routing:
- AI output `TRON|VUONG|TAMGIAC x y` or a bare `STOP` goes to the STM32, which acknowledges with `ACK PICK` or `QUEUED`. Any other AI line is logged and ignored.
- GUI buttons `btnStart` / `btnStop` / `btnHome` go through `bam_nut(ten, "giao_dien")`:
  - STOP and HOME go to both the STM32 and the AI.
  - START is handled by `_start_giao_dien`, because the firmware has no START command. If the robot is paused after STOPPED and is not holding a part, the PC sends `CANCEL` together with AI START. If it is holding a part (or a MOVE/HOME was interrupted), the PC sends `RESUME`, and AI START is queued only after `DONE PICK` / `DONE MOVE` / `READY` (`cho_robot_ranh`).
  - START is disabled in camera-only mode, until the AI is ready, when `ai.co_robot` is false, and while the calibration check is not OK.
- Physical buttons are handled by the firmware itself; the PC infers them from lines it did not ask for:
  - `STOPPED ...` means the STOP button;
  - `[RESUME] ...` means the START button;
  - a first `[HOME] ...` line means the HOME button.

  In each case the PC only tells the AI. A one-word `HOME`/`START`/`STOP` line (old firmware) is still accepted.
- The position display reads `tip=(x, y, z)` from `READY` / `DONE ...` / `STOPPED` lines, and also accepts old `VITRI x y [z]` lines. `ACK PICK` also contains `tip=`, but that is the target, so it is ignored.
- The AI may have two pick commands on the robot (one running, one `QUEUED`; `PickManager.pipeline_depth`). The STM32 `ACK PICK` printed when the queued one starts is unsolicited and harmless.
- Counters increment on `DONE PICK`, for the oldest shape in `hinh_cho_dem` (a FIFO of sent pick shapes). An `ERR` answering a pick drops that shape; `STOPPED` keeps only the running one; `[CANCEL]`, `READY` and an unsolicited `ERR` clear it. `DONE PLACE`, `DONE UP` and `DONE SORT` don't count.
- Every STM32 line except `> ...` echoes and VITRI is forwarded to `ai.nhan_tu_stm32`. `ai.trang_thai()`, if present, feeds `lblTrangThaiAI`.

The last entry of the port combo, "Không dùng COM – chỉ thử camera" (`KHONG_COM`), connects with a dummy `_KhongCom` port: camera and AI run, and `gui_stm32` sends nothing. Connecting automatically queues HOME. Disconnecting, or closing the window while connected, first sends HOME and waits for its ACK or a timeout, then closes the port.

**[ai_delta.py](ai_delta.py)** wraps the vision code and must never modify its files at runtime (except an operator-approved calibration fix, below).
- The vision path is the parent folder of `pc_app`, or the `DELTA_AI_VISION` environment variable if set. The model is `ModuleAI.model` (default `src.models.DEFAULT_MODEL` = `yolo`; `main.py --model rfdetr` / `chay.bat --model rfdetr` switches). `__init__` refuses to start without that model's file. `chay.bat` checks a marker `..\.venv\.da_cai_pc_app_v2`: bump the suffix whenever the requirements change, so machines that already installed get the new packages.
- It calls the vision project's own `build_session("serial", ...)` with `confirm=lambda _: "YES"` and a `serial_factory` that returns `_CongAo`, a fake serial port. Whatever `PickManager`'s `SerialLink` writes lands in `_CongAo.ra` and comes back as `chuoi`. STM32 lines are pushed into `_CongAo.vao`.
- The wire format, ACK/DONE/QUEUED regexes, `line_ending` (CR) and `ack_timeout_s` all come from `config/robot_config.json` → `protocol`.
- If `build_session` raises `RobotSessionError` (missing calibration, ROI or config), the module runs detection-only and draws the warning on the image.
- Button semantics (shared by physical and GUI buttons): START clears an E-STOP and turns auto on. STOP calls `emergency_stop`. HOME turns auto off and cancels the active job without latching an E-STOP. While a button is handled, `_CongAo.nuot` swallows `PickManager`'s own writes, because the GUI already sends that command.
- It reaches into vision internals: `tracker.tracks`, `Track.observed_this_update`, `Visualizer._draw_tracks` / `draw_robot_overlay`, and `PickManager.targets`, `pending`, `robot_busy`, `track_tags()`, `status_lines()`, `zones`, `active`, `auto`, `paused`, `estopped`, `ack_timeout_s`, `roi`, `transform.robot_to_pixel`. Renaming any of these in `src/` breaks the GUI.

**Calibration check.** `ai_delta` reuses `CalibrationChecker` from `../src/main.py` (algorithm in `../src/calib_check.py`).
- It runs once about 1.5 s after the first frame, and again whenever the GUI button `btnKiemTraHC` calls `goi_ham("yeu_cau_kiem_tra")`.
- `PickManager.calibration_gate` blocks picks until the result is OK. On FIX, `btnApDungHC` calls `ap_dung_hieu_chinh`, which writes `homography.json` and `points.json` (backups go to `calibration/history/*_check`), reloads the session transform and moves the origin dot.
- `ai.hieu_chuan()` returns `{"ma": OK|FIX|BLOCK|DANG|CHUA|BO_QUA, "chu", "ap_dung", "t"}`. It feeds `lblHieuChuan` and gates `btnStart`. The BLOCK texts are translated in `_ly_do_block`.
- `main.py --bo-kiem-tra-hieu-chuan` sets `ModuleAI.kiem_tra_hieu_chuan = False`; use it when the plate marks are erased.
- The ROI (`config/workspace_roi.json`) is in pixels and does not follow a fix.
- The operator procedure is in [HUONG_DAN_HIEU_CHUAN.md](HUONG_DAN_HIEU_CHUAN.md).
- To test without hardware, copy `src`, `config` and `calibration` (and `weights`) to a temp folder, point the `DELTA_AI_VISION` env var at it, and feed a saved frame (shifted with `cv2.warpAffine`) through a fake `USBCamera`. Never apply a fix to the real calibration in a test.

**Live preview ([camera_preview.py](camera_preview.py)).** Only for `ai_delta`, `AiWorker` replaces `ai.camera` with a `CameraPreview`. `CameraPreview` owns the device in its own thread and gives the AI the newest full-resolution frame. A separate 33 ms GUI timer shows every camera frame with the ROI polygon and robot origin, plus the latest detection overlay: tracks drawn on a black layer and copied in through a mask. The AI's rendered image is not shown in this mode. For other modules (`ai_gia`), the GUI shows the image `xu_ly()` returns.

**Conventions.** Identifiers and comments are in unaccented Vietnamese (ASCII). User-facing strings and logs are accented Vietnamese. Widget names (`cboCong`, `btnKetNoi`, `lblSoLuong`, ...) follow the user's design document, so keep them. `ghi(noi_dung, tren_man_hinh=...)` always writes to the log file, but writes to the on-screen log only when `tren_man_hinh` is given. `.bat` files must keep CRLF line endings (`.gitattributes`).
