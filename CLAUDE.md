# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Windows webcam vision for a delta robot: an RF-DETR Seg Small model, fine-tuned by the user (V6), detects `circle`, `square` and `triangle` and reports mask centroids as pixel coordinates `(u, v)` on the original frame. The origin is the top-left, `u` increases to the right and `v` increases downward. The current stage only covers detection and display. Robot coordinates, calibration, STM32 serial communication and motion control are not implemented yet. The README is written in Vietnamese.

Hard constraints from the README:
- Class IDs are fixed: `0=circle`, `1=square`, `2=triangle` (`CLASS_NAMES` in [src/detector.py](src/detector.py)).
- The only weights are the user's checkpoint at `weights/checkpoint_best_ema.pth` (gitignored). Never download substitute or pretrained weights, and never train. `pretrain_weights` is pointed at this local file on purpose, so RF-DETR cannot fall back to a download.
- `rfdetr` is pinned to `==1.12.1`. PyTorch and TorchVision are installed separately to match the machine's CPU or CUDA setup and are not listed in `requirements.txt`.
- Install packages only into the project `.venv`, never into the global Python.

The operator GUI lives in [pc_app/](pc_app/). It is a PySide6 app that imports `src/` from this repo as a library and owns the STM32 COM port, and it has its own [pc_app/CLAUDE.md](pc_app/CLAUDE.md). Both share the repo-root `.venv`. The pinned versions are in `pc_app/requirements_ai.txt` and `pc_app/requirements.txt`, and `pc_app\chay.bat` creates the venv on first run. The teammate setup guide is [HUONG_DAN_CAI_DAT.md](HUONG_DAN_CAI_DAT.md). Renaming the `PickManager` or tracker attributes that `pc_app/ai_delta.py` reads breaks the GUI.

## Commands (PowerShell, from the project root, with `.venv` activated)

```powershell
python -m pip install -r requirements.txt           # after installing torch/torchvision manually
python -m src.main                                   # webcam inference
python -m src.main --confidence 0.50 --nms-iou 0.55 --checkpoint weights/other.pth
python -m unittest discover -s tests -v              # all tests (no webcam needed)
python -m unittest tests.test_mask_nms -v            # one module
python -m unittest tests.test_centroid.CentroidTests.test_mask_moments   # one test
python -m src.main --confidence 0.35 --robot dry-run   # pick workflow, simulated robot
python tools/calibrate_intrinsics.py --cols 9 --rows 6 --square-mm 25   # lens (opens webcam)
python tools/collect_points.py --mode product          # pixel<->robot mm points (opens webcam)
python tools/fit_homography.py                         # fit + report, no hardware
python tools/collect_points.py --image calibration/frame_xxx.png   # click marks on a saved raw frame
python tools/recalibrate.py                            # auto re-calibration from the drawn plate marks (opens webcam)
python tools/recalibrate.py --camera-mm X Y H          # store measured lens position (parallax), then recalibrate
python tools/calibration_report.py                     # residual plot + logs/calibration_axes.jpg (axes on the frame)
```

The tests use `unittest`, not pytest. No linter is configured.

Runtime keys: `Q`/`ESC` quit, `S` save the current view to `logs/`, `M`/`B`/`C` toggle masks, boxes and centroids, `R` reset tracks. With `--robot`: `P` one pick, `A` auto on/off, `SPACE` pause / clear E-STOP (sends `CANCEL`), `X` E-STOP (sends STOP), `H` HOME, `G` mm grid, `K` check the calibration on the plate marks, `Y` apply the proposed drift correction.

Start-up calibration check ([src/calib_check.py](src/calib_check.py)): in robot mode the mapping is checked ~1.5 s after start (unless `--skip-calib-check`); `PickManager.calibration_gate` blocks every pick until it passes. Marks are compared with their pixel positions at calibration time (`calibration/points.json`), so drawing errors cancel; one image motion (similarity, or homography with >= 16 marks) is fitted with RANSAC, and its effect is measured in mm over the ±130 mm grid. OK <= 1 mm; FIX (<= 10 mm, fit RMS <= 0.8 mm, >= 10 inlier marks) proposes `H_new = H_cal · G⁻¹` (the original clear-plate calibration is kept, only the camera motion is removed; key Y saves it with a backup in `calibration/history/`); otherwise BLOCK. Lens model and camera position are reused (~0.6 s per check). `tools/pick_once.py` runs the same check and refuses to send on failure.

## Architecture

[src/main.py](src/main.py) runs three threads ([src/frame_pipeline.py](src/frame_pipeline.py)):

- camera thread: `USBCamera.read()` (BGR, native size) continuously, keeping only the newest frame;
- inference thread: newest frame → RGB → `ProductDetector.predict()` → `mask_nms()` → `add_centroids()` → effector `exclusion.filter()`, published with the frame it belongs to;
- main thread: for each new AI result `ObjectTracker.update()` + `PickManager.update()` (all stateful robot logic stays single-threaded here), then `Visualizer.render(..., tracks=...)` of the newest camera frame, keys every frame (X = E-STOP is immediate). The capture object is only touched by the camera thread after start-up (driver properties are read once). "Inference FPS" counts finished inferences, not camera frames. `tools/pick_once.py` still uses the simple sequential loop. `ProductDetector.load()` sets `torch.set_num_threads(os.cpu_count())` (~30 % faster on this CPU).

The detection record is a plain dict that every stage passes along and extends. It is the main contract between modules:
- `detector.predict` creates `class_id`, `class_name`, `confidence`, `bbox` `[x1,y1,x2,y2]` (clipped to the frame, in source pixels) and `mask` (a 2-D bool array, or `None`).
- `add_centroids` adds `centroid` and `pixel` (the same `(u, v)` int tuple) plus `centroid_method`, which is either `"mask_centroid"` (image moments) or `"bbox_center"` (fallback). Keep this label explicit, because downstream code needs to know which method produced the point.

Invariants:
- Frames are never resized. `camera_config.json` requests 1920×1080 at 30 FPS (DSHOW backend, MJPG), but the actual size always comes from the frames. RF-DETR does its own 384 px preprocessing internally (`MODEL_RESOLUTION`) and returns boxes and masks in source-image space.
- When a mask's shape differs from the frame, it is resampled with nearest-neighbor (`cv2.INTER_NEAREST`) inside `centroid.py` and `mask_nms.py`, not in the detector.
- NMS is class-aware: different classes never suppress each other. It uses mask IoU when both masks are usable and falls back to bbox IoU otherwise. Output keeps the input order.
- `ProductDetector` imports `rfdetr` lazily inside `load()`, so tests can inject a fake `_model` with a `predict(image, threshold)` method that returns an object with `xyxy`, `confidence`, `class_id` and `mask` (see [tests/test_detector.py](tests/test_detector.py)).
- `main.py` uses relative imports with a fallback to absolute imports, so `python src/main.py` also works. Relative `--checkpoint` paths resolve against the project root.

## Roadmap and working rules

Read [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) before starting any task. It holds the full task plan, the V6 evaluation results and the rules below in detail. Status: Task 1 (camera) and Task 2 (detection/segmentation) are done. Task 3 (stable detection and pixel coordinate locking) is implemented and unit-tested but still awaits webcam acceptance testing by the user. The software for Tasks 4–6 (calibration/homography, safety + pick workflow, serial link) is implemented and unit-tested with synthetic data only; `--robot dry-run` runs the whole workflow without hardware. **No measured robot coordinates, robot geometry or STM32 protocol exist yet**: all those values are `null` in `config/robot_config.json`, and `--robot serial` refuses to start until the user fills them, the calibration passes its check points, and the operator types YES. Task 7 (real pick tests) waits for that data.

- Implement only the task you are given, in the order Task 3 → 4 → 5 → 6 → 7. Don't rewrite working modules such as `camera.py` or `mask_nms.py` unless a bug is identified.
- Don't open the webcam, open a serial port, or install packages without the user's permission. Ask the user to run the webcam when hardware testing is needed.
- Never invent calibration points, robot X/Y/Z values, workspace limits, baud rates or protocols. Never use pixel `(u, v)` directly to command the robot. Robot plane coordinates are `(X, Y)` in mm.
- Known issue: circles (test AP 58.7%, webcam confidence ~0.57) flicker between inferences. Inference takes ~500 ms (~1.6–2 inferences/s), so count inferences, not camera frames. Don't change the checkpoint, retrain or lower the resolution to fix the flicker before logs identify the cause.
- Task 3 parameters (window size, minimum hits, thresholds, position tolerance) belong in a separate config file. One failed inference must not clear a LOCKED coordinate, and an object that moved significantly must not keep its old coordinate.
- Reply to the user in Vietnamese. After each task, report the goal achieved, files created and changed, algorithm, config parameters, run commands, test results, remaining issues, what to check on hardware, and the proposed next task.

Tracking ([src/tracking.py](src/tracking.py), Task 3), all in pixel space:
- `ObjectTracker.update(detections, timestamp)` is called once per inference. Tests pass explicit timestamps, so timeouts can be tested without sleeping. Matching is class-gated, distance- and IoU-gated (mask IoU within the union bbox, bbox IoU as fallback), and one-to-one via `scipy.optimize.linear_sum_assignment`.
- "Strong" detections (confidence ≥ the tracking `confidence_threshold` and `centroid_method == "mask_centroid"`) are the only coordinate evidence. "Weak" detections just keep a matched track alive. The model's `--confidence` threshold and the tracking threshold are separate on purpose.
- `Track.current_centroid` is the latest model centroid. `Track.locked_centroid` is the filtered (median) coordinate and stays frozen while LOCKED or LOST. It is cleared when the state becomes MOVED (the old value moves to `previous_locked_centroid`). REMOVED never means "picked". IDs are never reused, even after `reset()`.
- REMOVED tracks stay in a hidden archive for `reidentify_seconds`. A strong same-class detection within `reidentify_distance_px` (20 px) of where it vanished revives the old ID in CONFIRMING (it never goes straight to LOCKED). `tracker.tracks` hides the archive, while `tracker._tracks` includes it.
- An unmatched detection of another class whose centroid is within `cross_class_merge_distance_px` (30 px) of a track, or whose overlap/smaller-area ≥ `cross_class_overlap_threshold`, counts as presence plus a class vote, not a new product. Mask IoU alone missed both webcam cases (triangle mask on a square; hand-cut mask). Such presence-only sightings never move a lock unless the box is full size (`lock_refresh_area_tolerance`) and far from the lock. Live tracks that still meet at one spot are merged (`merged_ids`; the locked/older ID survives). The track class is the confidence-weighted vote winner, and `class_uncertain` flags ambiguous products.
- Lock refresh: `lock_refresh_samples` consecutive strong, mutually stable, same-size centroids 6-15 px from the lock move the lock in place (`lock_refreshes`). A shift of most locked tracks by one vector in an inference sets `last_scene_shift` (camera/table moved; shown on screen, printed, logged) — relevant to calibration validity in Task 4.
- The project config needs 4 strong hits in 6 inferences to lock; `TrackingConfig()` defaults (used by tests) keep 3 of 5.
- `class_confidence_thresholds` (circle 0.35) overrides the global threshold per class name. It only matters if the model runs with `--confidence` at or below it, and `main.py` warns otherwise. The circle value comes from the real-webcam logs (circles score 0.35–0.65).
- All thresholds live in [config/tracking_config.json](config/tracking_config.json) (keys starting with `_` are documentation). `TrackingConfig.__post_init__` enforces ordering such as stability < movement < matching distance.
- `python -m src.main --track-log logs/tracks.csv` writes one CSV row per track per inference, for flicker analysis.

Robot side (Tasks 4–6), pixel `(u, v)` never becomes mm except through a calibration file:
- [src/calibration.py](src/calibration.py): intrinsics (chessboard), `CalibrationPoint` (role `fit` or `check`), `fit_homography` (RANSAC when >= 6 fit points; check points never affect H), `validated(max_check_error_mm)` needs >= 2 check points within tolerance. H maps UNDISTORTED pixels when intrinsics were used. Points carry `z_mm` (height above the calibration plane): H is fitted on z=0 fit points only; z>0 fit points ("height points", e.g. the top corner of a block on a drawn corner) solve the camera centre linearly (`solve_camera_center`), or `--camera-mm` gives it by hand. `lift_to_height`/`drop_to_plane` remove parallax.
- [src/plate_marks.py](src/plate_marks.py): the user's drawn plate marks (axes + squares with corners at ±60/±70/±130 mm; X+ = up in the image, Y+ = down-left) are detected automatically from a first guess (previous calibration or 4 clicked axis ends X+, Y+, X-, Y-): local weighted line fits, intersections; the ±70 corners are check points. `estimate_radial_distortion` gives an approximate k1/k2 lens model (`calibration/lens_estimated.json`) when no chessboard file exists. `calibration/camera_position.json` holds the tape-measured lens position used for the product-height parallax correction.
- [src/coordinate_transform.py](src/coordinate_transform.py): status `OK`/`UNCALIBRATED`/`SIZE_MISMATCH`/`INVALID`; `try_pixel_to_robot` returns None unless OK. `z_mm` != 0 without a camera centre is refused, never silently treated as the table plane. `PickManager` passes `product_height_mm` (robot_config; 15 mm since 2026-12-08 to match the firmware's `SORT_OBJ_H_MM`, was 19 mm measured by ruler; 4 mm wrong shifts the target ~2.8 mm on average; 0 if calibrated on product tops), and `serial_problems` refuses a height > 0 without a camera centre.
- [src/safety.py](src/safety.py): `vision_reasons` (LOCKED, fresh, lock age, not `CLASS?`, ROI, neighbours, exclusion zones) and `robot_reasons` (workspace polygon, Z limits, pick Z, place position). `SceneMonitor`: new tracks / MOVED / merges / scene shift make the scene busy for `scene_stable_s`.
- `PickManager.targets` (recomputed every update, dry-run too): per LOCKED track the height-corrected X/Y, the exact command preview and the blocking reasons; the overlay draws them under each product. A refused P is printed and logged as `pick_refused`. "class uncertain" does not block when the command template carries no class field.
- [src/pick_manager.py](src/pick_manager.py): SENT (→ QUEUED) → EXECUTING → VERIFYING → PICKED / FAILED_STILL_PRESENT / FAILED_ROBOT_ERROR / TIMEOUT / ABORTED. Success is decided by watching the pick spot after DONE. PICKED IDs are never re-picked and every finished job leaves a `post_pick_exclusion_s` zone that blocks even new IDs. Robot checks block only real links; in dry-run they are attached as warnings.
  - `pipeline_depth` (pick_config, 2 since 2026-12-08, user-approved): one command running + one queued in the firmware. Lists `inflight` (robot owes DONE, firmware order) / `verifying` / `watching`; `active` = oldest unfinished job, `pending` = inflight + verifying, `robot_busy`. Replies carry no job number and are matched in order: `protocol.queued_pattern` (`^QUEUED`) = newest SENT job queued, other ACK = oldest job starting, DONE = oldest job. A queued product must be `pipeline_min_distance_mm` (40) from every pending job and, while the robot moves, LOCKED before the motion began (else the normal scene-stable rule). Because the arm can hide a spot during the check, a PICKED spot is watched `watch_after_pick_s` more; a LOCKED product there (away from the arm) re-opens the job as FAILED_STILL_PRESENT and it is retried (`max_auto_attempts: null` = until gone). ERR / timeout / E-STOP cancel every job in flight and pause. `stop_when_empty_s` turns auto off once something was picked and the ROI stays empty. The depth is 1 unless the link `supports_queue` (SerialLink with `queued_pattern`, DryRunLink which simulates the 1-slot firmware queue). `pipeline_depth: 1` restores the old one-at-a-time flow.
- Requirements follow `protocol.command_template`: pick Z / place / z_limits are only required when the template uses `{pick_z}` / `{place_*}`. `no_done_wait_s` supports firmware without a DONE line. The firmware protocol is documented in [docs/LOG_PHAN_HOI_LENH_UART.md](docs/LOG_PHAN_HOI_LENH_UART.md) (from the robot builder's `Core/Src/main.c`; it is the source of truth). Commands: `{class_word} {pick_x:g} {pick_y:g}` + CR with `class_words` circle/square/triangle -> TRON/VUONG/TAMGIAC, then STOP (key X) and HOME (key H). COM3 @ 115200.
  - Replies to a pick: `ACK PICK ...`, or `QUEUED ...` if the robot is busy, then `DONE PICK ...`. This gives `ack_pattern "^(ACK PICK|QUEUED)\b"` and `done_pattern "^DONE PICK\b"`. `DONE PLACE`, `DONE UP` and `DONE SORT` are not completion. There is no `ACK TRON`.
  - The firmware has no START command over UART; START is the board's resume button. `start_command` is therefore `CANCEL`: clearing an E-STOP drops the paused job instead of resuming it, which avoids a double pick.
  - HOME replies `READY | ...`. STOP replies `STOPPED ...`, or `OK (dang dung yen)` when the robot is idle. `PickManager.poll_link()` is called every displayed frame (replies seen within ~30 ms); `update(..., frame_time=)` gets the capture time of the analysed frame and verification only counts frames captured after DONE + `verify_settle_s`, needing >= `verify_min_hits` of them (window extended up to 3x, else TIMEOUT, never a blind PICKED). A first real pick succeeded on 2026-12-03 with the older `PICK ...` syntax.
- [src/robot_communication.py](src/robot_communication.py): `DryRunLink` (ACK at once, DONE after `dry_run_motion_s`) and `SerialLink` (pyserial, non-blocking). The wire format is entirely user config (`protocol.command_template` Python format string, regex `ack/done/error_pattern` with optional `(?P<seq>...)`). Never invent a protocol, baud rate or port.
- [src/robot_session.py](src/robot_session.py) builds the link + manager + `logs/picks_*.csv`; `serial_problems` lists every missing prerequisite.
- Config: [config/pick_config.json](config/pick_config.json) (px/s rules), [config/robot_config.json](config/robot_config.json) (all robot values, null = unknown), `config/workspace_roi.json` (from `tools/define_roi.py`), `calibration/*.json` (from the tools). Tests build fixtures with synthetic geometry and a `FakeSerial`; no test opens a port or the webcam.
