# DELTA_AI_VISION

> **Mới pull repo về? Đọc [HUONG_DAN_CAI_DAT.md](HUONG_DAN_CAI_DAT.md) trước.** Hướng dẫn gồm: cài đặt (Python 3.13, `pc_app\chay.bat`), lấy file model, dùng giao diện vận hành `pc_app/` và xử lý lỗi thường gặp.

Project Windows/VS Code cho nhận diện circle, square, triangle từ webcam. Model mặc định: YOLO11s-seg V7 (`weights/yolo11s_seg_v7.pt`); RF-DETR Seg Small dùng khi chạy với `--model rfdetr`. Task hiện tại hiển thị segmentation mask, bounding box, confidence, centroid và tọa độ pixel `(u, v)` theo ảnh gốc. Chưa chuyển sang tọa độ robot, kết nối STM32 hoặc điều khiển cơ cấu.

Class ID cố định: `0=circle`, `1=square`, `2=triangle`. Đặt model đã fine-tune tại `weights/yolo11s_seg_v7.pt` (RF-DETR: `weights/checkpoint_best_ema.pth`). Project không tải checkpoint thay thế và không huấn luyện model.

## Thiết lập Windows

Trong PowerShell tại thư mục project:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Cài PyTorch và TorchVision riêng theo CPU/CUDA/GPU trên máy, theo hướng dẫn chính thức của PyTorch. Sau đó cài các package của project:

```powershell
python -m pip install -r requirements.txt
```

`requirements.txt` khóa `rfdetr==1.12.1`. Chọn `.venv\Scripts\python.exe` bằng **Python: Select Interpreter** trong VS Code. Không cài package vào Python toàn cục.

## Chạy webcam inference

Kết nối webcam, xác nhận checkpoint tồn tại, rồi chạy:

```powershell
python -m src.main
```

Có thể tùy chỉnh ngưỡng:

```powershell
python -m src.main --confidence 0.50 --nms-iou 0.55
```

Tham số `--checkpoint` nhận đường dẫn khác; đường dẫn tương đối được tính từ gốc project. Camera lấy cấu hình từ `config/camera_config.json`. Chương trình yêu cầu camera 1920×1080 ở 30 FPS nhưng không resize frame. Tọa độ pixel là `(u, v)` trên frame gốc, gốc ở góc trên trái, `u` tăng sang phải và `v` tăng xuống dưới.

Phím điều khiển: `Q` hoặc `ESC` thoát; `S` lưu ảnh đang hiển thị vào `logs/`; `M` bật/tắt mask; `B` bật/tắt bounding box; `C` bật/tắt centroid và tọa độ.

## Task 3 – Stable detection & khóa tọa độ pixel

`python -m src.main` đã bật sẵn tracking. Mỗi sản phẩm được gán `track_id` cố định trong phiên chạy và đi qua các trạng thái DETECTED → CONFIRMING → LOCKED. Khi mất detection, LOCKED chuyển sang LOST (vẫn giữ tọa độ khóa), sau đó sang REMOVED. Khi sản phẩm bị dịch chuyển, trạng thái chuyển sang MOVED, tọa độ khóa cũ bị xóa và hệ thống xác nhận lại vị trí mới. REMOVED **không** có nghĩa là robot đã gắp được sản phẩm. Task 3 chỉ dùng tọa độ pixel `(u, v)`: chưa có Homography, tọa độ robot hay giao tiếp STM32.

```powershell
python -m src.main --track-log logs/tracks.csv
```

- Cả ba lớp dùng chung ngưỡng 0.5 (model và tracking). Ngưỡng riêng circle 0.35 của model cũ đã bỏ ngày 14/12/2026.
- Sản phẩm xuất hiện lại đúng chỗ (cách chỗ cũ ≤ `reidentify_distance_px` = 20 px) trong vòng `reidentify_seconds` (30 giây) sau REMOVED sẽ lấy lại ID cũ nhưng phải xác nhận lại (CONFIRMING → LOCKED). Vật bị dời chỗ trong lúc khuất sẽ nhận ID mới.
- Một sản phẩm không bao giờ mang hai ID: detection khác class có tâm cách track ≤ 30 px (hoặc nằm gọn trong mask của track) chỉ được tính là bỏ phiếu class; hai track gặp nhau tại một chỗ sẽ bị gộp (bảng hiển thị `merged [...]`).
- Khi sản phẩm hoặc camera/bàn xê dịch nhẹ 6–15 px, tọa độ khóa được cập nhật tại chỗ sau 4 lần phát hiện ổn định (bảng hiển thị `fix xN`). Nếu phần lớn sản phẩm cùng lệch một hướng, màn hình hiện cảnh báo **SCENE SHIFT** và console in WARNING: hãy kiểm tra giá camera (sau Task 4 phải kiểm tra lại hiệu chuẩn).
- Cấu hình dự án yêu cầu 4 lần phát hiện mạnh trong 6 lần inference mới LOCKED (khoảng 2–3 giây).
- Mỗi lần chạy, file `--track-log` bị ghi đè: đặt tên riêng cho mỗi kịch bản.
- Một sản phẩm bị model gán xen kẽ hai class (ví dụ square/triangle) chỉ có một track; class được chọn bằng bỏ phiếu theo confidence. Nếu kết quả bỏ phiếu không rõ ràng, track hiển thị `CLASS?`.

- Tham số nằm trong `config/tracking_config.json`; khóa `_doc` giải thích từng tham số. Đây là giá trị ban đầu, chưa phải giá trị tối ưu.
- `--confidence` là ngưỡng đầu ra của model. `confidence_threshold` trong cấu hình tracking là ngưỡng để một detection được dùng tính tọa độ. Detection nằm giữa hai ngưỡng chỉ giữ track tồn tại, không làm thay đổi tọa độ khóa.
- Phím `R` xóa toàn bộ track; ID mới tiếp tục tăng, không dùng lại ID cũ.
- "Inference FPS" trên màn hình là số lần inference mỗi giây, không phải FPS của camera. "Post-process" là thời gian NMS + centroid + tracking.

## Task 4–6 – Hiệu chuẩn, an toàn, quy trình gắp và giao tiếp STM32

Phần mềm đã sẵn sàng; chỉ còn thiếu **số liệu đo thực tế** do người dùng cung cấp. Khi còn thiếu bất kỳ giá trị nào, chế độ robot thật (`--robot serial`) tự từ chối chạy và liệt kê đủ những gì còn thiếu.

### Bước 0 – Thử quy trình gắp ngay, chưa cần robot (dry-run)

```powershell
python tools/define_roi.py                                   # vẽ vùng gắp trên ảnh (bắt buộc)
python -m src.main --robot dry-run
```

- Phím `P`: gắp **một** sản phẩm. Phím `A`: bật/tắt tự động. `SPACE`: tạm dừng / xóa E-STOP. `X`: dừng khẩn. `G`: lưới mm (khi đã hiệu chuẩn).
- Robot giả lập báo xong sau `dry_run_motion_s` (4 s). **Trong lúc đó hãy nhấc sản phẩm đi bằng tay**: hệ thống phải báo `PICKED` và không bao giờ phát lệnh lần hai cho vị trí đó. Nếu để nguyên sản phẩm thì hệ thống báo `FAILED_STILL_PRESENT` (gắp hụt).
- Log: `logs/picks_<thời gian>.csv` (sự kiện) và `logs/robot_commands_<thời gian>.csv` (lệnh, kèm bản xem trước chuỗi gửi xuống STM32).

### Bước 1 – Hiệu chuẩn méo ống kính (làm ngay được)

In bàn cờ, dán phẳng lên bìa cứng, đo cạnh ô bằng thước kẹp:
```powershell
python tools/calibrate_intrinsics.py --cols 9 --rows 6 --square-mm 25
```
`--cols/--rows` là số **góc trong**. Chụp 15–20 góc nhìn (SPACE), phủ cả các góc ảnh, nghiêng nhiều hướng, rồi nhấn C. Mục tiêu RMS < 0.5 px. Kết quả: `calibration/camera_intrinsics.json`.

### Bước 2 – Đo điểm mốc (khi đã điều khiển được robot bằng tay)

Khuyên dùng **sản phẩm làm mốc**: đặt sản phẩm, chờ chuyển xanh (LOCKED), điều khiển đầu hút chạm đúng tâm sản phẩm, đọc X, Y trên bộ điều khiển, click sản phẩm và nhập số. Lặp lại ở 9+ vị trí phủ đều vùng gắp (role `f`) và 3+ vị trí khác để kiểm tra (role `c`).
```powershell
python tools/collect_points.py --mode product
python tools/fit_homography.py
```
Cách này đo đúng chiều cao mặt trên sản phẩm, dùng đúng tâm mà quy trình gắp dùng. Nếu dùng tấm mốc in thì chạy `--mode click --refine` và kê tấm mốc cao bằng sản phẩm.

**Cách nhanh – hiệu chuẩn lại tự động từ các nét vẽ trên tấm mica** (dùng mỗi khi camera bị xê dịch):
```powershell
python tools/recalibrate.py --camera-mm X Y H   # lần đầu hoặc khi đo lại vị trí ống kính
python tools/recalibrate.py                     # SPACE chụp + dò mốc, Y lưu, N bỏ
python tools/recalibrate.py --click             # camera lệch nhiều: click 4 đầu trục X+, Y+, X-, Y- trên ô 130
```
Chương trình tự tìm 23 giao điểm (tâm, góc ô ±60/±70/±130, trục cắt cạnh ô), ước lượng méo ống kính, tính lại hiệu chuẩn, so với lần trước và lưu ảnh `logs/calibration_axes_<giờ>.jpg`. File cũ được chép vào `calibration/history/`.

**Cách 2 – dấu vẽ trên mặt bàn + bù chiều cao (không cần sản phẩm, không cần robot chạy).** Hệ trục: tâm robot = (0, 0); X+ sang phải, Y+ lên trên theo hệ trục vẽ trên tấm mica, không phải theo màn hình.
1. Chụp một khung hình gốc: chạy `python tools/collect_points.py --mode click` rồi nhấn `F`. Khung hình sạch được lưu vào `calibration/frame_<giờ>.png`. Sau đó không được xê dịch camera nữa.
2. Click từng dấu trên mặt bàn và nhập `X Y`, ví dụ `60 60`. Các góc ±60 và ±130 dùng role `f`, các góc ±70 dùng role `c`.
3. **Điểm cao độ:** dựng một khối hộp thành thẳng đứng, đã đo chiều cao bằng thước kẹp (ví dụ 19 mm), sao cho một góc đáy nằm đúng vào góc ô vuông và hai cạnh đáy nằm dọc theo hai nét vẽ. Click **góc trên** của khối nằm ngay trên góc đó và nhập `X Y Z`, ví dụ `130 130 19`. Làm như vậy ở 4 góc ±130 với role `f`, và ở 1–2 góc khác với role `c`.
4. Có thể lấy điểm lại trên ảnh đã lưu mà không cần webcam: `python tools/collect_points.py --image calibration/frame_xxx.png`.
5. Chạy `python tools/fit_homography.py --no-intrinsics` rồi `python tools/calibration_report.py`. Hai lệnh này tạo `logs/calibration_axes.jpg`, ảnh vẽ gốc O, mũi tên X+/Y+, lưới mm trên mặt bàn và khung ở độ cao sản phẩm.

Các điểm cao độ cho chương trình biết vị trí camera. Từ đó tâm mask được bù thị sai ở độ cao `parallax_height_mm` (10 mm: chiều cao hiệu dụng vì mask bao cả mặt trên lẫn mặt bên của sản phẩm cao 19 mm; nếu để null thì dùng `product_height_mm` = 19 mm). Không có điểm cao độ thì có thể nhập vị trí ống kính đo bằng thước: `fit_homography.py --camera-mm X Y H`. Nếu độ cao bù > 0 mà file hiệu chuẩn không có vị trí camera, chương trình **từ chối** tính tọa độ sản phẩm, và chế độ serial không khởi động.

`fit_homography.py` in sai số từng điểm. Hiệu chuẩn chỉ **hợp lệ cho robot thật** khi có ≥ 2 điểm kiểm tra và sai số lớn nhất ≤ `max_check_error_mm`. Kiểm tra bằng mắt: chạy `--robot dry-run` rồi nhấn `G` để xem lưới mm.

### Bước 3 – Điền thông số robot vào `config/robot_config.json`

`workspace_polygon`, `z_limits_mm`, `pick_z_mm`, `place_positions_mm` (cho từng class), `max_check_error_mm`. Mọi giá trị đều tính bằng mm theo hệ tọa độ của robot; mục `_doc` giải thích từng khóa.

### Bước 4 – Giao thức STM32 (theo firmware của bạn)

- Cổng và baud: `.env` (`ROBOT_SERIAL_PORT`, `ROBOT_BAUD_RATE`) hoặc `robot_config.serial`.
- Mục `protocol`:
  - `command_template` (ví dụ dạng `"... {seq} {pick_x:.1f} {pick_y:.1f} {pick_z:.1f} {place_x:.1f} ..."`, phải khớp firmware).
  - `done_pattern` (bắt buộc); `ack_pattern`, `error_pattern`, `stop_command` (tùy chọn).
  - `ack_timeout_s`, `done_timeout_s`.
- Thử tay trước khi chạy tự động:
```powershell
python tools/serial_monitor.py --parse
```

### Bước 5 – Chạy robot thật

Đặt `"dry_run": false` rồi chạy:
```powershell
python -m src.main --robot serial
```
Chương trình kiểm tra lại toàn bộ điều kiện, yêu cầu gõ `YES`, và chỉ gửi lệnh khi nhấn `P` hoặc khi đã bật `A`. **Luôn để nút E-stop phần cứng trong tầm tay**: phím `X` chỉ gửi `stop_command` (nếu firmware hỗ trợ).

### Kiểm tra hiệu chuẩn khi khởi động (phím K / Y)

Khi chạy `--robot dry-run` hoặc `--robot serial`, khoảng 1,5 giây sau khi mở chương trình sẽ tự kiểm tra hiệu chuẩn trên các nét vẽ, mất khoảng 0,6 s. Lúc đó cần dọn sản phẩm khỏi tấm mica, cho robot đỗ ngoài vùng gắp và để ánh sáng ổn định. **Chương trình chặn gắp cho tới khi kiểm tra đạt.**

- `OK`: camera lệch dưới 1 mm, được phép gắp.
- `FIX`: camera bị xê dịch nhẹ (≤ 10 mm). Nhấn **Y** để áp dụng bản hiệu chỉnh: giữ nguyên bản hiệu chuẩn gốc, chỉ trừ đi chuyển động của camera. Bản cũ được lưu trong `calibration/history/`.
- `BLOCK`: thấy quá ít mốc, hoặc camera lệch quá nhiều. Dọn tấm mica rồi nhấn **K** để kiểm tra lại, hoặc chạy `python tools/recalibrate.py --click`.

Các mốc được tô màu theo độ dịch trong 15 giây sau mỗi lần kiểm tra. Khi đã xóa nét vẽ (ví dụ lúc bảo vệ đồ án), chạy với `--skip-calib-check`.

### Chống gắp trùng (đã cài đặt)

- Chỉ một lệnh tại một thời điểm.
- ID đã `PICKED` không bao giờ được chọn lại.
- Sau mỗi lệnh có vùng cấm `post_pick_exclusion_s` (10 s), trong đó **kể cả ID mới** cũng không được gắp.
- Kết quả gắp được xác định bằng cách quan sát lại vị trí sau khi robot báo DONE, không suy ra từ việc sản phẩm biến mất.
- Không phát lệnh khi cảnh chưa ổn định: có track mới (tay hoặc cánh tay robot), có sản phẩm đang MOVED, hoặc có SCENE SHIFT.
- Timeout, lỗi từ robot hoặc E-STOP sẽ tắt chế độ tự động và tạm dừng.

## Kiểm thử

Sau khi cài dependencies:

```powershell
python -m unittest discover -s tests -v
```

Các unit test không mở webcam. Để kiểm tra tọa độ bằng camera, đặt một vật thể rõ ràng trong vùng nhìn, so vị trí dấu cộng với mask trên hình, rồi đối chiếu `Pixel: (u=..., v=...)` với kích thước frame được hiển thị. Độ chính xác thực tế cần được xác minh với webcam, checkpoint và cảnh làm việc cụ thể.

## Module

- `src/camera.py`: mở webcam và đọc frame BGR ở kích thước camera thực.
- `src/models.py`: chọn model (`--model yolo` mặc định / `rfdetr`) và file tương ứng.
- `src/yolo_detector.py`: nạp YOLO11s-seg V7 cục bộ, trả detection cùng dạng với RF-DETR.
- `src/detector.py`: nạp RF-DETR Seg Small từ checkpoint cục bộ và trả các detection.
- `src/centroid.py`: tính tâm mask bằng image moments; fallback bbox có nhãn rõ ràng.
- `src/mask_nms.py`: NMS theo class, ưu tiên mask IoU và dùng bbox IoU khi thiếu mask.
- `src/visualizer.py`: vẽ kết quả inference và thông tin runtime.
- `src/tracking.py`: tracking theo pixel (Hungarian matching), state machine và khóa tọa độ (Task 3).
- `src/main.py`: nối camera, inference, NMS, centroid, tracking, hiển thị và giải phóng tài nguyên. `--robot dry-run|serial` bật quy trình gắp.
- `src/calibration.py`: hiệu chuẩn méo ống kính, fit Homography (RANSAC), điểm kiểm tra độc lập, lưu/đọc file (Task 4).
- `src/coordinate_transform.py`: (u, v) → khử méo → (X, Y) mm; từ chối khi chưa hiệu chuẩn hoặc sai kích thước frame.
- `src/safety.py`: điều kiện được phép gắp, ROI, workspace, giới hạn Z, độ ổn định của cảnh (Task 5).
- `src/pick_manager.py`: vòng đời lệnh gắp, chống gắp trùng, xác nhận sau gắp.
- `src/robot_communication.py`: `DryRunLink` và `SerialLink` (giao thức lấy từ cấu hình).
- `src/robot_session.py`: khởi tạo chế độ robot và chặn chế độ serial khi còn thiếu cấu hình.
- `tools/`: `calibrate_intrinsics.py`, `collect_points.py`, `fit_homography.py`, `define_roi.py`, `serial_monitor.py`.

## Giới hạn xác minh

Môi trường cần có `opencv-python`, `numpy`, `rfdetr==1.12.1` và các dependencies trong `requirements.txt`. PyTorch/TorchVision cần cài riêng đúng cấu hình máy. Chưa thể xác nhận nạp checkpoint hoặc tốc độ inference nếu thiếu checkpoint/phần cứng phù hợp.
