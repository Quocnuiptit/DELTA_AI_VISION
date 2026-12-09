# Hướng dẫn cài đặt và sử dụng (dành cho thành viên nhóm)

Repo gồm hai phần:

| Thư mục | Nội dung |
|---|---|
| `src/`, `config/`, `calibration/`, `tools/`, `tests/` | Code AI: nhận diện hình (RF-DETR), theo dõi, hiệu chuẩn camera → mm, logic gắp, giao thức STM32 |
| `pc_app/` | Giao diện cho người vận hành (PySide6). Mở cổng COM tới STM32, chạy code AI ở trên trong nền |

Cả hai dùng chung **một** môi trường Python: thư mục `.venv` ở gốc repo. Môi trường này không có trên git, mỗi máy tự tạo.

## 1. Chuẩn bị máy

| Thành phần | Phiên bản | Ghi chú |
|---|---|---|
| Windows | 10 hoặc 11, 64-bit | Code chỉ đã chạy trên Windows (camera DSHOW) |
| Python | **3.13** (đã chạy với 3.13.9) | Tải từ python.org. Khi cài, tick **"py launcher"** và "Add python.exe to PATH" |
| Git | bất kỳ | Để clone/pull |
| Ổ đĩa | ~2 GB trống | Thư viện (torch CPU, rfdetr, PySide6…) |
| Internet | lần cài đầu | Tải ~1 GB thư viện |
| Driver USB-UART | theo board | Nếu cắm board mà Device Manager không hiện cổng COM, cài driver chip USB-UART của board (thường CH340 hoặc CP210x) |

Không cần GPU: torch bản CPU, mỗi lần nhận diện mất ~0,5 s.

Kiểm tra Python: mở PowerShell, gõ `py -3.13 --version`. Lệnh phải in ra `Python 3.13.x`.

## 2. Lấy code

```powershell
git clone https://github.com/Quocnuiptit/DELTA_AI_VISION.git
cd DELTA_AI_VISION
```

Nếu đã clone từ trước, chỉ cần `git pull`.

Nên đặt repo ở đường dẫn ngắn, ví dụ `D:\DELTA_AI_VISION`. Đường dẫn có dấu tiếng Việt vẫn chạy được.

## 3. File model (KHÔNG có trên git)

File model nặng ~134 MB, vượt giới hạn 100 MB của GitHub. Xin file `checkpoint_best_ema.pth` (bản mới nhất nhóm đang dùng) từ người giữ model, rồi chép vào:

```
DELTA_AI_VISION\weights\checkpoint_best_ema.pth
```

Đúng tên, đúng thư mục. Code không bao giờ tự tải model khác về.

Chưa có model vẫn chạy được giao diện với module giả lập (xem mục 5.3).

## 4. Cài đặt

### Cách 1: tự động (khuyên dùng)

Bấm đúp `pc_app\chay.bat`. Lần chạy đầu, file này:

1. tạo `.venv` ở gốc repo bằng `py -3.13`;
2. cài `pc_app\requirements_ai.txt` (torch CPU, rfdetr…) và `pc_app\requirements.txt` (PySide6…). Việc này mất 5–15 phút;
3. ghi file đánh dấu `.venv\.da_cai_pc_app`, rồi mở giao diện toàn màn hình.

Từ lần sau, `chay.bat` mở giao diện ngay.

Muốn cài lại từ đầu: xoá thư mục `.venv` rồi chạy lại `chay.bat`.

Muốn cài lại thư viện mà giữ `.venv`: xoá file `.venv\.da_cai_pc_app`.

### Cách 2: cài tay (PowerShell, tại gốc repo)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r pc_app\requirements_ai.txt -r pc_app\requirements.txt
```

Nếu PowerShell chặn `Activate.ps1`, không cần activate: luôn gọi thẳng `.venv\Scripts\python`.

VS Code: chọn interpreter `.venv\Scripts\python.exe` (lệnh **Python: Select Interpreter**).

### Phiên bản đã khoá

Các phiên bản này đã chạy được trên robot thật. Không tự nâng cấp.

| Thư viện | Phiên bản |
|---|---|
| torch / torchvision | 2.15.0 / 0.29.2 (CPU) |
| rfdetr | 1.12.1 |
| opencv-python | 5.1.0.95 |
| numpy | 2.5.5 |
| PySide6 | 6.12.1 |
| pyserial | 3.5 |

Danh sách đầy đủ nằm trong `pc_app\requirements_ai.txt`.

### Kiểm tra cài đặt (không cần camera, robot)

```powershell
.venv\Scripts\python -m unittest discover -s tests
```

Kết quả phải là `OK`. Lúc viết hướng dẫn này có 143 test.

## 5. Sử dụng giao diện

### 5.1 Chạy với robot thật

1. Cắm board STM32 và camera robot vào máy, rồi bấm đúp `pc_app\chay.bat`. Nhấn `Esc` để thoát chế độ toàn màn hình.
2. Chọn ba thông số trên thanh trên cùng:
   - **Cổng**: cổng COM của board. Nếu không thấy, bấm **Làm mới**;
   - **Camera**: số thứ tự camera robot;
   - **Baud**: `115200`.
3. Bấm **Kết nối**. Máy tự gửi HOME, rồi nạp model và mở camera, mất khoảng 10–30 giây.
4. Chờ ô hiệu chuẩn báo **OK**. Máy tự kiểm tra ~1,5 s sau khi có hình; muốn kiểm tra lại, bấm **Kiểm tra hiệu chuẩn**.
   - Báo **FIX** (camera xê dịch nhẹ): bấm **Áp dụng hiệu chỉnh**.
   - Báo **BLOCK**: xem [pc_app/HUONG_DAN_HIEU_CHUAN.md](pc_app/HUONG_DAN_HIEU_CHUAN.md).
5. Bấm **START**: robot tự gắp các sản phẩm đã khoá tọa độ (khung LOCKED).
   - **STOP**: dừng khẩn.
   - **HOME**: về gốc và tắt chế độ tự động.

   Nút vật lý trên board cũng dùng được, giao diện tự nhận biết.
6. Bấm **Ngắt kết nối** hoặc đóng cửa sổ. Máy gửi HOME trước rồi mới đóng cổng.

Robot gửi tối đa 2 lệnh liên tiếp: một lệnh đang chạy và một lệnh xếp hàng trong firmware. Sau khi gắp, camera kiểm tra lại chỗ cũ. Nếu sản phẩm vẫn còn, máy gắp lại cho đến khi hết. Khi tấm mica trống, chế độ tự động tự tắt.

### 5.2 Chỉ thử camera, không có board

Ở ô **Cổng**, chọn mục cuối **"Không dùng COM – chỉ thử camera"**. Camera và AI vẫn chạy, nhưng máy không gửi gì đi và nút START bị khoá.

### 5.3 Không có model hoặc camera: module giả lập

```powershell
pc_app\chay.bat --ai ai_gia
```

Lệnh này dùng để làm quen giao diện, hoặc thử giao tiếp với board mà không cần AI.

### 5.4 Các tuỳ chọn khác

```powershell
pc_app\chay.bat --bo-kiem-tra-hieu-chuan   # khi nét vẽ trên tấm mica đã bị xoá: gắp theo hiệu chuẩn đang lưu, không kiểm tra
.venv\Scripts\python pc_app\main.py        # chạy bằng cửa sổ thường (không toàn màn hình)
```

## 6. Hiệu chuẩn và vùng làm việc

Các file hiệu chuẩn đã có sẵn trên git, gồm `calibration\*.json` và `config\workspace_roi.json`. Chúng gắn với **vị trí camera trên robot**, không phụ thuộc máy tính. Nếu camera không bị đụng vào, chúng dùng được ngay.

Khi camera bị xê dịch, làm theo [pc_app/HUONG_DAN_HIEU_CHUAN.md](pc_app/HUONG_DAN_HIEU_CHUAN.md).

Khi đã hiệu chuẩn lại và muốn đưa lên git, báo cả nhóm trước để tránh hai người cùng sửa một file.

Các thông số chính (sửa trong file, không cần sửa code):

| Thông số | File | Giá trị | Ý nghĩa |
|---|---|---|---|
| `product_height_mm` | `config\robot_config.json` | 15 | Độ cao sản phẩm, khớp với `SORT_OBJ_H_MM` trong firmware. Dùng để bù lệch phối cảnh |
| `pipeline_depth` | `config\pick_config.json` | 2 | Số lệnh gửi trước. Đặt 1 = chờ gắp xong mới gửi lệnh mới |
| `pipeline_min_distance_mm` | `config\pick_config.json` | 40 | Lệnh xếp hàng phải cách lệnh đang chạy ≥ 40 mm |
| `max_auto_attempts` | `config\pick_config.json` | null | Số lần gắp lại tối đa. `null` = gắp lại đến khi hết |
| `stop_when_empty_s` | `config\pick_config.json` | 2 | Tấm mica trống 2 s thì tắt chế độ tự động |
| `protocol` | `config\robot_config.json` | — | Định dạng lệnh và phản hồi UART, theo [docs/LOG_PHAN_HOI_LENH_UART.md](docs/LOG_PHAN_HOI_LENH_UART.md) |

## 7. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `chay.bat` báo không tạo được `.venv` | Chưa cài Python 3.13 hoặc thiếu py launcher. Cài lại Python 3.13 từ python.org, tick "py launcher" |
| Cài thư viện báo lỗi SSL hoặc timeout | Kiểm tra mạng. Xoá `.venv` rồi chạy lại `chay.bat` |
| "Chưa có file model …" | Chép model vào `weights\checkpoint_best_ema.pth` (mục 3) |
| Báo lỗi mở cổng COMx | Cắm lại board thì số COM có thể đổi (ví dụ COM4 → COM3). Bấm **Làm mới** rồi chọn lại |
| Không thấy cổng COM nào | Thử cáp USB khác (cáp chỉ sạc không truyền dữ liệu), cài driver USB-UART (mục 1) |
| Hình đen hoặc sai camera | Đổi số **Camera**. Laptop có webcam sẵn thì camera robot thường là 1, không phải 0. Cắm lại USB có thể làm đổi số. Hình vẫn đen thì thử cổng USB khác |
| Hiệu chuẩn báo "chỉ thấy N mốc trên tấm mica" | Dọn sản phẩm khỏi tấm mica, HOME, kiểm tra ánh sáng rồi kiểm tra lại. Vẫn lỗi thì camera đã lệch nhiều: xem [pc_app/HUONG_DAN_HIEU_CHUAN.md](pc_app/HUONG_DAN_HIEU_CHUAN.md) |
| Hiệu chuẩn báo "ảnh camera khác kích thước" | Đang mở nhầm camera (ví dụ webcam laptop): đổi số **Camera** |
| Nút START xám | Chưa kết nối, AI chưa nạp xong, hiệu chuẩn chưa OK, hoặc đang ở chế độ chỉ thử camera |

## 8. Nhật ký

| Nhật ký | Nơi lưu |
|---|---|
| Nhật ký giao diện | `pc_app\logs\nhat_ky_<thời gian>.txt`, mọi dòng gửi và nhận với STM32 |
| Nhật ký gắp | `logs\picks_<thời gian>.csv`, mỗi lệnh gắp kèm thời điểm ACK, DONE và kết quả kiểm tra |

Khi báo lỗi cho nhóm, gửi kèm hai file này. Cả hai không đưa lên git.

## 9. Tài liệu khác

| Tài liệu | Nội dung |
|---|---|
| [README.md](README.md) | Mô tả chi tiết code AI và các công cụ dòng lệnh (`python -m src.main`, `tools\…`) |
| [pc_app/HUONG_DAN_HIEU_CHUAN.md](pc_app/HUONG_DAN_HIEU_CHUAN.md) | Quy trình hiệu chuẩn cho người vận hành |
| [docs/LOG_PHAN_HOI_LENH_UART.md](docs/LOG_PHAN_HOI_LENH_UART.md) | Giao thức UART với firmware STM32 |
| [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) | Kế hoạch các Task |
| [CLAUDE.md](CLAUDE.md), [pc_app/CLAUDE.md](pc_app/CLAUDE.md) | Kiến trúc code |
