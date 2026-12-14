# PROJECT CONTEXT – DELTA_AI_VISION
## Bối cảnh dự án, kiến trúc và trạng thái (cập nhật 2026-12-13)

**Project:** DELTA_AI_VISION
**Application:** Computer Vision for Delta Robot Pick-and-Place
**AI Model (mặc định từ 2026-12-09):** YOLO11s-Seg V7 (`weights/yolo11s_seg_v7.pt`); RF-DETR Seg Small còn dùng được bằng `--model rfdetr`
**Programming Language:** Python 3.13.9
**Development Environment:** Windows 11 + Visual Studio Code
**Camera:** USB Webcam 1080p
**Máy chạy:** Lenovo 20WNS1LL00, Intel Core i7-1165G7 (4 nhân / 8 luồng, 2,8 GHz), RAM 16 GB, chạy CPU
**Robot Controller:** STM32F103C8T6
**Current Status:** Task 1–6 đã chạy trên phần cứng thật; Task 7 đã có các phiên gắp thật ngày 03/12, 08/12 và 11/12. Xem PHẦN 0 ngay bên dưới.

> Các phần I–IX bên dưới được viết ngày 2026-12-01, khi dự án mới xong Task 2 với RF-DETR V6. Phần mô tả kiến trúc và nguyên tắc vẫn đúng. Riêng trạng thái, model và các mục "chưa triển khai" đã cũ: **PHẦN 0 là trạng thái hiện hành.**

---

# PHẦN 0. TRẠNG THÁI HIỆN HÀNH (2026-12-13)

## 0.1 Phần mềm

| Task | Nội dung | Trạng thái | Bằng chứng |
|---|---|---|---|
| 1 | Camera (USB, DSHOW, MJPG, yêu cầu 1920×1080 @ 30 FPS) | Xong | `config/camera_config.json` |
| 2 | Nhận dạng + phân đoạn | Xong. Mặc định YOLO11s-Seg V7 từ 09/12 | `src/yolo_detector.py`, `src/models.py`; so sánh trên CPU: YOLO ~57 ms, RF-DETR ~285 ms/khung (`tools/compare_models.py`) |
| 3 | Theo dõi, khóa tọa độ pixel | Đã chạy thật trong các phiên gắp | `src/tracking.py`, `config/tracking_config.json`. Ngưỡng riêng circle 0,35 (chỉnh theo RF-DETR) đã bỏ ngày 14/12/2026; cả ba lớp dùng 0,5. Nên ghi track log với YOLO khi chạy thật |
| 4 | Hiệu chuẩn, Homography | Đã hiệu chuẩn thật bằng các mốc vẽ trên tấm mica | Bản hiện hành 11/12 11:17: 18 điểm fit + 4 điểm kiểm tra; fit RMS 0,85 mm (max 2,03); kiểm tra RMS 1,49 mm (max 1,74). Ống kính: k1/k2 ước lượng từ đường thẳng trên tấm mica (`lens_estimated.json`, không dùng bàn cờ). Vị trí camera đo bằng thước (thị sai, h = 15 mm). Kiểm tra khi khởi động ngày 11/12: OK, lệch 0,2–0,6 mm |
| 5 | An toàn, quy trình gắp | Đã chạy thật | `src/safety.py`, `src/pick_manager.py`; pipeline 2 lệnh; gắp lại đến khi vùng ROI không còn sản phẩm |
| 6 | Giao tiếp STM32 | Đã chạy thật | COM3, 115200 baud, kết thúc dòng CR; giao thức theo `docs/LOG_PHAN_HOI_LENH_UART.md` |
| 7 | Tích hợp robot | Đang thử nghiệm | Log `logs/picks_*.csv` (xem 0.3) |
| GUI | Giao diện PySide6 `pc_app/` | Đã gộp vào repo 09/12 | `pc_app/CLAUDE.md`, `HUONG_DAN_CAI_DAT.md` |

Quyết định đã chốt (13/12):
- Phát hiện tay người **không làm**. Đây chỉ là ý tưởng mở rộng; báo cáo đưa vào hướng phát triển.
- Chính sách gắp lại: gắp đến khi vùng ROI không còn sản phẩm cần gắp (`max_auto_attempts: null`).
- Gốc và trục của tấm mica đã được Trần Phương Nam xác nhận trùng hệ tọa độ robot.
- Thứ tự chọn vật trên máy tính là `nearest_bin` (từ 14/12/2026): vật gần hộp đúng loại của nó nhất được gắp trước; `max_wait_s` (mặc định tắt) ưu tiên vật đã chờ quá lâu.

## 0.2 Báo cáo đồ án, Chương 4 (phần của Hà Ngọc Quốc)

File Word: `DATN_commom.docx`. Kế hoạch đã duyệt 13/12. Làm lần lượt từng mục lớn, mỗi mục chờ duyệt.

| Mục | Trạng thái | Việc còn lại |
|---|---|---|
| Bước 0: chốt vấn đề V1–V12 | Xong (13/12) | — |
| 4.1 Tổng quan hệ thống thị giác | Chưa bắt đầu viết | Điền 4.1.3 (Webcam 1080p, ảnh lắp đặt), 4.1.4 (laptop ở trên), vẽ lại sơ đồ khối theo code |
| 4.2 Dữ liệu và huấn luyện YOLO11s-Seg | Đã có trong Word, cần bổ sung | SAM3 + Roboflow, 115 ảnh gốc; bước chuyển COCO → định dạng YOLO; khởi tạo từ `yolo11s-seg.pt`; tăng cường trực tuyến; hình kết quả Colab |
| 4.3 Thuật toán nhận dạng và tọa độ | Trống (4.3.8 tay người đã bỏ) | Viết từ code |
| 4.4 Hiệu chuẩn và chuyển đổi tọa độ | Đã có, số liệu cũ | Cập nhật 18 + 4 điểm, thêm bù thị sai, sửa câu về kiểm tra trôi mốc |
| 4.5, 4.6 (Nguyễn Tiến Quân) | Đã có | Đã rà soát với code 13/12, có vài điểm cần sửa |
| Đánh số hình/bảng | Chưa làm | Làm cuối cùng: Chương 1 → Hình 1.x, Bảng 1.x, ... |
| Kết quả chạy thật | Đưa vào Chương 5 (mục 5.5) | Thí nghiệm TN1–TN8 trong kế hoạch |

## 0.3 Nhật ký gắp thật (đếm sự kiện thô, chưa phân tích)

| Log | sent | picked | failed_still_present | estop | Ghi chú |
|---|---|---|---|---|---|
| `picks_20261203_233106.csv` | 5 | 5 | 0 | 0 | cú pháp PICK cũ |
| `picks_20261208_220938.csv` | 11 | 11 | 0 | 1 | |
| `picks_20261208_224010.csv` | 41 | 27 | 1 | 9 | 7 timeout, 6 aborted |
| `picks_20261211_111831.csv` | 47 | 35 | 10 | 0 | 3 pick_missed, 2 timeout |
| `picks_20261211_122437.csv` | 29 | 20 | 0 | 14 | 8 aborted |

Các con số trên là số dòng sự kiện trong log, chưa phải tỷ lệ gắp thành công. Muốn đưa vào Chương 5 cần biết kịch bản của từng phiên (số vật, các lần nhấn STOP có chủ đích hay không).

---

# PHẦN I. TỔNG QUAN DỰ ÁN

## 1. Mục tiêu chính

Dự án DELTA_AI_VISION xây dựng hệ thống thị giác máy tính nhằm giúp robot Delta nhận diện hình dạng sản phẩm và xác định vị trí của từng sản phẩm để thực hiện thao tác gắp và phân loại.

Các loại sản phẩm cần nhận diện gồm:

- Circle: Hình tròn.
- Square: Hình vuông.
- Triangle: Hình tam giác.

Hệ thống sử dụng webcam USB kết nối trực tiếp với máy tính. Máy tính thực hiện xử lý ảnh và suy luận bằng mô hình AI. Sau khi xác định được tọa độ sản phẩm, hệ thống sẽ chuyển đổi tọa độ ảnh sang tọa độ mặt phẳng làm việc của robot Delta.

STM32F103 được sử dụng làm bộ điều khiển phần cứng của robot. Máy tính sẽ đảm nhiệm phần AI Vision và truyền dữ liệu tọa độ đến STM32 trong các task sau.

## 2. Kiến trúc tổng thể dự kiến

Luồng hoạt động tổng thể:

WEBCAM  
↓  
COMPUTER / PYTHON  
↓  
IMAGE ACQUISITION  
↓  
RF-DETR SEG SMALL V6  
↓  
OBJECT DETECTION  
↓  
MASK PROCESSING  
↓  
CENTROID EXTRACTION  
↓  
STABLE DETECTION  
↓  
PIXEL COORDINATES (u, v)  
↓  
CAMERA CALIBRATION / HOMOGRAPHY  
↓  
ROBOT COORDINATES (X, Y) IN MM  
↓  
ROBOT SAFETY VALIDATION  
↓  
SERIAL COMMUNICATION  
↓  
STM32F103  
↓  
DELTA ROBOT PICK AND PLACE

Lưu ý: Đây là kiến trúc mục tiêu của toàn dự án. Hiện tại chỉ Task 1 và Task 2 đã hoàn thành. Không được hiểu rằng toàn bộ các khối phía sau đã được triển khai.

## 3. Điều kiện vận hành thực tế

Các thông tin đã xác định:

| Thành phần | Thông tin |
|---|---|
| Camera | USB Webcam |
| Độ phân giải yêu cầu | 1920 × 1080 |
| Vị trí camera | Cố định |
| Góc camera | Camera đặt nghiêng |
| Nền | Màu trắng |
| Băng chuyền | Hệ thống có thể sử dụng hai chế độ |
| Vị trí sản phẩm | Đặt trên mặt phẳng làm việc |
| Chiều cao sản phẩm | Được giả định tương đương trong cấu hình hiện tại |
| Vị trí gắp | Từ phía trên sản phẩm |
| Robot | Delta Robot |
| Vi điều khiển | STM32F103 |

**Điều kiện quan trọng cho các task sau:**

Trong phương án vận hành đã lựa chọn, sản phẩm đứng yên trong vùng camera khi chờ robot gắp.

Do đó:
- Camera vẫn liên tục quan sát.
- AI có thể thực hiện inference theo từng frame được lấy từ camera.
- Hệ thống xác nhận sản phẩm ổn định qua nhiều lần inference.
- Sau khi xác nhận, tọa độ pixel của sản phẩm được lưu lại.
- Tọa độ đã khóa không bị thay đổi chỉ vì một lần inference thất bại.
- Khi sản phẩm di chuyển hoặc biến mất, hệ thống phải cập nhật trạng thái tương ứng.
- Không cần xây dựng hệ thống dự đoán quỹ đạo chuyển động của sản phẩm trong giai đoạn hiện tại.

---

# PHẦN II. TASK 1 – CAMERA ACQUISITION

## 1. Mục tiêu Task 1

Task 1 xây dựng nền tảng kết nối và lấy hình ảnh từ webcam USB trên máy tính.

Mục tiêu không phải xử lý AI mà chỉ đảm bảo hệ thống camera hoạt động ổn định trước khi tích hợp model.

## 2. Các chức năng yêu cầu

Module camera cần hỗ trợ:

1. Mở webcam USB.
2. Chọn camera index.
3. Hỗ trợ các backend:
   - DSHOW.
   - MSMF.
   - ANY.
4. Yêu cầu độ phân giải 1920 × 1080.
5. Yêu cầu FPS 30.
6. Hỗ trợ định dạng MJPG nếu webcam hỗ trợ.
7. Đọc frame trực tiếp từ webcam.
8. Đọc kích thước frame thực tế bằng `frame.shape`.
9. Đo FPS thực tế.
10. Hiển thị thông tin camera.
11. Giải phóng camera đúng cách khi chương trình kết thúc.

## 3. Công nghệ sử dụng

- Python.
- OpenCV (`cv2`).
- NumPy.

OpenCV chịu trách nhiệm:
- Kết nối webcam.
- Đọc frame.
- Lấy thông tin kích thước ảnh.
- Hiển thị ảnh.
- Xử lý phím ESC để thoát.

## 4. Yêu cầu xử lý hình ảnh

Frame webcam được đọc dưới định dạng BGR theo mặc định của OpenCV.

Không được tự ý resize frame gốc trong module camera.

Lý do:

Tọa độ pixel sau này cần được xác định nhất quán với ảnh gốc của camera. Nếu resize hoặc thay đổi tỷ lệ ảnh không được kiểm soát, việc chuyển đổi tọa độ sang robot có thể sai lệch.

Độ phân giải yêu cầu không đồng nghĩa webcam chắc chắn đang xuất ảnh ở độ phân giải đó. Chương trình phải đọc và hiển thị kích thước thực tế.

## 5. Cấu trúc module

File chính:

`src/camera.py`

Các thành phần đã được yêu cầu xây dựng:

### CameraConfig

Chứa cấu hình:
- camera_index.
- requested_width.
- requested_height.
- requested_fps.
- backend.
- fourcc.
- strict_resolution.

### USBCamera

Quản lý webcam:

- `open()`: mở camera.
- `read()`: lấy frame.
- `get_frame_info()`: lấy thông tin frame.
- `get_camera_info()`: lấy thông tin camera.
- `release()`: giải phóng camera.

Tên hàm và giao diện thực tế phải được kiểm tra từ code hiện có, không tự ý thay đổi API khi tích hợp Task 2.

## 6. Cấu hình camera

File:

`config/camera_config.json`

Cấu hình dự kiến:

```json
{
  "camera_index": 0,
  "requested_width": 1920,
  "requested_height": 1080,
  "requested_fps": 30,
  "backend": "DSHOW",
  "fourcc": "MJPG",
  "strict_resolution": false
}
```

Các thông số trên là thông số yêu cầu camera, không phải cam kết phần cứng thực sự đạt được.

## 7. Kết quả Task 1

Task 1 đã hoàn thành.

Các kết quả cần được duy trì:

- Dự án có cấu trúc thư mục rõ ràng.
- Webcam USB kết nối được với máy tính.
- Chương trình đọc được frame.
- Có thể hiển thị webcam.
- Có thể thoát bằng ESC.
- Camera được giải phóng khi kết thúc chương trình.
- Chưa tích hợp model AI ở Task 1.

Không viết lại module camera nếu không có lỗi được xác định.

---

# PHẦN III. TASK 2 – AI OBJECT DETECTION & SEGMENTATION

## 1. Mục tiêu Task 2

Task 2 tích hợp mô hình RF-DETR Seg Small V6 vào luồng camera của Task 1.

Mục tiêu:

- Nhận diện hình dạng sản phẩm.
- Xác định vị trí từng sản phẩm trên ảnh.
- Phân đoạn sản phẩm bằng segmentation mask.
- Tính tọa độ tâm pixel.
- Hiển thị confidence.
- Hiển thị kết quả trực tiếp trên webcam.

Task 2 chưa thực hiện chuyển đổi pixel sang tọa độ robot.

## 2. Mô hình AI

Sử dụng:

**RF-DETR Seg Small V6**

Thông tin:

| Thuộc tính | Giá trị |
|---|---|
| Framework | RF-DETR |
| Package version đã sử dụng khi đánh giá | 1.12.1 |
| Model | RF-DETR Seg Small |
| Model type | Instance Segmentation |
| Resolution | 384 |
| Number of classes | 3 |
| Checkpoint | checkpoint_best_ema.pth |

Checkpoint được huấn luyện trong Google Colab, fine-tune từ V5 bằng bộ dữ liệu V6 đã được làm sạch.

Đường dẫn nguồn trên Google Drive:

`My Drive/RFDETR_Training/V6_Clean_384_Finetune_V5/checkpoint_best_ema.pth`

Đường dẫn dự kiến trong dự án Windows:

`weights/checkpoint_best_ema.pth`

Tên file thực tế phải được kiểm tra trong thư mục `weights/`. Nếu file đang có hậu tố `(1)`, cần thống nhất tên file và cấu hình đường dẫn tương ứng.

Không được nhầm checkpoint V5 gốc với checkpoint V6 fine-tune từ V5.

## 3. Class mapping

Model có 3 class:

| Class ID | Class Name |
|---|---|
| 0 | circle |
| 1 | square |
| 2 | triangle |

Đây là mapping phải được giữ nguyên trong toàn bộ dự án.

Không được tự ý thay đổi thứ tự class, gán lại ID hoặc chuyển đổi mapping nếu không có bằng chứng từ checkpoint và dataset.

## 4. Kết quả đánh giá V6 trên tập TEST

Kết quả đã được đánh giá trước đó trong Google Colab:

| Metric | Kết quả |
|---|---:|
| bbox mAP@50:95 | 76.70% |
| bbox mAP@50 | 91.88% |
| bbox mAP@75 | 84.95% |
| mAR | 89.80% |
| F1 | 87.88% |
| Precision | 82.61% |
| Recall | 94.12% |
| Segmentation mAP@50:95 | 78.53% |
| Segmentation mAP@50 | 91.88% |

AP@50:95 theo từng class:

| Class | AP@50:95 |
|---|---:|
| Circle | 58.71% |
| Square | 78.73% |
| Triangle | 92.67% |

Nhận xét:

- Triangle có kết quả tốt nhất.
- Square có kết quả khá tốt.
- Circle là class cần tiếp tục theo dõi và đánh giá trên webcam thực tế.
- Kết quả TEST chỉ có 19 ảnh, do đó cần kiểm tra thêm trên dữ liệu camera thực tế trước khi kết luận về khả năng vận hành.

Không được khẳng định model đạt độ chính xác 95% trên môi trường robot chỉ dựa trên kết quả này.

## 5. Luồng xử lý Task 2

Luồng xử lý hiện tại:

1. Khởi tạo webcam.
2. Khởi tạo RF-DETR Seg Small V6.
3. Đọc frame từ webcam.
4. Đưa frame vào model inference.
5. Nhận kết quả detection.
6. Lấy class ID và class name.
7. Lấy confidence.
8. Lấy bounding box.
9. Lấy segmentation mask.
10. Xử lý detection trùng lặp nếu có.
11. Tính centroid từ mask.
12. Chuyển tọa độ centroid về hệ pixel ảnh gốc.
13. Vẽ mask, bounding box, class, confidence và pixel coordinates.
14. Hiển thị lên cửa sổ webcam.
15. Tiếp tục xử lý frame tiếp theo.

Model chỉ nên được khởi tạo một lần khi chương trình bắt đầu.

Không khởi tạo lại model trong mỗi vòng lặp webcam.

## 6. Detection output

Các thông tin quan trọng của mỗi detection:

- `class_id`
- `class_name`
- `confidence`
- `xyxy`
- `mask`
- `centroid`

Cấu trúc dữ liệu nội bộ nên thống nhất để các module sau có thể sử dụng.

Ví dụ về một detection:

```python
{
    "class_id": 0,
    "class_name": "circle",
    "confidence": 0.957,
    "bbox": [x1, y1, x2, y2],
    "centroid": [u, v],
    "mask": mask_array
}
```

Đây là cấu trúc minh họa. AI Agent phải kiểm tra output thực tế của model và các module hiện tại trước khi chuẩn hóa dữ liệu.

## 7. Centroid extraction

Mục tiêu của centroid là tìm tâm đại diện của từng sản phẩm.

Ưu tiên sử dụng segmentation mask để tính tâm thay vì chỉ sử dụng tâm bounding box.

Với mask nhị phân, centroid được tính theo:

\[
u_c=\frac{\sum_{u,v}uM(u,v)}{\sum_{u,v}M(u,v)}
\]

\[
v_c=\frac{\sum_{u,v}vM(u,v)}{\sum_{u,v}M(u,v)}
\]

Trong đó:

- `M(u,v)` là giá trị mask tại pixel.
- `u_c` là tọa độ tâm theo trục ngang.
- `v_c` là tọa độ tâm theo trục dọc.

Quy ước:
- Gốc tọa độ ảnh ở góc trên bên trái.
- Trục u tăng từ trái sang phải.
- Trục v tăng từ trên xuống dưới.
- Đơn vị là pixel.

Nếu mask rỗng hoặc không hợp lệ, phải có phương án xử lý an toàn, không trả về tọa độ giả.

**Quan trọng:** Tọa độ centroid phải nằm trong hệ tọa độ của frame webcam gốc 1920 × 1080 (nếu webcam thực tế xuất đúng độ phân giải này).

RF-DETR sử dụng resolution 384 cho inference, nhưng tọa độ output phải được quy đổi đúng về kích thước ảnh gốc trước khi dùng cho Homography.

Không được áp dụng Homography lên tọa độ của ảnh resize nếu chưa chuyển về hệ tọa độ đã hiệu chuẩn.

## 8. Duplicate Detection và Mask NMS

Trong quá trình đánh giá V6 đã từng xuất hiện các detection trùng nhau trên cùng một sản phẩm.

Ví dụ:
- Hai detection cùng class circle có bounding box gần như trùng nhau.
- Hai detection có thể cùng đại diện cho một sản phẩm.

Do đó cần có bước hậu xử lý để loại detection trùng.

Mask NMS hoặc phương pháp overlap-based suppression là bước xử lý độc lập sau model inference.

Không nhầm Mask NMS với chức năng đã được model học.

Nguyên tắc:
- Không loại hai sản phẩm thật chỉ vì chúng nằm gần nhau.
- Phải sử dụng overlap và class phù hợp.
- Có thể kết hợp confidence để chọn detection đại diện.
- Phải kiểm tra trường hợp hai sản phẩm chồng lấn một phần.

AI Agent phải đọc implementation hiện tại của `mask_nms.py`, không tự viết lại nếu đang hoạt động đúng.

## 9. Giao diện hiển thị Task 2

Task 2 đã chạy thử nghiệm trực tiếp với webcam.

Giao diện hiện tại hiển thị:

- Tên hệ thống: DELTA AI VISION – RF-DETR V6.
- Độ phân giải camera.
- Tên model.
- Số lượng object được phát hiện.
- FPS.
- Inference time.
- Class name.
- Object ID hoặc thứ tự detection.
- Confidence.
- Pixel coordinates.
- Segmentation mask.
- Bounding box.
- Centroid marker.

Các class được hiển thị bằng màu khác nhau.

Trong ảnh thử nghiệm:
- Triangle được hiển thị bằng màu tím/hồng.
- Square được hiển thị bằng màu xanh lá.
- Circle được hiển thị bằng màu xanh dương.

Giao diện có các phím thao tác:
- ESC: Quit.
- S: Save.
- M: Toggle Mask.
- B: Toggle Bounding Box.
- C: Toggle Centroid.

AI Agent cần kiểm tra code thực tế để xác nhận các phím này vẫn đang được giữ nguyên.

## 10. Kết quả chạy webcam thực tế

Task 2 đã chạy thành công trên webcam USB.

Thông tin hiển thị trong ảnh thử nghiệm:

- Camera: 1920 × 1080.
- Model: RF-DETR Seg Small V6 (384).
- Detected Objects: 7.
- FPS: khoảng 1.6.
- Inference Time: khoảng 505.8 ms.

Ví dụ một số detection trên ảnh:

| Class | Confidence | Pixel |
|---|---:|---|
| Square | 97.4% | (906, 393) |
| Triangle | 92.9% | (554, 335) |
| Square | 92.6% | (666, 583) |
| Triangle | 91.7% | (784, 291) |
| Circle | 57.7% | (508, 521) |
| Circle | 57.5% | (828, 528) |

Đây là dữ liệu đọc từ ảnh chụp màn hình thử nghiệm, chỉ mang tính minh họa cho một thời điểm, không phải bộ kết quả benchmark cố định.

## 11. Vấn đề đã phát hiện sau Task 2

Khi webcam chạy liên tục, hai hình tròn đôi lúc xuất hiện rồi biến mất.

Các nguyên nhân có thể:
- Confidence của circle tương đối thấp.
- Confidence dao động quanh detection threshold.
- Segmentation mask thay đổi theo từng frame.
- Điều kiện ánh sáng hoặc bóng đổ.
- Model chưa đủ ổn định trên hình ảnh webcam thực tế.

Chưa có bằng chứng đủ để kết luận chỉ một nguyên nhân cụ thể.

FPS thấp cũng là một yếu tố cần lưu ý:

- Inference khoảng 505.8 ms.
- Tương đương khoảng 1.6–2 inference mỗi giây.
- Webcam có thể lấy frame nhanh hơn tốc độ inference.
- Không được nhầm số frame camera với số lần model thực sự inference.

Không được tự ý thay đổi checkpoint, retrain model hoặc giảm resolution chỉ để giải quyết hiện tượng nhấp nháy trước khi phân tích log và xác định nguyên nhân.

---

# PHẦN IV. CẤU TRÚC DỰ ÁN

Cấu trúc dự án đã được tạo trong Task 1:

```text
DELTA_AI_VISION/
│
├── .venv/
│
├── calibration/
│   └── .gitkeep
│
├── config/
│   ├── camera_config.json
│   └── robot_config.json
│
├── logs/
│
├── src/
│   ├── __init__.py
│   ├── camera.py
│   ├── detector.py
│   ├── centroid.py
│   ├── mask_nms.py
│   ├── calibration.py
│   ├── coordinate_transform.py
│   ├── safety.py
│   ├── robot_communication.py
│   ├── visualizer.py
│   ├── tracking.py
│   └── main.py
│
├── tests/
│   ├── __init__.py
│   ├── test_camera.py
│   ├── test_centroid.py
│   ├── test_mask_nms.py
│   └── test_coordinate_transform.py
│
├── weights/
│   ├── .gitkeep
│   └── checkpoint_best_ema.pth
│
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

Đây là cấu trúc mục tiêu đã được xây dựng hoặc dự kiến. AI Agent phải kiểm tra cây thư mục thực tế trước khi chỉnh sửa vì một số module có thể mới chỉ là skeleton hoặc TODO.

Không được mặc định rằng tất cả các module đều đã hoàn thành.

## Vai trò các module

| File | Chức năng |
|---|---|
| `camera.py` | Kết nối và đọc webcam |
| `detector.py` | Khởi tạo và chạy RF-DETR V6 |
| `centroid.py` | Tính tâm sản phẩm từ mask |
| `mask_nms.py` | Loại detection trùng lặp |
| `calibration.py` | Hiệu chuẩn camera |
| `coordinate_transform.py` | Chuyển tọa độ pixel sang tọa độ robot |
| `safety.py` | Kiểm tra giới hạn và điều kiện an toàn |
| `robot_communication.py` | Giao tiếp với STM32 |
| `visualizer.py` | Hiển thị kết quả nhận diện |
| `tracking.py` | Theo dõi sản phẩm qua các lần inference |
| `main.py` | Điều phối chương trình |

---

# PHẦN V. CÁC THÔNG SỐ VÀ NGUYÊN TẮC PHẢI BẢO TOÀN

## 1. Model

- RF-DETR Seg Small V6.
- Checkpoint V6 fine-tuned từ V5.
- Resolution 384.
- 3 classes.
- Không tự ý đổi model sang RF-DETR detection thường.
- Không tự ý đổi sang model khác.

## 2. Class mapping

```python
CLASS_NAMES = {
    0: "circle",
    1: "square",
    2: "triangle"
}
```

## 3. Pixel coordinate

Sử dụng:
- u: horizontal pixel.
- v: vertical pixel.
- Origin: top-left.
- Unit: pixel.
- Coordinate frame: original webcam frame.

## 4. Camera

- Camera fixed.
- USB webcam kết nối máy tính.
- Yêu cầu 1920 × 1080.
- Không resize ảnh gốc trong module camera.
- Đọc kích thước thực tế của frame.

## 5. Robot

- Robot Delta sử dụng STM32F103.
- Máy tính đảm nhiệm AI Vision.
- Chưa triển khai giao tiếp thực tế với STM32.
- Chưa có tọa độ robot thực tế được xác nhận.
- Không tự tạo giá trị X, Y, Z hoặc robot workspace.
- Không được tự động gửi lệnh gắp.

---

# PHẦN VI. NHỮNG GÌ CHƯA ĐƯỢC TRIỂN KHAI

Các phần sau chưa thuộc phạm vi Task 1 và Task 2:

1. Temporal Detection Stabilization.
2. Object ID tracking ổn định.
3. Coordinate Locking.
4. Camera Calibration thực tế.
5. Homography.
6. Chuyển đổi pixel sang tọa độ robot mm.
7. Delta inverse kinematics.
8. Robot workspace validation.
9. Robot safety logic hoàn chỉnh.
10. Serial communication với STM32.
11. Điều khiển robot tự động.
12. Xác nhận sản phẩm đã được gắp thành công.

Không được nhầm các module đã tạo file với module đã triển khai thuật toán thực tế.

---

# PHẦN VII. HƯỚNG PHÁT TRIỂN TIẾP THEO

## TASK 3 – STABLE DETECTION & COORDINATE LOCKING

Mục tiêu:
- Ổn định detection qua nhiều lần inference.
- Tạo ID riêng cho từng sản phẩm.
- Ghép detection của cùng một sản phẩm giữa các lần inference.
- Xử lý detection mất tạm thời.
- Xác nhận sản phẩm ổn định.
- Khóa tọa độ pixel.
- Giải phóng tọa độ khi sản phẩm được xác nhận biến mất.
- Hiển thị trạng thái sản phẩm.

Trạng thái dự kiến:

- DETECTED.
- CONFIRMING.
- LOCKED.
- LOST.
- REMOVED.

Do sản phẩm đứng yên khi chờ gắp, có thể sử dụng khoảng cách centroid, IoU và class ID để ghép detection.

Các tham số như window size, minimum hits, confidence threshold và position tolerance phải nằm trong file cấu hình riêng.

Không được dùng một lần inference lỗi để xóa tọa độ LOCKED.

Không được giữ tọa độ cũ nếu sản phẩm đã di chuyển đáng kể.

## TASK 4 – CAMERA CALIBRATION & HOMOGRAPHY

Mục tiêu:

Chuyển đổi tọa độ pixel `(u, v)` sang tọa độ trên mặt phẳng làm việc robot `(X, Y)` tính bằng mm.

Camera cố định và mặt phẳng làm việc được giả định là phẳng.

Sử dụng các cặp điểm tương ứng:

- Điểm pixel từ ảnh camera.
- Điểm tọa độ robot đo thực tế.

Cần tối thiểu 4 cặp điểm không thẳng hàng để tính Homography.

Ưu tiên đo nhiều điểm hơn và có điểm kiểm tra độc lập.

Nếu ảnh bị méo đáng kể, cần xem xét hiệu chuẩn và hiệu chỉnh distortion trước khi tính Homography.

Không tự tạo các điểm calibration hoặc thông số robot.

## TASK 5 – ROBOT COORDINATE & SAFETY

Mục tiêu:

- Kiểm tra tọa độ robot.
- Kiểm tra giới hạn workspace.
- Kiểm tra vùng an toàn.
- Kiểm tra tọa độ gắp có hợp lệ không.
- Tách logic nhận diện khỏi logic điều khiển robot.

Không điều khiển robot thực tế khi chưa xác nhận các giới hạn phần cứng và quy trình an toàn.

## TASK 6 – STM32 COMMUNICATION

Mục tiêu:

- Xác định giao thức truyền dữ liệu.
- Thiết kế packet.
- Truyền tọa độ và class sản phẩm.
- Kiểm tra dữ liệu nhận được.
- Xử lý timeout và lỗi truyền thông.

Không tự đoán baud rate, chân kết nối hoặc protocol khi chưa có thông tin phần cứng.

## TASK 7 – DELTA ROBOT INTEGRATION

Mục tiêu:

- Tích hợp AI Vision.
- Tích hợp tọa độ robot.
- Tích hợp STM32.
- Thử nghiệm gắp sản phẩm.
- Đánh giá độ chính xác gắp.
- Đánh giá thời gian xử lý toàn hệ thống.

---

# PHẦN VIII. HƯỚNG DẪN BẮT BUỘC CHO AI AGENT TIẾP QUẢN

AI Agent phải đóng vai trò kỹ sư Computer Vision và Robotics, có nhiệm vụ tiếp tục phát triển dự án DELTA_AI_VISION.

## 1. Đọc code trước khi sửa

Trước mỗi Task:

1. Đọc tài liệu PROJECT_CONTEXT.md.
2. Kiểm tra cấu trúc thư mục.
3. Đọc các file liên quan.
4. Xác định module nào đã hoạt động.
5. Xác định module nào mới là skeleton.
6. Kiểm tra API và kiểu dữ liệu giữa các module.
7. Không tự ý viết lại module đang hoạt động.

## 2. Phát triển từng Task

- Chỉ triển khai Task được giao.
- Không tự ý triển khai trước các Task sau.
- Không chỉnh sửa ngoài phạm vi nếu không cần thiết.
- Không xóa dữ liệu hoặc checkpoint.
- Không thay đổi class mapping.
- Không retrain model nếu chưa có yêu cầu.
- Không tự ý cài package vào môi trường.
- Không tự ý mở webcam nếu chưa được cho phép.
- Không tự ý mở cổng Serial hoặc điều khiển robot.

## 3. Quy trình kiểm thử

Sau khi triển khai:

1. Kiểm tra cú pháp.
2. Kiểm tra import.
3. Chạy unit test.
4. Kiểm tra tương thích API.
5. Báo rõ các phần chưa thể kiểm tra.
6. Chỉ yêu cầu người dùng chạy webcam khi cần kiểm thử phần cứng.
7. Không báo hoàn thành nếu chưa có kết quả kiểm tra tương ứng.

## 4. Quy tắc về tọa độ

Đây là quy tắc đặc biệt quan trọng.

Không được nhầm lẫn:

- Bounding Box center.
- Mask centroid.
- Image pixel coordinates.
- Robot plane coordinates.
- Delta joint coordinates.

Các hệ tọa độ phải được đặt tên rõ ràng.

Pixel coordinates sử dụng `(u, v)`.

Robot plane coordinates sử dụng `(X, Y)` tính bằng mm.

Delta joint coordinates là góc hoặc vị trí các khớp theo quy ước điều khiển thực tế.

Không được dùng tọa độ pixel trực tiếp để điều khiển robot.

## 5. Quy tắc an toàn

Trong toàn bộ quá trình phát triển:

- Không tự động kích hoạt robot.
- Không gửi lệnh gắp khi chưa được người dùng cho phép.
- Không sử dụng tọa độ chưa calibration.
- Không dùng tọa độ LOCKED đã lỗi thời.
- Không bỏ qua kiểm tra workspace.
- Không giả định sản phẩm biến mất đồng nghĩa đã gắp thành công.

## 6. Cách báo cáo cho người dùng

Sau mỗi Task, báo cáo bằng tiếng Việt:

1. Mục tiêu đã hoàn thành.
2. Các file đã tạo.
3. Các file đã sửa.
4. Thuật toán đã triển khai.
5. Các thông số cấu hình.
6. Các lệnh chạy.
7. Kết quả kiểm thử.
8. Những lỗi còn tồn tại.
9. Những điều người dùng cần kiểm tra trên phần cứng.
10. Đề xuất Task tiếp theo.

Ưu tiên code rõ ràng, có chú thích, dễ bảo trì, dễ kiểm thử và phù hợp với đồ án kỹ thuật.

---

# PHẦN IX. TÓM TẮT TRẠNG THÁI (2026-12-01, ĐÃ CŨ – XEM PHẦN 0)

| Task | Nội dung | Trạng thái |
|---|---|---|
| Task 1 | Camera Acquisition | COMPLETED |
| Task 2 | RF-DETR V6 Detection & Segmentation | COMPLETED |
| Task 3 | Stable Detection & Coordinate Locking | IMPLEMENTED – unit test đạt, chờ nghiệm thu trên webcam |
| Task 4 | Camera Calibration & Homography | SOFTWARE READY – unit test (dữ liệu giả lập) đạt, chờ đo điểm mốc thực tế |
| Task 5 | Robot Coordinate & Safety | SOFTWARE READY – quy trình gắp chạy được ở dry-run, chờ thông số workspace/Z/vị trí thả |
| Task 6 | STM32 Communication | TRANSPORT READY – SerialLink theo cấu hình, chờ giao thức/baud từ firmware |
| Task 7 | Delta Robot Integration | PENDING |

**Trạng thái hiện tại của dự án:**

Task 1 và Task 2 đã được chạy thử nghiệm thành công trên webcam thực tế.

Model V6 nhận diện được circle, square và triangle, đồng thời xuất confidence, segmentation mask, bounding box và pixel centroid.

Vấn đề đang được ghi nhận là detection của một số sản phẩm hình tròn chưa ổn định giữa các lần inference.

Task tiếp theo cần giải quyết vấn đề này bằng cơ chế temporal confirmation, object matching và coordinate locking.

**Ưu tiên phát triển:**

Ổn định detection → Khóa tọa độ pixel → Calibration → Homography → Robot safety → STM32 → Robot picking.

Không được bỏ qua thứ tự này.
