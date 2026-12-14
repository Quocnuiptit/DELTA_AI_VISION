# Hướng dẫn hiệu chuẩn lại khi camera bị lệch

Tài liệu này dành cho ứng dụng DELTA AI VISION. Khi kết quả hiệu chuẩn không đạt, **không bật START và không cho robot gắp** cho đến khi hoàn tất kiểm tra lại.

## 1. Chuẩn bị

1. Dọn toàn bộ sản phẩm khỏi tấm mica; giữ mặt tấm mica và các dấu hiệu chuẩn nhìn rõ.
2. Đưa robot về vị trí chờ bằng **HOME**. Giữ nút dừng khẩn cấp phần cứng trong tầm với.
3. Đảm bảo ánh sáng ổn định, không có tay hoặc vật che dấu. Trong GUI chọn đúng camera USB.
4. Kết nối ứng dụng. Chương trình tự kiểm tra hiệu chuẩn sau khi nhận được hình đầu tiên. Có thể bấm **Kiểm tra hiệu chuẩn** để kiểm tra lại; trong khi kiểm tra không cho robot nhận lệnh gắp mới.

## 2. Xử lý kết quả trên GUI

- **OK** — sai lệch tối đa không quá 1 mm theo checker. Kiểm tra chấm đỏ gốc robot và khung ROI trên ảnh có nằm đúng vị trí thật không, rồi chuyển sang mục 5.
- **FIX** — checker ước lượng được camera dịch nhẹ, tối đa 10 mm, với các dấu đủ nhất quán. Bấm **Áp dụng hiệu chỉnh**, xác nhận lưu, sau đó bấm **Kiểm tra hiệu chuẩn** lần nữa. Chỉ tiếp tục khi lần kiểm tra mới báo **OK**.
- **BLOCK/Không đạt** — không áp dụng hiệu chỉnh và không gắp. Nếu báo thiếu dấu, làm sạch tấm mica, dọn vật che, kiểm tra ánh sáng và thử kiểm tra lại. Nếu camera đã dịch nhiều, bị xoay, giá camera bị thay đổi hoặc kết quả vẫn không đạt, thực hiện hiệu chuẩn toàn phần bên dưới.

Ngưỡng trong checker hiện tại: OK đến 1 mm; FIX trên 1 mm đến 10 mm nếu đủ dấu và sai số fit đạt điều kiện; dịch lớn hơn 10 mm hoặc các dấu không nhất quán sẽ bị chặn. Đây là ngưỡng phần mềm, không thay thế việc kiểm tra trực quan và thử nghiệm có giám sát.

## 3. Hiệu chuẩn Homography toàn phần

Ngắt kết nối GUI trước khi mở công cụ hiệu chuẩn để công cụ có thể sử dụng camera. Mở PowerShell tại thư mục gốc repository:

```powershell
.\.venv\Scripts\Activate.ps1
python tools/recalibrate.py --click
```

1. Chọn lần lượt bốn giao điểm trục với cạnh ngoài của ô vuông trên tấm mica, theo thứ tự **X+, Y+, X-, Y-** (khoảng ±130 mm).
2. Chờ công cụ tìm các dấu còn lại và hiển thị trục/lưới tọa độ.
3. So sánh trục và lưới với dấu thật trên tấm mica. Nhấn **Y** để lưu khi khớp; nhấn **N** để làm lại nếu chưa khớp.
4. Bản calibration cũ được lưu trong `calibration/history/` trước khi bị thay thế.

Không lưu calibration nếu trục X/Y, gốc tọa độ hoặc lưới mm không khớp với tấm mica.

## 4. Cập nhật ROI và vị trí camera khi cần

ROI được lưu theo pixel nên có thể lệch khỏi vùng robot sau khi camera dịch. Nếu khung ROI trên ảnh không còn đúng, tạo lại:

```powershell
python tools/define_roi.py
```

Vẽ lại vùng robot thực sự có thể gắp, lưu theo hướng dẫn trên màn hình, rồi thoát công cụ. Nếu camera đã thay đổi vị trí hoặc độ cao, đo lại tâm ống kính theo hệ tọa độ robot (X, Y, H; mm) và hiệu chuẩn lại với thông tin đó:

```powershell
python tools/recalibrate.py --camera-mm X Y H
```

Thay `X Y H` bằng số đo thật; không dùng giá trị ước lượng. Thông tin này được dùng để bù parallax cho sản phẩm cao hơn mặt phẳng hiệu chuẩn.

## 5. Xác nhận trước khi chạy

1. Kết nối lại GUI và chờ kiểm tra hiệu chuẩn hoàn tất.
2. Bấm **Kiểm tra hiệu chuẩn**; xác nhận kết quả **OK** và sai lệch nằm trong ngưỡng.
3. Kiểm tra chấm đỏ gốc robot và ROI trên hình trực tiếp. Đảm bảo đúng camera và độ phân giải như lúc hiệu chuẩn.
4. Chỉ sau các bước trên mới đặt sản phẩm và chạy thử một lần gắp có giám sát. Giữ dừng khẩn cấp phần cứng sẵn sàng.

Nếu calibration vẫn báo BLOCK, sai kích thước ảnh, hoặc overlay không khớp, dừng tại đây và kiểm tra camera, độ phân giải, dấu hiệu chuẩn và ROI. Không bỏ qua kiểm tra để chạy robot.

## 6. Chuyển model từ YOLO sang RF-DETR

Ứng dụng GUI nhận tham số model viết thường, chính xác là **`rfdetr`**. `RF-DETR` hoặc `RF-DETR` viết hoa có dấu gạch nối không phải giá trị hợp lệ.

Chạy GUI từ thư mục gốc repository:

```powershell
.\pc_app\chay.bat --model rfdetr
```

Hoặc chạy vision CLI:

```powershell
.\.venv\Scripts\python.exe -m src.main --model rfdetr
```

RF-DETR cần checkpoint cục bộ `weights\checkpoint_best_ema.pth` và dependencies trong môi trường dự án, gồm `rfdetr` và PyTorch. Checkpoint không được tải tự động; nếu thiếu, chép đúng file được cung cấp vào `weights\` trước khi chạy.

Phần sau bộ detector dùng cùng định dạng detection (class, confidence, bbox, mask) nên NMS, centroid, tracker, Pick Manager, calibration và giao thức robot dùng chung; không cần đổi cấu hình Homography chỉ vì đã chọn model khác. Tuy vậy, **kết quả không hoàn toàn giống nhau**: model, mask, confidence, centroid và tốc độ inference có thể khác. Trước khi cho robot chạy tự động, xem mask/tâm trên camera và thực hiện thử gắp có giám sát. Chuyển model không thay thế bước kiểm tra camera và hiệu chuẩn.

## Tham chiếu trong source

- Ngưỡng và logic drift check: `src/calib_check.py`.
- Áp dụng hiệu chỉnh và gate gắp: `src/main.py`, `src/pick_manager.py`.
- Quy trình hiệu chuẩn: `tools/recalibrate.py`, `tools/define_roi.py`.
- Hướng dẫn chi tiết hiện có: `pc_app/HUONG_DAN_HIEU_CHUAN.md`.
