# Hướng dẫn hiệu chuẩn camera – robot

Hiệu chuẩn là phép đổi tọa độ của sản phẩm từ **pixel trên ảnh** sang **mm của robot**. Nếu camera xê dịch dù chỉ một chút, robot sẽ gắp lệch. Với cách đặt camera hiện tại, **1 pixel ≈ 0,3–0,4 mm**. Camera chỉ cần lệch khoảng 8–10 pixel là đã vượt sai số gắp cho phép (3 mm).

## 1. Các file liên quan

Tất cả nằm trong thư mục gốc của repo `DELTA_AI_VISION/` (thư mục cha của `pc_app/`).

| File | Nội dung | Tạo bằng |
|---|---|---|
| `calibration/homography.json` | Phép đổi pixel → mm (file chính) | `tools/recalibrate.py` hoặc nút **Áp dụng hiệu chỉnh** |
| `calibration/points.json` | Vị trí các mốc trên ảnh lúc hiệu chuẩn, dùng làm chuẩn để so | như trên |
| `calibration/camera_position.json` | Vị trí ống kính đo bằng thước, dùng để bù chiều cao sản phẩm (`product_height_mm` trong `config/robot_config.json`, hiện 15 mm) | `tools/recalibrate.py --camera-mm X Y H` |
| `calibration/lens_estimated.json` | Mô hình méo ống kính (ước lượng tự động) | `tools/recalibrate.py` |
| `config/workspace_roi.json` | Vùng gắp, tính bằng **pixel** (khung xanh lá trên ảnh) | `tools/define_roi.py` |
| `calibration/history/<thời gian>/` | Bản cũ, tự chép ra trước mỗi lần ghi đè | tự động |

## 2. pc_app kiểm tra hiệu chuẩn thế nào

1. Bấm **Kết nối**. Khoảng 1,5 giây sau khi có hình, chương trình tự kiểm tra một lần.
2. Chương trình tìm các nét vẽ trên tấm mica (tâm, góc các ô ±60, ±70, ±130 mm; khoảng 23 mốc). Mỗi mốc được so với vị trí của nó **lúc hiệu chuẩn**. Mốc bị sản phẩm hoặc đầu hút che được tự bỏ qua, miễn là còn ít nhất 10 mốc khớp nhau.
3. Kết quả hiện ở khung **HIỆU CHUẨN**. Trong 15 giây sau mỗi lần kiểm tra, các mốc được vẽ lên ảnh: **xanh** là lệch ≤ 1 mm, **cam** là lệch (kèm số mm).

| Kết quả | Ý nghĩa | Nút START |
|---|---|---|
| **OK** (chữ xanh) | Camera lệch ≤ 1 mm so với lúc hiệu chuẩn | Bấm được |
| **FIX** (chữ cam) | Camera xê dịch nhẹ (≤ 10 mm), đo được rõ ràng | Khóa, tới khi bấm **Áp dụng hiệu chỉnh** |
| **Không đạt** (chữ đỏ) | Thấy quá ít mốc, các mốc không khớp nhau, hoặc camera lệch quá nhiều | Khóa |

Ngoài nút START bị khóa, phần mềm còn tự chặn mọi lệnh gắp khi hiệu chuẩn chưa đạt.

Có thể bấm **Kiểm tra hiệu chuẩn** bất cứ lúc nào, mất khoảng 1 giây. Trong lúc kiểm tra, robot không nhận lệnh gắp mới.

## 3. Trước mỗi buổi chạy robot

1. Dọn hết sản phẩm khỏi tấm mica. Robot ở vị trí chờ: bấm **HOME** và chờ `READY`.
2. Ánh sáng ổn định, không có bóng tay hay vật lạ trên tấm mica.
3. Nhìn ảnh: **chấm đỏ** (gốc robot 0, 0) phải nằm đúng giao điểm hai trục vẽ ở tâm tấm mica. **Khung xanh lá** (vùng gắp) phải nằm đúng chỗ.
4. Bấm **Kiểm tra hiệu chuẩn**. Thấy **OK** thì đặt sản phẩm và bấm **START**.

## 4. Dấu hiệu hiệu chuẩn bị lệch

- Robot gắp hụt, và hụt **cùng một hướng** ở nhiều vị trí.
- Chấm đỏ không còn nằm ở tâm tấm mica, hoặc khung xanh lá lệch khỏi vùng vẽ.
- Ảnh có cảnh báo **SCENE SHIFT**: nhiều sản phẩm cùng dịch theo một hướng, tức camera hoặc bàn bị xê dịch.
- Kiểm tra hiệu chuẩn báo **FIX** hoặc **Không đạt**.
- Vừa có người chạm vào giá camera, chỉnh camera, hoặc di chuyển bàn / tấm mica.

## 5. Xử lý theo từng trường hợp

### A. FIX – camera xê dịch nhẹ (dưới 10 mm)
1. Bấm **Áp dụng hiệu chỉnh** rồi xác nhận Yes. Bản cũ được chép vào `calibration/history/<thời gian>_check/`.
2. Bấm **Kiểm tra hiệu chuẩn** lần nữa để xác nhận. Kết quả phải là **OK**.

Cách này chỉ trừ phần camera xê dịch, vẫn giữ bản hiệu chuẩn gốc.

Nếu camera bị xê dịch nhiều lần cộng dồn, hoặc khung xanh lá lệch thấy rõ, hãy làm thêm bước D.

### B. Không đạt – "chỉ thấy N mốc" hoặc "chỉ N mốc khớp nhau"
Thường do sản phẩm, tay hay đầu hút che mốc, hoặc do phản sáng.
1. Dọn tấm mica, bấm **HOME**, chỉnh lại ánh sáng.
2. Bấm **Kiểm tra hiệu chuẩn** lại.
3. **Tấm mica đã trống mà vẫn lỗi** nghĩa là camera đã lệch nhiều. Chương trình tìm mốc quanh vị trí cũ nên không thấy. Làm tiếp bước C.

### C. Camera lệch nhiều, bị xoay, hoặc vừa lắp lại – hiệu chuẩn lại từ nét vẽ
Không cần robot chạy, mất khoảng 2 phút.
1. Trong pc_app bấm **Ngắt kết nối**, vì công cụ hiệu chuẩn cần dùng camera.
2. Mở PowerShell:
   ```powershell
   cd <thư mục repo DELTA_AI_VISION>
   .\.venv\Scripts\Activate.ps1
   python tools/recalibrate.py --click
   ```
3. Click lần lượt **4 điểm hai trục vẽ cắt cạnh ô vuông ngoài cùng (±130 mm)**, theo thứ tự **X+, Y+, X-, Y-**.
4. Chương trình tự dò khoảng 23 mốc rồi hiện mũi tên X+/Y+ và lưới mm. Lưới khớp với nét vẽ thì bấm **Y** để lưu; sai thì bấm **N** để làm lại.
   - Camera chỉ lệch vừa phải: bỏ `--click` (`python tools/recalibrate.py`), bấm **SPACE** để chụp, rồi **Y** để lưu.
5. Kết nối lại pc_app. Lần kiểm tra tự động phải báo **OK**.
6. Làm thêm bước D.

### D. Vẽ lại vùng gắp (khung xanh lá) sau khi camera xê dịch
Vùng gắp lưu bằng pixel nên không tự dời theo camera.
```powershell
python tools/define_roi.py
```
Click trái từng góc vùng gắp (nếu đã hiệu chuẩn, vùng làm việc của robot được vẽ màu xanh dương để tham khảo), **S** để lưu, **Q** để thoát. Sau đó kết nối lại pc_app.

### E. Đã dời camera vài cm, hoặc đổi độ cao camera
Vị trí ống kính dùng để bù chiều cao sản phẩm (`product_height_mm`) đã sai. Đo lại vị trí ống kính bằng thước, tính bằng mm trong hệ trục robot: X, Y và độ cao H so với mặt tấm mica.
```powershell
python tools/recalibrate.py --camera-mm X Y H
```
Lệnh này lưu vị trí mới rồi hiệu chuẩn lại như bước C. Sau đó làm thêm bước D.

### F. Báo "ảnh camera khác kích thước lúc hiệu chuẩn"
Đang chọn nhầm camera: ví dụ webcam laptop thay vì camera USB, hoặc camera cho độ phân giải khác 1920×1080. Ngắt kết nối, chọn đúng **Camera** rồi kết nối lại.

## 6. Kiểm tra lại sau khi hiệu chuẩn

- Chấm đỏ nằm đúng tâm tấm mica. Kiểm tra hiệu chuẩn báo **OK** với "lệch tối đa" dưới 1 mm.
- Muốn xem lưới mm phủ lên ảnh: ngắt pc_app rồi chạy trong `DELTA_AI_VISION`:
  ```powershell
  python -m src.main --confidence 0.35 --robot dry-run
  ```
  Bấm **G** để hiện lưới mm; các đường lưới phải trùng nét vẽ trên tấm mica.
- Gắp thử một sản phẩm ở giữa và một ở gần mép vùng gắp, xem đầu hút có chạm đúng tâm sản phẩm không.

## 7. Khôi phục bản hiệu chuẩn cũ

Mỗi lần ghi đè, bản cũ được chép vào `DELTA_AI_VISION/calibration/history/<thời gian>/`: thư mục có đuôi `_check` là do nút **Áp dụng hiệu chỉnh**, thư mục không có đuôi là do `recalibrate.py`.

Để quay lại bản cũ:
1. Ngắt pc_app.
2. Chép `homography.json` và `points.json` từ thư mục muốn khôi phục về `DELTA_AI_VISION/calibration/`.
3. Kết nối lại và kiểm tra hiệu chuẩn.

## 8. Khi nét vẽ trên tấm mica đã bị xóa (ví dụ lúc bảo vệ đồ án)

Không còn mốc thì kiểm tra hiệu chuẩn luôn báo **Không đạt**. Chạy pc_app với tùy chọn bỏ qua (từ thư mục gốc repo):
```powershell
.\pc_app\chay.bat --bo-kiem-tra-hieu-chuan
```
Khung HIỆU CHUẨN sẽ báo đỏ "KHÔNG kiểm tra hiệu chuẩn": robot gắp theo bản hiệu chuẩn đang lưu mà không được xác nhận. Vì vậy, hãy kiểm tra **OK** ngay trước khi xóa nét vẽ, và không chạm vào camera sau đó.
