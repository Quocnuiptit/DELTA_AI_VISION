# Log firmware gửi về cho từng lệnh UART (Bảng 3.24)

Lấy từ mã nguồn [Core/Src/main.c](../Core/Src/main.c) (cập nhật 2026-12-07). Các ví dụ dùng h = 15 (mặc định `SORT_OBJ_H_MM`) và hB = 35. Phần `...` là số thay đổi theo từng lần chạy.

## Quy tắc chung

- Mỗi dòng nhận được đều được **in lại, viết hoa, có `> ` ở đầu**, ví dụ `> TRON 21.3 57`.
- Dòng bắt đầu bằng **`[`** là nhật ký, chỉ để xem: `[SORT]`, `[PUMP]`, `[HOME]`, `[APPROACH]`, …
- **Dòng báo kết quả** bắt đầu bằng `ACK`, `DONE`, `ERR`, `STOPPED`, `QUEUED`, `READY` hoặc `OK`.
- Mỗi chặng robot chạy in một dòng `[TÊN_CHẶNG] n diem, n block, n nhip, L=… mm, T=… s`. Có các chặng sau:
  - `XUONG`: hạ xuống độ cao đi ngang, chỉ có khi robot đang ở cao hơn, ví dụ ngay sau HOME;
  - `APPROACH`: tới vật;
  - `TRANSFER`: mang vật tới hộp;
  - `RETRACT`: nhấc lên sau khi thả;
  - `PLACE`, `UP`, `MOVE`, `VE_DIEM_CHO`.

## 1. Phân loại: `TRON` / `VUONG` / `TAMGIAC` / `SORT n`

```
> TRON 21.3 57
[SORT] H1 TRON: vat tai (21.30, 57.00) cao 15.00 mm -> hop (157.60, 12.90)
ACK PICK A tip=(21.30, 57.00, -316.00) E0=(21.30, 57.00, -271.00) | B tip=(157.60, 12.90, -281.00) E0=(157.60, 12.90, -236.00) | Z_travel=-217.00
[XUONG] ...            (chỉ có ở lệnh đầu tiên sau HOME)
[APPROACH] ...
[PUMP] ON, hut 300 ms
[TRANSFER] ...
[PUMP] OFF, [VALVE] xa 200 ms
[RETRACT] ...
DONE PICK 2.86 s | cho tai tip=(157.60, 12.90, -262.00)
DONE SORT H1 TRON | da phan loai: H1=1 H2=0 H3=0
```

Tên hộp in ra là `H1 TRON`, `H2 VUONG` hoặc `H3 TAM GIAC` (chữ TAM GIAC có dấu cách).

- **Gửi khi robot đang chạy:** firmware trả `QUEUED SORT H1 TRON (1/1)`. Khi đến lượt, nó in `> SORT (tu hang doi)` rồi chạy như trên. Nếu hàng đợi đã có một lệnh, firmware trả `ERR BUSY (hang doi day)`.
- **Sai cú pháp:** `ERR BAD_CMD | TRON x y [h] (...)`, hoặc `ERR BAD_CMD | SORT n x y [h] (...)`.
- **Điểm ngoài tầm với:** robot không di chuyển, firmware in hai dòng:
  ```
  ERR OUT_OF_WORKSPACE | chang APPROACH, diem 7 tip=(x, y, z)
  ERR PICK bi tu choi, robot khong di chuyen
  ```
  Nếu là lỗi vượt góc khớp thì dòng đầu thành `ERR JOINT_LIMIT | ... M1 theta=89.40 do (gioi han [-16.25, 89.00])`.
- **Các lỗi khác:**
  - `ERR LIFT | ...`: h quá lớn;
  - `ERR BAD_CMD | h, hB phai trong [0, …]`: h hoặc hB ngoài khoảng cho phép;
  - `ERR NOT_HOMED | gui HOME truoc`: robot chưa HOME;
  - `ERR HOLDING | dang giu vat: ...`: robot còn giữ vật từ lần dừng trước.

## 2. Gắp – thả

- **`PICK ax ay h bx by [hB]`** in giống lệnh phân loại nhưng **không có** dòng `[SORT]` và dòng `DONE SORT`. Gửi lúc robot đang chạy thì firmware trả `QUEUED PICK (1/1)`. Lưu ý hB mặc định là 0, tức thả sát mặt bàn.
- **`PLAN ax ay h bx by [hB]`** chỉ tính, robot không chạy:
  ```
  [PLAN] A tip=(...) E0=(...) | B tip=(...) E0=(...) | Z_travel=-217.00 | theta_H=-17.25
  [PLAN] APPROACH tu tip=(...) (vi tri hien tai)       (chưa HOME thì ghi "diem cho sau HOME")
  [PLAN] APPROACH: L=... mm T=... s | n diem, n block, n nhip | STEP M1=... M2=... M3=...
  [PLAN] RETRACT: ...
  [PLAN] TRANSFER: ...
     #  phan  s(mm)  t(s)  X  Y  Z  th1 th2 th3  q1 q2 q3      (bảng từng điểm chia của chặng TRANSFER)
    block  dq(M1,M2,M3)  N  nhip: thoi diem (us) / mask ...  (bảng từng nhịp xung)
  ```
  Chặng nào lỗi thì dòng tóm tắt của chặng đó được thay bằng dòng `ERR <mã> | chang ...`.

## 3. Dừng: `!` và `STOP`

- **`!` khi robot đang chạy:** firmware không in gì lúc nhận byte này. Robot dừng êm trong khoảng 150 ms rồi mới in:
  ```
  STOPPED PICK tai tip=(x, y, z) | dang giu vat: CO | hang doi: da huy
  [PAUSE] PICK tam dung. Nhan START (hoac gui RESUME) de lam tiep | STOP lan nua (hoac CANCEL) de huy.
  ```
  Với lệnh MOVE hoặc HOME thì chữ PICK được thay bằng MOVE hoặc HOME.
- **`STOP` + Enter khi robot đang chạy:** firmware in thêm `[STOP] dang dung...` trước hai dòng trên.
- **Khi robot đang đứng yên:** gửi `STOP` thì nhận `OK (dang dung yen)`; gửi `!` thì không nhận được gì.

## 4. Sau khi dừng

**`RESUME`:** dòng đầu cho biết robot đang ở bước nào, sau đó firmware in tiếp tùy trường hợp:

| Trạng thái lúc dừng | Firmware in ra |
|---|---|
| Chưa hút vật | `[RESUME] lam tiep PICK (chua hut -> gap lai)`, sau đó `ACK PICK …` … `DONE PICK x s \| cho tai tip=…` |
| Đang giữ vật | `[RESUME] lam tiep PICK (dang giu vat -> mang toi hop)`, sau đó `ACK PLACE B tip=… \| Z_travel=…`, `[PLACE] …`, `[PUMP] OFF…`, `[RETRACT] …`, `DONE PLACE \| cho tai tip=…`, rồi **`DONE PICK x s \| tiep tuc sau STOP`** |
| Đã thả vật | `[RESUME] lam tiep PICK (vat da tha -> nhac len)`, sau đó `[UP] …`, `DONE UP \| tip=…`, rồi `DONE PICK x s \| tiep tuc sau STOP` |
| MOVE hoặc HOME bị dừng | `[RESUME] lam tiep MOVE (chay lai tu vi tri hien tai)`, sau đó chạy lại như bình thường |
| Không có việc đang dở | `[RESUME] khong co viec dang tam dung`. Nếu robot chưa HOME thì in `[RESUME] chua HOME -> HOME` và HOME luôn |

Trong mọi trường hợp, lệnh phân loại sau khi RESUME **không in `DONE SORT`** và không cộng bộ đếm H1/H2/H3, nhưng **luôn kết thúc bằng một dòng `DONE PICK …`**. Vì vậy phần mềm máy tính coi `DONE PICK` là xong. Chỉ cần lưu ý: dòng `DONE PLACE` hoặc `DONE UP` xuất hiện trước đó **chưa phải** dấu hiệu xong.

**`CANCEL`:**
- Có việc đang tạm dừng: firmware trả `[CANCEL] huy PICK dang tam dung`. Nếu robot vẫn giữ vật thì dòng này có thêm `| VAN DANG GIU VAT: gui PLACE bx by [hB] hoac RELEASE`.
- Không có việc nào: firmware trả `OK (khong co viec dang tam dung)`.

**`PLACE bx by [hB]`:**
- Bình thường: `ACK PLACE B tip=… | Z_travel=…`, `[PLACE] …`, `[PUMP] OFF, [VALVE] xa 200 ms`, `[RETRACT] …`, rồi `DONE PLACE | cho tai tip=…`.
- Lỗi: `ERR NOT_HOLDING | khong giu vat nao` hoặc `ERR PLACE bi tu choi, robot khong di chuyen`.

**`RELEASE`:** firmware in `[PUMP] OFF, [VALVE] xa 200 ms` rồi `OK RELEASE`. Robot nhả vật ngay tại chỗ.

**`UP`:**
- Bình thường: `[UP] …` rồi `DONE UP | tip=(…)`.
- Robot đã ở độ cao đi ngang: `OK UP (da o do cao di chuyen)`.

## 5. Di chuyển

**`MOVE x y z`:**
- Bình thường: `[MOVE] …` rồi `DONE MOVE | tip=(x, y, z)`.
- Điểm không tới được: chỉ in **một dòng** `ERR OUT_OF_WORKSPACE | chang MOVE, …` hoặc `ERR JOINT_LIMIT | …`. Khác với PICK, MOVE không có dòng "bi tu choi".

**`HOME`:**

```
[HOME] ...: di len 30.00 do/s, cham lai 10.00 do/s, toi da 150.00 do.
[HOME] 1/3 di len tim cong tac...
[HOME] M1 cham cong tac sau ... xung (... do) -> dung M1.      (lặp lại cho M2, M3)
[HOME] 2/3 lui ra 12.00 do (chua nha thi lui them)...
[HOME] da nha cong tac (lui 12.00 do).
[HOME] 3/3 cham lai cham...
[DO GOC] M1: ... (3 dòng, dùng khi đo góc HOME)
[HOME] ...: q = 0 tai theta_H = (-17.25, -14.00, -13.05) do.
[HOME] Ban kep o E0=(...) -> xuong diem cho
[VE_DIEM_CHO] ...
READY | cho tai tip=(0.00, 0.00, -235.00)
```

Nếu hỏng: `ERR HOME M1: di 150.00 do ma khong gap cong tac -> ...`, sau đó là `ERR HOME that bai -> NEED_HOME. ...`.

## 6. Trạng thái

**`S`** (gửi được cả khi robot đang chạy):

```
[STATUS] READY | homed=yes | giu vat=KHONG (bom OFF, van DONG) | hang doi=0 | drivers=ON
  quy dao v=200.00 mm/s a=1500.00 mm/s2 | JOG/J ... do/s | Z_travel=-217.00
  M1: q=... theta=... do [-16.25, 89.00] cong tac=free (chan=...)        (lặp lại cho M2, M3)
  E0=(...)  tip=(...)
  tam dung: - | nut START=nha STOP=nha HOME=nha (chan PA4/PA5/PA7 = 1/1/1)
  phan loai: H1 TRON=0  H2 VUONG=0  H3 TAM GIAC=0 vat
```

Trạng thái ở dòng đầu là một trong năm giá trị: `READY`, `BUSY`, `STOPPED`, `NEED_HOME` hoặc `FAULT`.

**`SPEED v [a]`:** firmware trả `[SPEED] quy dao: v=100.00 mm/s, a=500.00 mm/s2`.

## 7. Lỗi chung

- Gửi lệnh khác (MOVE, HOME, PLACE…) khi robot đang chạy: `ERR BUSY (dang chay: chi nhan PICK / TRON / VUONG / TAMGIAC / SORT de xep hang, S, STOP hoac !)`.
- Lệnh không tồn tại: `ERR BAD_CMD | lenh 'ABC' khong co. Go HELP`.
- Số viết sai: `ERR BAD_CMD (so khong hop le). Go HELP`.
- Dòng dài quá 71 ký tự: `ERR BAD_CMD (dong lenh qua dai)`.
- Robot chạm công tắc hành trình khi đang chạy: `ERR LIMIT M2 | cong tac bi cham ngoai y muon -> dung ngay, can HOME lai`, sau đó là `ERR PICK bi huy | hang doi: da huy | gui HOME de lay lai moc`.
