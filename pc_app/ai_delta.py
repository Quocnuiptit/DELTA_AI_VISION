# -*- coding: utf-8 -*-
"""Module AI THAT: boc du an DELTA_AI_VISION (model YOLO11s-seg V7 mac dinh / RF-DETR + tracking + PickManager)
de giao dien goi duoc. KHONG sua file nao ben DELTA_AI_VISION.

Chay:  python main.py --ai ai_delta      (hoac: chay.bat --ai ai_delta)
       chay.bat --model rfdetr           dung RF-DETR thay YOLO (mac dinh: src/models.py DEFAULT_MODEL)

Giao dien goi 4 ham (deu trong luong AI):
    xu_ly()            -> (anh, chuoi)  1 vong pipeline: chup -> model -> tracking -> PickManager
                          anh  : anh da ve mask/ID/toa do (giong cua so cv2)
                          chuoi: lenh PickManager muon gui STM32, vd "TRON 21.3 57"
    lenh(ten)          HOME khi ket noi/ngat ket noi, hoac HOME / START / STOP tu nut (mach hoac giao dien)
    nhan_tu_stm32(dong) moi dong STM32 gui len (ACK PICK / DONE PICK / ERR ...) -> PickManager
    dong()             dung, tra camera
    trang_thai()       chuoi ngan cho giao dien: tu dong bat/tat, lenh dang chay
    co_robot           False khi thieu hieu chuan / ROI / cau hinh robot (chi nhan dien, nut START bi khoa)
    hieu_chuan()       ket qua kiem tra hieu chuan cho giao dien: {"ma", "chu", "ap_dung"} (None = khong co robot)
    yeu_cau_kiem_tra() / ap_dung_hieu_chinh()   nut "Kiem tra hieu chuan" / "Ap dung hieu chinh"
    ve_lop_phu(lop)    ve cac moc tren tam mica (mau theo do lech) trong 15 s sau moi lan kiem tra

Kiem tra hieu chuan: dung dung CalibrationChecker cua DELTA_AI_VISION/src/main.py (src/calib_check.py).
Tu kiem tra ~1.5 s sau khung anh dau tien; PickManager.calibration_gate chan MOI lenh gap toi khi dat (OK),
hoac toi khi nguoi van hanh ap dung hieu chinh (FIX). main.py --bo-kiem-tra-hieu-chuan: bo qua (vd net ve da xoa).
Tap lenh / phan hoi firmware: DELTA_AI_VISION/docs/LOG_PHAN_HOI_LENH_UART.md (regex trong robot_config.json).

Cong COM do GIAO DIEN mo. Ben trong, SerialLink duoc cap 1 "cong ao" (_CongAo):
lenh no ghi ra -> giao dien lay gui that; dong STM32 giao dien nhan -> nhet vao cong ao cho no doc.
Nho vay cu phap lenh, regex ACK/DONE/ERR, timeout... van doc tu config/robot_config.json.

Nut tren mach: START = bat che do tu dong | STOP = dung khan
      HOME  = tat tu dong, huy job dang chay (khong E-STOP)
"""
import json
import os
import re
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
# pc_app nam trong repo DELTA_AI_VISION -> code AI o thu muc cha. Bien moi truong DELTA_AI_VISION ghi de
# (vd tro toi ban sao de thu nghiem, khong dung vao hieu chuan that).
DELTA = Path(os.environ.get("DELTA_AI_VISION", HERE.parent)).resolve()
if str(DELTA) not in sys.path:
    sys.path.insert(0, str(DELTA))
try:
    from src.models import DEFAULT_MODEL, MODEL_LABELS, create_detector, default_checkpoint
except ImportError:      # thieu code AI -> ModuleAI.__init__ bao loi ro rang tren giao dien
    DEFAULT_MODEL, MODEL_LABELS = "yolo", {}


def _doc_protocol():
    try:
        with open(DELTA / "config" / "robot_config.json", encoding="utf-8") as f:
            return json.load(f).get("protocol") or {}
    except OSError:
        return {}


_PROTO = _doc_protocol()


class _CongAo:
    """Thay serial.Serial cho SerialLink. write() -> hang 'ra', read() <- hang 'vao'."""

    def __init__(self, ket_thuc, ma_hoa):
        self.ket_thuc, self.ma_hoa = ket_thuc, ma_hoa
        self.ra = []                 # dong lenh cho giao dien gui STM32
        self.vao = bytearray()       # byte STM32 gui len (giao dien day vao)
        self.nuot = False            # True: bo qua lenh ghi (vd STOP ma giao dien da tu gui)

    def write(self, data):
        if not self.nuot:
            s = data.decode(self.ma_hoa, errors="replace")
            if self.ket_thuc and s.endswith(self.ket_thuc):
                s = s[:-len(self.ket_thuc)]
            self.ra.append(s.strip())
        return len(data)

    def flush(self):
        pass

    @property
    def in_waiting(self):
        return len(self.vao)

    def read(self, n=1):
        b = bytes(self.vao[:n])
        del self.vao[:n]
        return b

    def close(self):
        pass


KIEM_TRA_SAU_S = 1.5      # cho camera tu chinh sang roi moi kiem tra lan dau (giong src/main.py)
HIEN_MOC_S = 15.0         # ve moc tren anh bao lau sau moi lan kiem tra


class ModuleAI:
    ten = "DELTA_AI_VISION"
    model = DEFAULT_MODEL           # main.py --model yolo|rfdetr dat lai truoc khi tao
    kiem_tra_hieu_chuan = True      # main.py --bo-kiem-tra-hieu-chuan dat False
    ket_thuc_dong = _PROTO.get("line_ending") or "\n"      # giao dien gui moi dong kem ky tu nay (firmware: CR)
    cho_ack_s = float(_PROTO.get("ack_timeout_s") or 2.0)   # hang doi gui cua giao dien cho ACK toi da chung nay

    def __init__(self, cam_index=0):
        if not (DELTA / "src" / "detector.py").is_file():
            raise FileNotFoundError("Không thấy code AI ở %s. pc_app phải nằm trong repo DELTA_AI_VISION "
                                    "(hoặc đặt biến môi trường DELTA_AI_VISION)." % DELTA)
        file_model = default_checkpoint(self.model, DELTA)
        if not file_model.is_file():
            raise FileNotFoundError("Chưa có file model %s (không có trên git, xin file từ nhóm - xem "
                                    "HUONG_DAN_CAI_DAT.md). Model khác: chay.bat --model %s. "
                                    "Chạy thử không cần model: chay.bat --ai ai_gia"
                                    % (file_model, "rfdetr" if self.model == "yolo" else "yolo"))
        from src.camera import CameraConfig, USBCamera
        from src.exclusion import load_exclusion
        from src.robot_session import RobotSessionError, build_session
        from src.tracking import ObjectTracker, load_tracking_config
        from src.visualizer import Visualizer

        cfg = DELTA / "config"
        self.camera = None
        self.session = None
        self.canh_bao = ""
        self.cong = _CongAo(self.ket_thuc_dong, _PROTO.get("encoding") or "ascii")

        # phan robot: dung dung build_session("serial") (kiem tra hieu chuan, ROI, protocol...),
        # chi thay cong COM that bang cong ao. Thieu dieu kien -> chi nhan dien, khong gui lenh.
        try:
            self.session = build_session(
                "serial", DELTA, cfg / "robot_config.json", cfg / "pick_config.json",
                DELTA / "calibration" / "homography.json", None, DELTA / "logs",
                confirm=lambda _hoi: "YES",          # thay viec go YES: nguoi dung bam START tren giao dien
                serial_factory=lambda *a, **k: self.cong)
        except RobotSessionError as e:
            self.canh_bao = "KHONG GUI LENH ROBOT: " + str(e).splitlines()[-1].strip(" -")
            print(e)
        if self.session is not None and self.session.manager.ack_timeout_s:
            # PICK co the phai xep hang sau 1 lenh dang cho ACK (toi da cho_ack_s) -> PickManager cho them chung do
            self.session.manager.ack_timeout_s += self.cho_ack_s

        # kiem tra hieu chuan tren cac net ve cua tam mica (chan gap toi khi dat)
        self.checker = None
        self._yeu_cau_kiem_tra = False
        self.t_khung_dau = None
        if self.session is not None and self.kiem_tra_hieu_chuan:
            from src.calib_check import CheckSettings
            from src.main import CalibrationChecker
            file_hc = DELTA / "calibration" / "homography.json"
            sai_so = self.session.manager.geometry.max_check_error_mm or 3.0
            self.checker = CalibrationChecker(self.session, file_hc, file_hc.parent / "points.json",
                                              CheckSettings(max_check_error_mm=sai_so))

        self.tracker = ObjectTracker(load_tracking_config(cfg / "tracking_config.json"))
        self.exclusion = load_exclusion(cfg / "effector_exclusion.json")
        # nguong model = nguong thap nhat cua tracking
        nguong = min([self.tracker.config.confidence_threshold,
                      *self.tracker.config.class_confidence_thresholds.values()])

        with open(cfg / "camera_config.json", encoding="utf-8") as f:
            cam_cfg = json.load(f)
        cam_cfg["camera_index"] = cam_index                   # camera chon tren giao dien
        self.camera = USBCamera(CameraConfig(**cam_cfg)).open()
        self.detector = create_detector(self.model, file_model, nguong).load()
        self.visualizer = Visualizer(MODEL_LABELS[self.model])
        self.fps = 0.0
        self.t_truoc = None
        if self.session is not None:
            self.session.start_time = perf_counter()
        print("ai_delta: model %s (%s), camera %s, nguong %.2f, robot: %s" % (
            MODEL_LABELS[self.model], file_model.name, self.camera.get_camera_info(), nguong,
            "co" if self.session else "KHONG"))

    # ---------------- giao dien goi ----------------
    def xu_ly(self):
        from src.centroid import add_centroids
        from src.coordinate_transform import OK
        from src.mask_nms import mask_nms

        ok, frame = self.camera.read()
        if not ok or frame is None:
            raise RuntimeError("Không đọc được khung ảnh từ camera")
        t0 = perf_counter()
        # thoi diem CHUP anh (CameraPreview ghi lai); PickManager chi xac nhan gap bang anh chup sau DONE
        t_chup = getattr(self.camera, "last_frame_time", None) or t0
        if self.checker is not None:
            if self.t_khung_dau is None:
                self.t_khung_dau = t0
            lan_dau = self.checker.report is None and t0 - self.t_khung_dau >= KIEM_TRA_SAU_S
            if not self.checker.busy and (self._yeu_cau_kiem_tra or lan_dau):
                self._yeu_cau_kiem_tra = False
                self.checker.start(frame.copy())    # anh goc (khong ve gi len), chay nen ~0.6 s
            self.checker.poll()                     # ket qua xong -> mo / giu cong chan gap
        det = self.detector.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        t1 = perf_counter()
        det = mask_nms(det, 0.55)
        det = add_centroids(det, frame.shape[:2])
        kich_thuoc = (int(frame.shape[1]), int(frame.shape[0]))
        if self.exclusion is not None:
            det, _ = self.exclusion.filter(det, kich_thuoc)
        tracks = self.tracker.update(det, timestamp=t1)
        t2 = perf_counter()
        if self.t_truoc is not None and t2 > self.t_truoc:
            do = 1.0 / (t2 - self.t_truoc)
            self.fps = do if self.fps == 0 else 0.9 * self.fps + 0.1 * do
        self.t_truoc = t2

        if self.session is not None:
            self.session.manager.update(t1, tracks, self.tracker.last_stats, kich_thuoc, frame_time=t_chup)
        anh = self.visualizer.render(frame, det, self.fps, (t1 - t0) * 1000.0, self.camera.get_camera_info(),
                                     tracks=tracks, processing_ms=(t2 - t1) * 1000.0)
        if self.session is not None:
            mgr = self.session.manager
            vung = [(z.center_px, z.radius_px, False) for z in mgr.zones]
            vung += [(j.pixel, mgr.config.exclusion_radius_px, True) for j in mgr.pending]
            dong_tt = mgr.status_lines(perf_counter())
            dong_tt[-1] = "Nut tren mach: START = tu dong | STOP = dung khan | HOME = tat tu dong"
            da_giac = None if mgr.roi is None else mgr.roi.polygon_px
            anh = self.visualizer.draw_robot_overlay(
                anh, tracks, dong_tt, mgr.track_tags(), vung,
                da_giac, None, mgr.targets)
            if da_giac is not None and mgr.transform.status(kich_thuoc) == OK:
                goc = mgr.transform.robot_to_pixel(0.0, 0.0)
                if goc is not None:
                    tam = (round(goc[0]), round(goc[1]))
                    cv2.circle(anh, tam, 7, (0, 0, 255), cv2.FILLED, cv2.LINE_AA)
        if self.exclusion is not None:
            for poly in self.exclusion.polygons_px:
                cv2.polylines(anh, [np.round(np.asarray(poly)).astype(np.int32)], True, (90, 90, 90), 2)
        if self.canh_bao:
            cv2.putText(anh, self.canh_bao[:110], (10, anh.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 255), 2)

        chuoi = "\n".join(self.cong.ra)
        self.cong.ra.clear()
        return anh, chuoi

    def lenh(self, ten):
        if self.session is None:
            return
        mgr, now = self.session.manager, perf_counter()
        # Lenh nay cap nhat trang thai AI. Bo qua lenh gui tu PickManager trong luc xu ly nut.
        self.cong.nuot = True
        try:
            if ten == "START":
                if mgr.estopped:
                    mgr.toggle_pause(now)           # xoa E-STOP (phim SPACE)
                if not mgr.auto:
                    mgr.toggle_auto()               # phim A
                mgr.paused = False
            elif ten in ("STOP", "HOME"):
                if ten == "STOP" or mgr.active is not None:
                    mgr.emergency_stop(now)         # phim X: huy job, tat auto
                mgr.auto = False
                if ten == "HOME":                   # HOME khong giu E-STOP, chi tat tu dong
                    mgr.estopped = mgr.paused = False
                    mgr.message = "HOME: auto OFF - bam START de chay"
        finally:
            self.cong.nuot = False
        print("[ai_delta] %s -> %s" % (ten, mgr.message))

    @property
    def co_robot(self):
        return self.session is not None

    def trang_thai(self):
        if self.session is None:
            return "AI chỉ nhận diện, không gửi lệnh gắp" + (" (thiếu hiệu chuẩn / ROI / cấu hình)" if self.canh_bao else "")
        mgr = self.session.manager
        if mgr.estopped:
            tu_dong = "DỪNG KHẨN – bấm START"
        elif mgr.auto:
            tu_dong = "Tự động: BẬT" + (" (tạm dừng)" if mgr.paused else "")
        else:
            tu_dong = "Tự động: TẮT"
        ten_tt = {"SENT": "đã gửi, chờ ACK", "QUEUED": "xếp hàng trong robot", "EXECUTING": "robot đang gắp",
                  "VERIFYING": "camera đang kiểm tra"}
        viec = "  |  ".join(f"Lệnh #{j.job_id}: {ten_tt.get(j.state, j.state)}" for j in mgr.pending)
        return tu_dong + (f"  |  {viec}" if viec else "")

    # ---------------- hieu chuan ----------------
    def yeu_cau_kiem_tra(self):
        """Nut "Kiem tra hieu chuan": kiem tra o khung anh ke tiep."""
        if self.checker is not None:
            self._yeu_cau_kiem_tra = True

    def ap_dung_hieu_chinh(self):
        """Nut "Ap dung hieu chinh" (= phim Y): luu ban hieu chinh, ban cu chep vao calibration/history/."""
        if self.checker is None:
            return
        self.checker.apply()
        goc = self.session.transform.robot_to_pixel(0.0, 0.0)
        if hasattr(self.camera, "set_origin"):          # cham do = goc robot (0, 0) tren anh truc tiep
            self.camera.set_origin(goc)

    def hieu_chuan(self):
        if self.session is None:
            return None
        if self.checker is None:
            return {"ma": "BO_QUA", "ap_dung": False,
                    "chu": "KHÔNG kiểm tra hiệu chuẩn (--bo-kiem-tra-hieu-chuan): robot gắp theo bản hiệu chuẩn đang lưu"}
        c, r = self.checker, self.checker.report
        if c.busy or self._yeu_cau_kiem_tra or (r is None and self.t_khung_dau is not None):
            return {"ma": "DANG", "ap_dung": False,
                    "chu": "Đang kiểm tra hiệu chuẩn… (giữ tấm mica trống, robot ở vị trí chờ)"}
        if r is None:
            return {"ma": "CHUA", "ap_dung": False, "chu": "Chưa kiểm tra hiệu chuẩn"}
        kq = self._ket_qua_hieu_chuan(r)
        kq["t"] = c.report_time                 # moi lan kiem tra la 1 ket qua moi (ke ca giong lan truoc)
        return kq

    @staticmethod
    def _ket_qua_hieu_chuan(r):
        from src.calib_check import CHECK_FIX, CHECK_OK
        chi_tiet = ""
        if r.max_mm is not None:
            chi_tiet = "lệch tối đa %.1f mm, %d/%d mốc khớp" % (r.max_mm, r.n_inliers, r.n_found)
        if r.status == CHECK_OK:
            if r.message.startswith("re-fit applied"):
                return {"ma": "OK", "ap_dung": False, "chu": "Hiệu chuẩn OK – đã áp dụng hiệu chỉnh (bấm Kiểm tra để xác nhận lại)"}
            return {"ma": "OK", "ap_dung": False, "chu": "Hiệu chuẩn OK – " + (chi_tiet or r.message)}
        if r.status == CHECK_FIX:
            return {"ma": "FIX", "ap_dung": True,
                    "chu": "Camera bị xê dịch nhẹ (%s): bấm Áp dụng hiệu chỉnh" % (chi_tiet or r.message)}
        return {"ma": "BLOCK", "ap_dung": False, "chu": "Không đạt: " + ModuleAI._ly_do_block(r, chi_tiet)}

    @staticmethod
    def _ly_do_block(r, chi_tiet):
        """Dich thong bao BLOCK cua src/calib_check.py + viec can lam (HUONG_DAN_HIEU_CHUAN.md)."""
        msg = r.message
        can = re.search(r"need (\d+)", msg)
        can = can.group(1) if can else "10"
        # camera lech nhieu cung cho ket qua "it moc" (moc duoc do quanh vi tri cu) -> neu ca 2
        don = ("dọn sản phẩm khỏi tấm mica, robot về vị trí chờ (HOME), kiểm tra ánh sáng rồi bấm Kiểm tra lại. "
               "Tấm mica đã trống mà vẫn lỗi = camera lệch nhiều: hiệu chuẩn lại bằng tools/recalibrate.py --click")
        if msg.startswith("only") and "visible" in msg:
            return "chỉ thấy %d mốc trên tấm mica (cần ≥ %s) – %s" % (r.n_found, can, don)
        if msg.startswith("only") and "consistent" in msg:
            return "chỉ %d mốc khớp nhau (cần ≥ %s), có vật che hoặc phản sáng – %s" % (r.n_inliers, can, don)
        if msg.startswith("could not estimate"):
            return "không ước lượng được độ xê dịch từ các mốc – " + don
        if msg.startswith("camera moved too much"):
            return "camera lệch quá nhiều (%s) – phải hiệu chuẩn lại: tools/recalibrate.py --click" % chi_tiet
        if msg.startswith("camera moved but the marks disagree"):
            return "camera lệch nhưng các mốc không khớp nhau (%s) – %s; vẫn lỗi thì hiệu chuẩn lại" % (chi_tiet, don)
        if msg.startswith("SIZE MISMATCH"):
            return "ảnh camera khác kích thước lúc hiệu chuẩn (%s) – chọn đúng camera USB" % msg
        return "%s – hiệu chuẩn lại bằng tools/recalibrate.py (xem HUONG_DAN_HIEU_CHUAN.md)" % msg

    def ve_lop_phu(self, lop):
        """Ve moc tren tam mica theo do lech (xanh <= 1 mm, cam: lech, xam: khong so duoc). Tra True neu co ve."""
        c = self.checker
        r = c.report if c is not None else None
        if r is None or c.busy or perf_counter() - c.report_time > HIEN_MOC_S or not r.pixels:
            return False
        for ten, (u, v) in r.pixels.items():
            d = r.drift_mm.get(ten)
            mau = (0, 200, 0) if d is not None and d <= c.settings.ok_mm else (
                (0, 165, 255) if d is not None else (200, 200, 200))
            cv2.drawMarker(lop, (int(round(u)), int(round(v))), mau, cv2.MARKER_TILTED_CROSS, 22, 3)
            if d is not None:
                cv2.putText(lop, "%.1f" % d, (int(u) + 10, int(v) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mau, 2,
                            cv2.LINE_AA)
        return True

    def nhan_tu_stm32(self, dong):
        self.cong.vao += (dong + "\n").encode("ascii", errors="replace")
        if self.session is not None:
            # doc ACK/DONE/ERR ngay (giong src/main.py goi poll_link moi khung), khong doi lan inference sau
            self.session.manager.poll_link(perf_counter())

    def dong(self):
        if self.session is not None:
            mgr = self.session.manager
            if mgr.robot_busy:                       # con lenh tren robot (dang chay / xep hang)
                mgr.emergency_stop(perf_counter())
            self.session.close()
            self.session = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
