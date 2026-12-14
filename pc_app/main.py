# -*- coding: utf-8 -*-
"""Delta Sorter - giao dien giam sat va dieu khien (ban don gian).

Chay:
    python main.py                      # mac dinh: module that (ai_delta.py -> repo DELTA_AI_VISION = thu muc cha)
    python main.py --ai ai_gia          # module AI gia lap (thu khi chua co camera/model)
Tren giao dien: chon Cong, Camera, Baud -> bam Ket noi -> mo cong COM + camera, hien anh,
roi tu gui "HOME" cho module AI. Khi ngat ket noi, gui "HOME" cho module AI truoc khi dong cong.
Cong = "Khong dung COM - chi thu camera": mo camera + AI ma khong can mach (vd webcam laptop); khong gui gi
xuong STM32, nut START bi khoa -> robot khong bao gio duoc ra lenh.

Tap lenh / phan hoi firmware: DELTA_AI_VISION/docs/LOG_PHAN_HOI_LENH_UART.md (bang PHAN_HOI_STM32 ben duoi).
Moi LENH di qua 1 HANG DOI LENH chung; moi lan xu ly 1 lenh, cho du phan hoi cac ben lien quan roi moi
xu ly lenh sau (dong ERR = that bai ngay; het gio: ghi LOI, bo lenh, khong gui lai -> tranh gap 2 lan):
    module AI "TRON|VUONG|TAMGIAC x y" -> STM32, cho "ACK PICK" / "QUEUED"; bo dem tang khi "DONE PICK"
    nut giao dien STOP / HOME -> STM32 (cho STOPPED|OK / READY) + module AI
    nut giao dien START -> module AI bat tu dong; robot dang tam dung sau STOP thi truoc do gui CANCEL
        (chua giu vat) hoac RESUME (dang giu vat / MOVE / HOME do, AI bat tu dong khi robot xong)
    nut vat ly: firmware tu xu ly, PC nhan ra qua dong STOPPED / [RESUME] / [HOME] -> bao module AI
    STOP (giao dien, AI hoac mach): xoa hang doi, xu ly ngay.
Vi tri robot: "tip=(x, y, z)" trong READY / DONE ... / STOPPED (va "VITRI x y z" cua firmware cu).
Moi dong STM32 (tru echo "> ...") duoc chuyen cho module AI (ai.nhan_tu_stm32).
Hang doi NHAN: luong doc UART dua tung dong vao queue; giao dien lay ra xu ly dung thu tu moi 20 ms.
Module AI chua nap xong (vd lenh HOME tu gui khi ket noi) thi chua tinh gio cho ACK cua AI.
Moi dong gui STM32 ket thuc bang ModuleAI.ket_thuc_dong (ai_delta: "\\r" theo robot_config;
mac dinh "\\n"). Dong nhan ve tach theo ca CR va LF.
"""
import argparse
import importlib
import os
import queue
import re
import sys
import threading
import time

import cv2
import numpy as np
import serial
import serial.tools.list_ports
from collections import deque
from math import isfinite

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QFont, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QComboBox, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QMainWindow, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea,
                               QSizePolicy, QSplitter, QVBoxLayout, QWidget)

from camera_preview import CameraPreview

HERE = os.path.dirname(os.path.abspath(__file__))
NUT = ("HOME", "START", "STOP")
HINH = {"TRON": "Tròn", "TAMGIAC": "Tam giác", "VUONG": "Vuông"}
KHONG_COM = "__khong_com__"      # muc "khong dung COM" trong o Cong: chi mo camera + AI (vd thu webcam laptop)

# Phan hoi cua firmware (DELTA_AI_VISION/docs/LOG_PHAN_HOI_LENH_UART.md). Moi dong nhan duoc firmware in lai
# "> LENH"; dong "[...]" la nhat ky; dong KET QUA bat dau bang ACK/DONE/ERR/STOPPED/QUEUED/READY/OK.
# Lenh PC gui -> dong bao "da nhan" (dong ERR = that bai ngay):
PHAN_HOI_STM32 = {
    "TRON": ("ACK PICK", "QUEUED"), "VUONG": ("ACK PICK", "QUEUED"), "TAMGIAC": ("ACK PICK", "QUEUED"),
    "STOP": ("STOPPED", "OK"),          # dang chay: STOPPED ... (sau ~150 ms); dung yen: OK (dang dung yen)
    "HOME": ("READY",),                 # [HOME] ... roi READY | cho tai tip=(...) khi xong
    "CANCEL": ("[CANCEL]", "OK"),       # huy viec dang tam dung / OK (khong co viec dang tam dung)
    "RESUME": ("[RESUME]",),            # lam tiep viec dang tam dung (= nut START tren mach)
}
# Thoi gian PC cho phan hoi (s); lenh khac dung ModuleAI.cho_ack_s. HOME phai tim cong tac 3 truc roi ve
# diem cho nen lau hon nhieu; STOP: robot dung em ~150 ms roi moi in STOPPED.
HAN_CHO_STM32_S = {"HOME": 30.0, "STOP": 2.0}
DONG_KET_QUA = ("ACK", "DONE", "ERR", "STOPPED", "QUEUED", "READY", "OK")
TIP = re.compile(r"tip=\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")


class _KhongCom:
    """Thay cong COM khi chay che do chi camera: khong gui, khong nhan gi."""
    in_waiting = 0

    def read(self, n=1):
        time.sleep(0.1)                  # giong timeout 0.1 s cua cong that
        return b""

    def write(self, data):
        return len(data)

    def close(self):
        pass


# =====================================================================
# Luong chay module AI
# =====================================================================
class AiWorker(QThread):
    co_anh = Signal(object)       # anh BGR numpy
    co_chuoi = Signal(str)        # chuoi AI xuat ra
    co_ack = Signal(str)          # module AI xac nhan da nhan lenh, vd "ACK HOME"
    san_sang = Signal()           # module AI da nap xong (camera + model)
    co_trang_thai = Signal(str)   # mo ta ngan trang thai AI (tu dong, lenh dang chay) neu module co trang_thai()
    co_hieu_chuan = Signal(object)  # ket qua kiem tra hieu chuan {"ma", "chu", "ap_dung"} neu module co hieu_chuan()
    thong_bao_loi = Signal(str)   # loi khi goi 1 ham cua module (module van chay tiep)
    loi = Signal(str)

    def __init__(self, lop_ai, cam):
        super().__init__()
        self.lop_ai, self.cam = lop_ai, cam
        self.ai = None
        self.camera_preview = None
        self.dang_chay = True
        self.hang_lenh = queue.Queue()     # (loai, noi dung): nut -> ai.lenh(), dong STM32 -> ai.nhan_tu_stm32()

    def gui_lenh(self, ten):
        self.hang_lenh.put(("nut", ten))

    def gui_dong_stm32(self, dong):
        self.hang_lenh.put(("stm32", dong))

    def goi_ham(self, ten_ham):
        """Goi 1 ham khong tham so cua module AI trong luong AI (vd yeu_cau_kiem_tra)."""
        self.hang_lenh.put(("ham", ten_ham))

    def _cap_nhat_khung_nhan_dien(self, anh):
        tracks = [track for track in self.ai.tracker.tracks if track.observed_this_update]
        lop_nhan_dien = np.zeros_like(anh)
        if tracks:
            self.ai.visualizer._draw_tracks(lop_nhan_dien, tracks)
            if self.ai.session is not None:
                mgr = self.ai.session.manager
                lop_nhan_dien = self.ai.visualizer.draw_robot_overlay(
                    lop_nhan_dien, tracks, [], mgr.track_tags(), [], targets=mgr.targets)
        co_moc = hasattr(self.ai, "ve_lop_phu") and self.ai.ve_lop_phu(lop_nhan_dien)   # moc hieu chuan
        self.camera_preview.set_detection_overlay(lop_nhan_dien if tracks or co_moc else None)

    def run(self):
        try:
            # tao module AI ngay trong luong nay (nap model, mo camera co the mat vai giay)
            try:
                self.ai = self.lop_ai(cam_index=self.cam)
            except TypeError:
                self.ai = self.lop_ai()
            if not self.dang_chay:
                return
            if self.lop_ai.__module__.rsplit(".", 1)[-1] == "ai_delta":
                session = self.ai.session
                roi = session.manager.roi if session is not None else None
                goc = session.transform.robot_to_pixel(0.0, 0.0) if roi is not None else None
                self.camera_preview = CameraPreview(self.ai.camera, roi, goc, getattr(self.ai, "exclusion", None))
                self.ai.camera = self.camera_preview
            self.san_sang.emit()
            trang_thai_cu = hieu_chuan_cu = None
            while self.dang_chay:
                while not self.hang_lenh.empty():
                    loai, nd = self.hang_lenh.get()
                    if loai == "nut":
                        tra_loi = self.ai.lenh(nd)       # module co the tu tra chuoi ACK rieng
                        self.co_ack.emit(tra_loi if isinstance(tra_loi, str) and tra_loi else "ACK " + nd)
                    elif loai == "ham":
                        try:
                            getattr(self.ai, nd)()
                        except Exception as e:          # vd khong ghi duoc file hieu chuan: bao loi, chay tiep
                            self.thong_bao_loi.emit("%s: %s: %s" % (nd, type(e).__name__, e))
                    elif hasattr(self.ai, "nhan_tu_stm32"):     # module nao khong can thi bo qua
                        self.ai.nhan_tu_stm32(nd)
                anh, chuoi = self.ai.xu_ly()
                if chuoi:
                    self.co_chuoi.emit(chuoi)
                if hasattr(self.ai, "trang_thai"):
                    tt = self.ai.trang_thai()
                    if tt != trang_thai_cu:
                        trang_thai_cu = tt
                        self.co_trang_thai.emit(tt)
                if hasattr(self.ai, "hieu_chuan"):
                    hc = self.ai.hieu_chuan()
                    if hc != hieu_chuan_cu:
                        hieu_chuan_cu = hc
                        self.co_hieu_chuan.emit(hc)
                if anh is not None:
                    if self.camera_preview is not None:
                        self._cap_nhat_khung_nhan_dien(anh)
                    else:
                        self.co_anh.emit(anh)
        except Exception as e:                     # loi camera / model ... -> bao len giao dien
            self.loi.emit("%s: %s" % (type(e).__name__, e))
        finally:
            if self.ai is not None:
                try:
                    self.ai.dong()
                except Exception:
                    pass
                finally:
                    if self.camera_preview is not None:
                        self.camera_preview.release()


# =====================================================================
# Luong doc UART (STM32 -> may tinh)
# =====================================================================
class SerialReader(QThread):
    """Doc UART, tach dong, dua tung dong vao HANG DOI NHAN (hang_nhan). Giao dien lay ra xu ly theo thu tu."""
    mat_ket_noi = Signal(str)

    def __init__(self, ser, hang_nhan):
        super().__init__()
        self.ser = ser
        self.hang_nhan = hang_nhan       # queue.Queue, an toan giua 2 luong
        self.dang_chay = True

    def run(self):
        dem = b""
        while self.dang_chay:
            try:
                b = self.ser.read(self.ser.in_waiting or 1)      # timeout 0.1 s
            except Exception as e:
                if self.dang_chay:
                    self.mat_ket_noi.emit(str(e))
                return
            if not b:
                continue
            dem = (dem + b).replace(b"\r\n", b"\n").replace(b"\r", b"\n")   # firmware co the chi dung CR
            while b"\n" in dem:
                dong, dem = dem.split(b"\n", 1)
                dong = dong.decode("ascii", errors="replace").strip()
                if dong:
                    self.hang_nhan.put(dong)


# =====================================================================
# Cua so chinh
# =====================================================================
class MainWindow(QMainWindow):
    def __init__(self, lop_ai, ten_ai):
        super().__init__()
        self.setWindowTitle("Delta Sorter – Giám sát và điều khiển")
        self.lop_ai = lop_ai
        self.ket_thuc = getattr(lop_ai, "ket_thuc_dong", "\n")     # ky tu cuoi moi dong gui STM32
        # HANG DOI LENH: moi muc {"dong", "tu" (giao_dien / ai / mach)}; moi lan chi 1 muc "dang cho ACK".
        # HANG DOI NHAN STM32 -> PC: luong doc UART dua tung dong vao hang_nhan; dong ho 20 ms lay ra xu ly theo thu tu.
        self.cho_ack_s = float(getattr(lop_ai, "cho_ack_s", 2.0))   # ai_delta: = protocol.ack_timeout_s
        self.hang_lenh = deque()
        self.dang_cho = None          # muc dang xu ly + {"khoa": "ACK HOME", "cho": {"STM32","AI"}, "t"}
        self.ai_san_sang = False
        self.chi_camera = False       # True: ket noi khong co COM (chi camera + AI), khong gui gi xuong STM32
        # trang thai robot suy ra tu cac dong firmware gui len
        self.robot_tam_dung = None    # sau STOPPED: {"viec": "PICK"/"MOVE"/"HOME", "giu_vat": bool}
        self.robot_dang_home = False  # dang in cac dong [HOME] ... (cho READY)
        self.cho_robot_ranh = False   # True: bat tu dong cho AI khi robot lam xong viec dang do (sau RESUME)
        # "TRON"/... cua cac lenh phan loai robot chua bao xong, theo thu tu gui (firmware chay 1 lenh +
        # xep hang 1 lenh, xong theo dung thu tu) -> moi DONE PICK cong bo dem cho hinh dau hang
        self.hinh_cho_dem = deque()
        self.hieu_chuan = None        # ket qua kiem tra hieu chuan tu module AI (None: module khong ho tro)
        self.dang_ngat = False        # True: da gui HOME truoc khi ngat, dang cho ACK
        self.dong_sau_ngat = False    # True: nguoi dung dong cua so khi dang ket noi -> ngat xong thi dong
        self.hang_nhan = queue.Queue()
        self.dong_ho = QTimer(self); self.dong_ho.setInterval(20)
        self.dong_ho.timeout.connect(self._xu_ly_hang_doi)
        self.dong_ho_camera = QTimer(self)
        self.dong_ho_camera.setInterval(33)
        self.dong_ho_camera.setTimerType(Qt.TimerType.PreciseTimer)
        self.dong_ho_camera.timeout.connect(self._hien_camera_truc_tiep)
        self.ai_worker = None
        self.ser = None
        self.reader = None
        self.luong_cho_dung = []     # luong da bao dung nhung chua dung kip: GIU tham chieu, khong de Python huy
        self.khoa_ghi = threading.Lock()
        self.vi_tri_gan_nhat = None
        self.echo_stm32 = ""
        self.pixmap = None
        self.so_khung_truc_tiep = 0
        self.dem_khung, self.t_fps = 0, time.monotonic()

        os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
        self.file_log = open(os.path.join(HERE, "logs", time.strftime("nhat_ky_%Y%m%d_%H%M%S.txt")),
                             "a", encoding="utf-8")

        self._dung_giao_dien(ten_ai)
        self._kich_thuoc_ban_dau()
        self.lam_moi_cong()
        self.ghi("Khởi động, module AI: %s, kết thúc dòng gửi STM32: %s. Chọn cổng, camera, baud rồi bấm Kết nối."
                 % (ten_ai, {"\n": "LF", "\r": "CR", "\r\n": "CRLF"}.get(self.ket_thuc, repr(self.ket_thuc))))

    # ---------------- dung giao dien (ten widget giong tai lieu) ----------------
    def _dung_giao_dien(self, ten_ai):
        goc = QWidget(); self.setCentralWidget(goc)
        v = QVBoxLayout(goc)

        # thanh ket noi
        grpKetNoi = QGroupBox(); h = QHBoxLayout(grpKetNoi)
        self.cboCong = QComboBox(); self.cboCong.setMinimumWidth(280)
        self.btnLamMoi = QPushButton("Làm mới")
        self.cboCam = QComboBox(); self.cboCam.addItems(["Camera %d" % i for i in range(4)])
        self.cboBaud = QComboBox(); self.cboBaud.addItems(["115200", "57600", "38400", "19200", "9600"])
        self.btnKetNoi = QPushButton("Đang gửi HOME…"); self.btnKetNoi.setCheckable(True)
        self.btnKetNoi.setFixedWidth(max(110, self.btnKetNoi.sizeHint().width()))
        self.btnKetNoi.setText("Kết nối")
        self.lblDenKetNoi = QLabel(); self.lblDenKetNoi.setFixedSize(16, 16)
        self.lblTrangThaiKetNoi = QLabel("Ngắt kết nối")
        self.lblTrangThaiKetNoi.setFixedWidth(self.lblTrangThaiKetNoi.sizeHint().width())
        for w in (QLabel("Cổng:"), self.cboCong, self.btnLamMoi, QLabel("Camera:"), self.cboCam,
                  QLabel("Baud:"), self.cboBaud, self.btnKetNoi, self.lblDenKetNoi, self.lblTrangThaiKetNoi):
            h.addWidget(w)
        h.addStretch(1)
        self._den(self.lblDenKetNoi, "#9e9e9e")
        v.addWidget(grpKetNoi)

        # anh camera | (trang thai + bo dem)
        khoi_tren = QWidget(); tren = QHBoxLayout(khoi_tren); tren.setContentsMargins(0, 0, 0, 0)
        khung_anh = QGroupBox("CAMERA")
        va = QVBoxLayout(khung_anh)
        self.lblCamera = QLabel("Chưa kết nối"); self.lblCamera.setAlignment(Qt.AlignCenter)
        self.lblCamera.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.lblCamera.setMinimumSize(320, 240)
        self.lblCamera.setStyleSheet("background:#2b2b2b; color:#dddddd;")
        self.lblThongTinAnh = QLabel("—")
        va.addWidget(self.lblCamera, 1)
        va.addWidget(self.lblThongTinAnh)
        tren.addWidget(khung_anh, 3)

        phai = QWidget(); vp = QVBoxLayout(phai); vp.setContentsMargins(0, 0, 0, 0)
        grpTrangThai = QGroupBox("TRẠNG THÁI ROBOT"); g = QGridLayout(grpTrangThai)
        g.setContentsMargins(12, 12, 12, 12)
        g.setVerticalSpacing(6)
        self.lblTrangThai = QLabel("—"); self.lblTrangThai.setAlignment(Qt.AlignCenter)
        f = QFont(); f.setPointSize(26); f.setBold(True); self.lblTrangThai.setFont(f)
        self.lblTrangThai.setFixedHeight(self.lblTrangThai.fontMetrics().height() + 8)
        self.lblNguon = QLabel("Chưa nhấn nút nào"); self.lblNguon.setAlignment(Qt.AlignCenter)
        self.lblNguon.setWordWrap(True)
        self.lblNguon.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.lblNguon.setFixedHeight(2 * self.lblNguon.fontMetrics().lineSpacing())
        g.addWidget(QLabel("Nút vừa nhấn"), 0, 0, 1, 3, Qt.AlignHCenter)
        g.addWidget(self.lblTrangThai, 1, 0, 1, 3)
        g.addWidget(self.lblNguon, 2, 0, 1, 3)

        # nut dieu khien tren giao dien (thay phim tren may tinh): cung tac dung nhu nut tren mach
        self.btnStart = QPushButton("START")
        self.btnStop = QPushButton("STOP")
        self.btnHome = QPushButton("HOME")
        for cot, (nut, mau, dam) in enumerate(((self.btnStart, "#2e7d32", "#1b5e20"),
                                               (self.btnStop, "#c62828", "#8e0000"),
                                               (self.btnHome, "#616161", "#424242"))):
            nut.setMinimumHeight(48)
            nut.setStyleSheet(f"""
                QPushButton {{ background-color: {mau}; color: white; border-radius: 6px;
                               font-weight: bold; font-size: 15px; }}
                QPushButton:pressed {{ background-color: {dam}; }}
                QPushButton:disabled {{ background-color: #c8c8c8; color: #f2f2f2; }}
            """)
            g.addWidget(nut, 3, cot)
        self.lblTrangThaiAI = QLabel("AI: —"); self.lblTrangThaiAI.setAlignment(Qt.AlignCenter)
        self.lblTrangThaiAI.setWordWrap(True)
        self.lblTrangThaiAI.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.lblTrangThaiAI.setFixedHeight(2 * self.lblTrangThaiAI.fontMetrics().lineSpacing())
        g.addWidget(self.lblTrangThaiAI, 4, 0, 1, 3)
        g.setRowMinimumHeight(5, 6)
        g.addWidget(QLabel("Vị trí robot"), 6, 0, 1, 3, Qt.AlignHCenter)
        self.lblViTriX = QLabel()
        self.lblViTriY = QLabel()
        self.lblViTriZ = QLabel()
        font_gia_tri = QFont(self.font())
        font_gia_tri.setPointSize(14)
        font_gia_tri.setBold(True)
        for cot, nhan in enumerate((self.lblViTriX, self.lblViTriY, self.lblViTriZ)):
            nhan.setAlignment(Qt.AlignCenter)
            nhan.setFont(font_gia_tri)
            nhan.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            g.addWidget(nhan, 7, cot)
            g.setColumnStretch(cot, 1)
        self.cap_nhat_vi_tri()
        vp.addWidget(grpTrangThai)

        # hieu chuan: kiem tra anh xa pixel -> mm tren cac net ve cua tam mica truoc khi cho robot chay
        grpHieuChuan = QGroupBox("HIỆU CHUẨN"); gh = QGridLayout(grpHieuChuan)
        gh.setContentsMargins(12, 12, 12, 12)
        self.lblHieuChuan = QLabel("—"); self.lblHieuChuan.setAlignment(Qt.AlignCenter)
        self.lblHieuChuan.setWordWrap(True)
        self.lblHieuChuan.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.lblHieuChuan.setFixedHeight(5 * self.lblHieuChuan.fontMetrics().lineSpacing() + 6)
        self.btnKiemTraHC = QPushButton("Kiểm tra hiệu chuẩn")
        self.btnApDungHC = QPushButton("Áp dụng hiệu chỉnh")
        for cot, nut in enumerate((self.btnKiemTraHC, self.btnApDungHC)):
            nut.setMinimumHeight(36)
            gh.addWidget(nut, 1, cot)
            gh.setColumnStretch(cot, 1)
        gh.addWidget(self.lblHieuChuan, 0, 0, 1, 2)
        vp.addWidget(grpHieuChuan)

        grpSanPham = QGroupBox("SẢN PHẨM ĐÃ GẮP")
        dem = QGridLayout(grpSanPham)
        dem.setContentsMargins(14, 14, 14, 14)
        dem.setVerticalSpacing(8)
        dem.setRowStretch(0, 1)
        dem.setRowStretch(3, 1)
        font_so_luong = QFont(font_gia_tri)
        font_so_luong.setPointSize(24)
        self.lblSoLuong = {}
        for cot, (loai, ten) in enumerate(HINH.items()):
            dem.addWidget(QLabel(ten), 1, cot, Qt.AlignHCenter)
            lbl = QLabel()
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setFont(font_so_luong)
            lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            self.lblSoLuong[loai] = lbl
            dem.addWidget(lbl, 2, cot)
            dem.setColumnStretch(cot, 1)
        self.dat_lai_bo_dem()
        self.btnDatLaiBoDem = QPushButton("Đặt lại bộ đếm")
        self.btnDatLaiBoDem.setMinimumHeight(42)
        self.btnDatLaiBoDem.setStyleSheet("""
            QPushButton {
                background-color: #176ca6;
                color: white;
                border: 2px solid transparent;
                border-radius: 6px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #145e91; }
            QPushButton:pressed { background-color: #104c78; }
            QPushButton:focus { border-color: #8cc8f1; }
        """)
        dem.addWidget(self.btnDatLaiBoDem, 4, 0, 1, len(HINH))
        vp.addWidget(grpSanPham, 1)
        # cot phai dat trong vung cuon: man hinh thap thi hien thanh cuon doc thay vi ep cac dong
        # chong len nhau (nhan co chieu cao co dinh + nut co chieu cao toi thieu khong the co lai)
        cuon_phai = QScrollArea(); cuon_phai.setWidget(phai); cuon_phai.setWidgetResizable(True)
        cuon_phai.setFrameShape(QFrame.NoFrame)
        cuon_phai.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        cuon_phai.setMinimumWidth(phai.minimumSizeHint().width()
                                  + cuon_phai.verticalScrollBar().sizeHint().width() + 4)
        tren.addWidget(cuon_phai, 1)

        # nhat ky
        grpNhatKy = QGroupBox("NHẬT KÝ LỆNH, ACK VÀ LỖI")
        vn = QVBoxLayout(grpNhatKy)
        self.txtNhatKy = QPlainTextEdit(); self.txtNhatKy.setReadOnly(True)
        self.txtNhatKy.setMaximumBlockCount(5000)
        self.txtNhatKy.setMinimumHeight(70)
        self.txtNhatKy.setFont(QFont("Consolas", 10))
        self.btnXoaNhatKy = QPushButton("Xoá màn hình nhật ký")
        vn.addWidget(self.txtNhatKy); vn.addWidget(self.btnXoaNhatKy, 0, Qt.AlignRight)

        # khoi tren | nhat ky: thanh keo doc, nguoi van hanh keo de doi ti le; khong cho thu mat han phan nao
        tach = QSplitter(Qt.Vertical)
        tach.addWidget(khoi_tren); tach.addWidget(grpNhatKy)
        tach.setChildrenCollapsible(False)
        tach.setStretchFactor(0, 3); tach.setStretchFactor(1, 1)
        tach.setSizes([600, 200])
        v.addWidget(tach, 1)
        self.statusBar()

        # noi nut voi ham
        self.btnLamMoi.clicked.connect(self.lam_moi_cong)
        self.btnKetNoi.toggled.connect(self.bat_tat_ket_noi)
        self.btnDatLaiBoDem.clicked.connect(self.dat_lai_bo_dem)
        self.btnXoaNhatKy.clicked.connect(self.txtNhatKy.clear)
        self.btnStart.clicked.connect(lambda: self.bam_nut("START", "giao_dien"))
        self.btnStop.clicked.connect(lambda: self.bam_nut("STOP", "giao_dien"))
        self.btnHome.clicked.connect(lambda: self.bam_nut("HOME", "giao_dien"))
        self.btnKiemTraHC.clicked.connect(self.kiem_tra_hieu_chuan)
        self.btnApDungHC.clicked.connect(self.ap_dung_hieu_chinh)
        self._cap_nhat_nut()

    # ---------------- tien ich ----------------
    def _dung_luong(self, th, cho_ms):
        """Bao luong dung, cho toi da cho_ms. Chua dung kip thi giu lai trong luong_cho_dung
        (huy QThread dang chay = loi 'QThread: Destroyed while thread is still running')."""
        th.dang_chay = False
        for sig in ("co_anh", "co_chuoi", "co_ack", "san_sang", "co_trang_thai", "co_hieu_chuan",
                    "thong_bao_loi", "loi", "mat_ket_noi"):   # khung/dong den muon: bo qua
            if hasattr(th, sig):
                try:
                    getattr(th, sig).disconnect()
                except (RuntimeError, TypeError):
                    pass
        if not th.wait(cho_ms):
            self.luong_cho_dung.append(th)
            th.finished.connect(lambda t=th: t in self.luong_cho_dung and self.luong_cho_dung.remove(t))

    def _cap_nhat_nut(self):
        """Bat/tat 3 nut theo ket noi. START can mach that (co robot nhan lenh) va AI da nap xong."""
        ket_noi = self.ser is not None and not self.dang_ngat
        co_robot = True
        if self.ai_worker is not None and self.ai_worker.ai is not None:
            co_robot = bool(getattr(self.ai_worker.ai, "co_robot", True))
        if not ket_noi:
            ly_do = "Chưa kết nối"
        elif self.chi_camera:
            ly_do = "Chế độ chỉ camera: không có robot nhận lệnh"
        elif not self.ai_san_sang:
            ly_do = "Module AI đang nạp model, mở camera…"
        elif not co_robot:
            ly_do = "AI chỉ nhận diện (thiếu hiệu chuẩn / ROI / cấu hình robot): không gửi lệnh gắp"
        elif self.hieu_chuan is not None and self.hieu_chuan["ma"] not in ("OK", "BO_QUA"):
            ly_do = {"CHUA": "Chưa kiểm tra hiệu chuẩn: bấm Kiểm tra hiệu chuẩn",
                     "DANG": "Đang kiểm tra hiệu chuẩn…",
                     "FIX": "Camera bị xê dịch: bấm Áp dụng hiệu chỉnh trước",
                     }.get(self.hieu_chuan["ma"], "Hiệu chuẩn không đạt: xem khung HIỆU CHUẨN")
        else:
            ly_do = ""
        self.btnStart.setEnabled(not ly_do)
        self.btnStart.setToolTip(ly_do or "Bật chế độ tự động gắp")
        for nut in (self.btnStop, self.btnHome):
            nut.setEnabled(ket_noi)
        hc = self.hieu_chuan
        self.btnKiemTraHC.setEnabled(ket_noi and hc is not None and hc["ma"] not in ("DANG", "BO_QUA"))
        self.btnApDungHC.setEnabled(ket_noi and hc is not None and bool(hc.get("ap_dung")))
        self.btnKiemTraHC.setToolTip("Dọn sản phẩm khỏi tấm mica, robot ở vị trí chờ, rồi bấm (≈1 s)")
        self.btnApDungHC.setToolTip("Lưu bản hiệu chỉnh (bản cũ chép vào calibration/history/)")
        self.btnStop.setToolTip("Dừng robot, AI dừng khẩn và tắt tự động" if ket_noi else "Chưa kết nối")
        self.btnHome.setToolTip("Robot về gốc (HOME), AI tắt tự động" if ket_noi else "Chưa kết nối")

    def _hien_trang_thai_ai(self, chuoi):
        self.lblTrangThaiAI.setText(chuoi)

    # ---------------- hieu chuan ----------------
    def _nhan_hieu_chuan(self, hc):
        cu = self.hieu_chuan
        self.hieu_chuan = hc
        if hc is None:
            self.lblHieuChuan.setText("Không có robot: không cần kiểm tra"); self.lblHieuChuan.setStyleSheet("")
        else:
            mau = {"OK": "#2e7d32", "FIX": "#e65100", "BLOCK": "#c62828", "BO_QUA": "#c62828"}.get(hc["ma"], "#555555")
            self.lblHieuChuan.setText(hc["chu"])
            self.lblHieuChuan.setStyleSheet("color:%s; font-weight:bold;" % mau)
            if hc["ma"] in ("OK", "FIX", "BLOCK", "BO_QUA") and (cu is None or cu.get("t") != hc.get("t")
                                                                 or cu.get("chu") != hc["chu"]):
                dong = "HIỆU CHUẨN %s: %s" % (hc["ma"], hc["chu"])
                if hc["ma"] in ("BLOCK", "BO_QUA"):
                    self.ghi_loi("HIỆU CHUẨN", hc["chu"])
                else:
                    self.ghi(dong, tren_man_hinh=dong)
        self._cap_nhat_nut()

    def kiem_tra_hieu_chuan(self):
        if self.ai_worker is None:
            return
        self.ghi("NUT               : Kiểm tra hiệu chuẩn (giao diện)",
                 tren_man_hinh="Kiểm tra hiệu chuẩn: giữ tấm mica trống, robot ở vị trí chờ…")
        self.ai_worker.goi_ham("yeu_cau_kiem_tra")
        self.hieu_chuan = dict(self.hieu_chuan or {}, ma="DANG", ap_dung=False)   # khoa nut toi khi co ket qua
        self._cap_nhat_nut()

    def ap_dung_hieu_chinh(self):
        if self.ai_worker is None or not (self.hieu_chuan or {}).get("ap_dung"):
            return
        hoi = QMessageBox.question(
            self, "Áp dụng hiệu chỉnh",
            "%s\n\nLưu bản hiệu chuẩn mới (chỉ bù phần camera xê dịch)?\n"
            "Bản cũ được chép vào DELTA_AI_VISION/calibration/history/." % self.hieu_chuan["chu"])
        if hoi != QMessageBox.Yes:
            return
        self.ghi("NUT               : Áp dụng hiệu chỉnh (giao diện)", tren_man_hinh="Áp dụng hiệu chỉnh hiệu chuẩn")
        self.ai_worker.goi_ham("ap_dung_hieu_chinh")
        self.hieu_chuan = dict(self.hieu_chuan, ap_dung=False)
        self._cap_nhat_nut()

    def _loi_ham_ai(self, thong_bao):
        self.ghi_loi("AI", thong_bao)

    def dat_lai_bo_dem(self):
        self.so_san_pham = dict.fromkeys(HINH, 0)
        for lbl in self.lblSoLuong.values():
            lbl.setText("0")

    def cap_nhat_vi_tri(self, x="0", y="0", z="0"):
        self.lblViTriX.setText("X: %s" % x)
        self.lblViTriY.setText("Y: %s" % y)
        self.lblViTriZ.setText("Z: %s" % z)

    @staticmethod
    def _den(lbl, mau):
        lbl.setStyleSheet("background:%s; border-radius:8px;" % mau)

    def ghi(self, noi_dung, *, tren_man_hinh=None):
        gio = time.strftime("%H:%M:%S")
        if tren_man_hinh is not None:
            self.txtNhatKy.appendPlainText(f"{gio}  {tren_man_hinh}")
        self.file_log.write(f"{gio}  {noi_dung}\n")
        self.file_log.flush()

    def ghi_loi(self, nguon, noi_dung, *, boi_canh=""):
        vi_tri = "Chưa có tọa độ từ STM32"
        if self.vi_tri_gan_nhat is not None:
            x, y, z = self.vi_tri_gan_nhat
            vi_tri = f"X={x} Y={y} Z={z}"
        dong = f"ERROR {nguon}  {noi_dung}"
        if boi_canh:
            dong += f" | {boi_canh}"
        dong += f" | {vi_tri}"
        self.ghi(dong, tren_man_hinh=dong)

    def gui_stm32(self, dong):
        """Gui 1 dong chu cho STM32, ket thuc bang self.ket_thuc. Tra ve True neu da gui."""
        if self.ser is None:
            return False
        if self.chi_camera:
            self.ghi("                    (chế độ chỉ camera, không gửi STM32: %s)" % dong)
            return False
        try:
            with self.khoa_ghi:
                self.ser.write((dong + self.ket_thuc).encode("ascii", errors="replace"))
            return True
        except Exception as e:
            self.ngat_ket_noi(f'Lỗi gửi "{dong}": {e}', loi=True)
            return False

    # ---------------- hang doi lenh, cho ACK ----------------
    def xep_lenh(self, dong, tu, ngat=False, stm32=None, ai=None):
        """Dua 1 lenh vao hang doi. tu = "ket_noi" (HOME tu dong) / "ai" (module AI) / "mach" (nut vat ly)
        / "giao_dien" (nut tren giao dien). stm32 / ai: chuoi gui cho tung ben; bo trong thi lenh cua AI
        di xuong STM32, lenh con lai chi bao AI. STOP: xoa hang doi, xu ly ngay.
        ngat=True: HOME gui truoc khi ngat ket noi, du ACK (hoac het gio) thi ngat."""
        if self.ser is None:
            return
        if self.dang_ngat and not ngat:
            self.ghi("                    (đang ngắt kết nối, bỏ qua \"%s\")" % dong)
            return
        if stm32 is None and ai is None:
            if tu == "ai":
                stm32 = dong
            else:
                ai = dong
        if dong.split()[0].upper() == "STOP":
            self._xoa_hang_doi("STOP")
        self.hang_lenh.append({"dong": dong, "tu": tu, "ngat": ngat, "stm32": stm32, "ai": ai})
        self._xu_ly_tiep()

    def _xoa_hang_doi(self, ly_do):
        bo = ([self.dang_cho["dong"]] if self.dang_cho else []) + [m["dong"] for m in self.hang_lenh]
        self.hang_lenh.clear()
        self.dang_cho = None
        if bo:
            self.ghi("HÀNG ĐỢI          : %s -> bỏ %d lệnh chưa đủ ACK: %s" % (ly_do, len(bo), " | ".join(bo)))

    def _ai_con_song(self):
        return self.ai_worker is not None and self.ai_worker.isRunning()

    def _lenh_stm32_dang_cho(self):
        """Ten lenh dang cho STM32 tra loi (vd "HOME"), hoac ""."""
        muc = self.dang_cho
        if muc is None or "STM32" not in muc["cho"]:
            return ""
        return muc["stm32"].split()[0].upper()

    def _xu_ly_tiep(self):
        """Lay lenh dau hang doi, gui cho ben lien quan, cho phan hoi."""
        while self.dang_cho is None and self.hang_lenh:
            muc = self.hang_lenh.popleft()
            muc.update(cho=set(), t=time.monotonic())
            if muc["stm32"] and self.gui_stm32(muc["stm32"]):
                muc["cho"].add("STM32")
                ten = muc["stm32"].split()[0].upper()
                muc["khoa_stm32"] = PHAN_HOI_STM32.get(ten, ("ACK " + ten,))
                muc["han_stm32"] = HAN_CHO_STM32_S.get(ten, self.cho_ack_s)
                if ten in HINH:
                    self.hinh_cho_dem.append(ten)     # dem khi robot bao DONE PICK
            if muc["ai"] and self._ai_con_song():
                self.ai_worker.gui_lenh(muc["ai"])
                muc["cho"].add("AI")
            den = " + ".join(sorted(muc["cho"])) or "(không bên nào)"
            cho = []
            if "STM32" in muc["cho"]:
                cho.append("STM32: " + " / ".join(muc["khoa_stm32"]))
            if "AI" in muc["cho"]:
                cho.append("AI: ACK " + muc["ai"])
            con = len(self.hang_lenh)
            tren_man_hinh = f'PC → STM32  {muc["stm32"]}' if "STM32" in muc["cho"] else None
            self.ghi("PC   -> %-9s : %s   (chờ %s%s)" % (den.replace(" ", ""), muc["dong"], "; ".join(cho) or "-",
                                                         ", còn %d lệnh xếp hàng" % con if con else ""),
                     tren_man_hinh=tren_man_hinh)
            if muc["cho"]:
                self.dang_cho = muc
            elif muc.get("ngat"):                         # khong gui duoc cho ai -> ngat luon
                self._xong_lenh(muc)
                return

    def _nhan_ack(self, ben, dong):
        """ben = "STM32" / "AI" tra loi. Dung phan hoi cua lenh dang cho -> du het thi xu ly lenh sau."""
        muc = self.dang_cho
        if muc is None or ben not in muc["cho"]:
            return
        khoa = muc["khoa_stm32"] if ben == "STM32" else ("ACK " + muc["ai"].split()[0].upper(),)
        if not dong.upper().startswith(khoa):
            return
        muc["cho"].discard(ben)
        self.ghi("                    ✓ %s từ %s sau %.2f s" % (dong, ben, time.monotonic() - muc["t"]))
        if not muc["cho"]:
            self._xong_lenh(muc)

    def _stm32_bao_loi(self, dong):
        """Dong ERR khi dang cho STM32: lenh that bai, khong cho het gio."""
        muc = self.dang_cho
        if muc is None or "STM32" not in muc["cho"]:
            return
        muc["cho"].discard("STM32")
        self.ghi("                    ✗ %s thất bại: %s" % (muc["stm32"], dong))
        if muc["stm32"].split()[0].upper() in HINH and self.hinh_cho_dem:
            self.hinh_cho_dem.pop()                   # lenh vua gui bi tu choi: khong cho DONE cua no
        if not muc["cho"]:
            self._xong_lenh(muc)

    def _xong_lenh(self, muc):
        """Lenh da du ACK (hoac het gio): lenh HOME truoc khi ngat -> ngat that; con lai -> xu ly lenh sau."""
        self.dang_cho = None
        if muc.get("ngat"):
            self.ngat_ket_noi("Đã ngắt kết nối")
        else:
            self._xu_ly_tiep()

    def _ai_bao_ack(self, s):
        self.ghi("AI   -> PC        : %s" % s, tren_man_hinh=f"AI → PC     {s}")
        self._nhan_ack("AI", s)

    def _ai_san_sang(self):
        self.ai_san_sang = True
        self.ghi("Module AI sẵn sàng (đã mở camera, nạp model)")
        if self.ai_worker is not None and self.ai_worker.camera_preview is not None:
            self.so_khung_truc_tiep = 0
            self.dem_khung, self.t_fps = 0, time.monotonic()
            self.dong_ho_camera.start()
        if self.dang_cho is not None and "AI" in self.dang_cho["cho"]:
            self.dang_cho["t"] = time.monotonic()      # bat dau tinh gio cho ACK cua AI tu luc nay
        self._cap_nhat_nut()

    def _xu_ly_hang_doi(self):
        """Moi 20 ms: lay het dong trong hang doi nhan (dung thu tu den), roi kiem tra het gio ACK."""
        while self.ser is not None:
            try:
                dong = self.hang_nhan.get_nowait()
            except queue.Empty:
                break
            self.nhan_dong_stm32(dong)
        self._kiem_tra_het_gio_ack()

    def _kiem_tra_het_gio_ack(self):
        muc = self.dang_cho
        if muc is None:
            return
        if "AI" in muc["cho"] and not self._ai_con_song():     # module AI da dung (loi) -> khong cho nua
            muc["cho"].discard("AI")
            self.ghi_loi("AI", "Module đã dừng khi đang chờ ACK", boi_canh=f'Lệnh: {muc["dong"]}')
        elif "AI" in muc["cho"] and not self.ai_san_sang and not muc["ngat"]:
            muc["t"] = time.monotonic()                         # luc ket noi, cho AI nap xong model
            return
        han = muc.get("han_stm32", self.cho_ack_s) if "STM32" in muc["cho"] else self.cho_ack_s
        if muc["cho"] and time.monotonic() - muc["t"] <= han:
            return
        if muc["cho"]:
            thieu = []
            if "STM32" in muc["cho"]:
                thieu.append("STM32 " + " / ".join(muc["khoa_stm32"]))   # robot van co the dang chay
            if "AI" in muc["cho"]:
                thieu.append("AI ACK " + muc["ai"])
            nguon = " + ".join(sorted(muc["cho"]))
            self.ghi_loi(nguon, f'Hết {han:.1f} s chưa nhận {"; ".join(thieu)}',
                         boi_canh=f'Lệnh: {muc["dong"]}')
        self._xong_lenh(muc)

    # ---------------- ket noi COM ----------------
    def lam_moi_cong(self):
        cu = self.cboCong.currentText()
        self.cboCong.clear()
        for p in serial.tools.list_ports.comports():
            self.cboCong.addItem("%s – %s" % (p.device, p.description), p.device)
        self.cboCong.addItem("Không dùng COM – chỉ thử camera", KHONG_COM)
        i = self.cboCong.findText(cu)
        if i >= 0:
            self.cboCong.setCurrentIndex(i)

    def bat_tat_ket_noi(self, bat):
        if not bat:
            self.ngat_co_home()
            return
        cong = self.cboCong.currentData()
        if not cong:
            self.btnKetNoi.blockSignals(True); self.btnKetNoi.setChecked(False); self.btnKetNoi.blockSignals(False)
            QMessageBox.warning(self, "Chưa có cổng COM", "Cắm mạch vào USB rồi bấm Làm mới.")
            return
        self.chi_camera = cong == KHONG_COM
        try:
            if self.chi_camera:
                self.ser = _KhongCom()
            else:
                self.ser = serial.serial_for_url(cong, baudrate=int(self.cboBaud.currentText()), timeout=0.1)
        except Exception as e:
            self.chi_camera = False
            self.ser = None
            self.btnKetNoi.blockSignals(True); self.btnKetNoi.setChecked(False); self.btnKetNoi.blockSignals(False)
            self.ghi_loi("COM", f"Không mở được {cong}: {e}")
            QMessageBox.warning(self, "Không mở được cổng", "%s\n\n%s" % (cong, e))
            return
        self.cap_nhat_vi_tri()
        self.hang_lenh.clear(); self.dang_cho = None; self.ai_san_sang = False
        self.robot_tam_dung, self.robot_dang_home = None, False
        self.cho_robot_ranh = False
        self.hinh_cho_dem.clear()
        self.hang_nhan = queue.Queue()
        self.reader = SerialReader(self.ser, self.hang_nhan)
        self.reader.mat_ket_noi.connect(lambda e: self.ngat_ket_noi("Mất kết nối: %s" % e, loi=True))
        self.reader.start()
        self.dong_ho.start()

        # mo camera + chay module AI voi camera da chon
        cam = self.cboCam.currentIndex()
        self.lblCamera.setText("Đang mở camera %d…" % cam)
        self.ai_worker = AiWorker(self.lop_ai, cam)
        self.ai_worker.co_anh.connect(self.hien_anh)
        self.ai_worker.co_chuoi.connect(self.nhan_chuoi_ai)
        self.ai_worker.co_ack.connect(self._ai_bao_ack)
        self.ai_worker.san_sang.connect(self._ai_san_sang)
        self.ai_worker.co_trang_thai.connect(self._hien_trang_thai_ai)
        self.ai_worker.co_hieu_chuan.connect(self._nhan_hieu_chuan)
        self.ai_worker.thong_bao_loi.connect(self._loi_ham_ai)
        self.ai_worker.loi.connect(self.loi_ai)
        self.ai_worker.start()

        self.btnKetNoi.setText("Ngắt kết nối")
        self._den(self.lblDenKetNoi, "#2e7d32")
        self.lblTrangThaiKetNoi.setText("Kết nối")
        for w in (self.cboCong, self.cboCam, self.cboBaud, self.btnLamMoi):
            w.setEnabled(False)
        if self.chi_camera:
            self.ghi("Chế độ chỉ camera (không có COM), camera %d: chỉ nhận diện, không gửi lệnh xuống STM32" % cam,
                     tren_man_hinh="Chế độ chỉ camera: không có COM, không gửi lệnh xuống STM32")
        else:
            self.ghi("Đã kết nối %s, %s baud, camera %d" % (cong, self.cboBaud.currentText(), cam))
        self._cap_nhat_nut()
        self.xep_lenh("HOME", "ket_noi")

    def ngat_co_home(self):
        """Gui HOME cho module AI, cho ACK hoac het gio roi dong ket noi."""
        if self.ser is None or self.dang_ngat:
            if self.ser is None:
                self.ngat_ket_noi("Đã ngắt kết nối")
            return
        self.dang_ngat = True
        self.cap_nhat_vi_tri()
        self.btnKetNoi.blockSignals(True); self.btnKetNoi.setChecked(True); self.btnKetNoi.blockSignals(False)
        self.btnKetNoi.setEnabled(False); self.btnKetNoi.setText("Đang gửi HOME…")
        self._cap_nhat_nut()
        muc = self.dang_cho
        if muc is not None and muc["dong"] == "HOME" and "AI" in muc["cho"]:
            self.hang_lenh.clear()
            muc["ngat"] = True
            muc["t"] = time.monotonic()
            return
        self._xoa_hang_doi("Ngắt kết nối")
        self.xep_lenh("HOME", "ket_noi", ngat=True)

    def ngat_ket_noi(self, ly_do, *, loi=False):
        if self.ser is not None and loi:
            self.ghi_loi("COM", ly_do)
        self.dang_ngat = False
        self.cap_nhat_vi_tri()
        self.vi_tri_gan_nhat = None
        self.echo_stm32 = ""
        self.btnKetNoi.setEnabled(True)
        self.dong_ho.stop()
        self.dong_ho_camera.stop()
        self.hang_lenh.clear(); self.dang_cho = None
        if self.ai_worker is not None:
            self._dung_luong(self.ai_worker, 300)
            self.ai_worker = None
            self.pixmap = None
            self.lblCamera.clear(); self.lblCamera.setText("Chưa kết nối")
            self.lblThongTinAnh.setText("—")
        if self.reader is not None:
            self._dung_luong(self.reader, 300)
            self.reader = None
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None
            self.chi_camera = False
            if not loi:
                self.ghi(ly_do)
        self.btnKetNoi.blockSignals(True); self.btnKetNoi.setChecked(False); self.btnKetNoi.blockSignals(False)
        self.btnKetNoi.setText("Kết nối")
        self._den(self.lblDenKetNoi, "#c62828" if loi else "#9e9e9e")
        self.lblTrangThaiKetNoi.setText("Ngắt kết nối")   # ly do chi tiet nam trong nhat ky
        for w in (self.cboCong, self.cboCam, self.cboBaud, self.btnLamMoi):
            w.setEnabled(True)
        self.ai_san_sang = False
        self.lblTrangThaiAI.setText("AI: —")
        self.hieu_chuan = None
        self.lblHieuChuan.setText("—"); self.lblHieuChuan.setStyleSheet("")
        self._cap_nhat_nut()
        if self.dong_sau_ngat:                    # nguoi dung da bam dong cua so: ngat xong thi dong
            self.dong_sau_ngat = False
            QTimer.singleShot(0, self.close)

    # ---------------- nut START / STOP / HOME ----------------
    def bam_nut(self, ten, tu="mach"):
        """tu = "mach": nut vat ly (robot da tu xu ly) -> chi bao module AI.
        tu = "giao_dien": nut tren giao dien -> gui lenh firmware tuong ung + bao module AI."""
        nguon = "giao diện" if tu == "giao_dien" else "mạch (nút vật lý)"
        if self.dang_ngat or self.ser is None:
            self.ghi("NUT               : %s   (%s) - chưa kết nối / đang ngắt, bỏ qua" % (ten, nguon))
            return
        self.ghi("NUT               : %s   (%s)" % (ten, nguon), tren_man_hinh=f"Nút {ten} ({nguon})")
        if ten in ("STOP", "HOME"):
            self.cho_robot_ranh = False
        if tu != "giao_dien":
            self.xep_lenh(ten, "mach")
        elif ten in ("STOP", "HOME"):
            self.xep_lenh(ten, tu, stm32=ten, ai=ten)
        else:
            self._start_giao_dien()
        self._bao_nut(ten, nguon)

    def _bao_nut(self, ten, nguon):
        """Chi cap nhat o "Nut vua nhan"."""
        self.lblTrangThai.setText(ten)
        mau = {"HOME": "#424242", "START": "#2e7d32", "STOP": "#c62828"}[ten]
        self.lblTrangThai.setStyleSheet("color:%s;" % mau)
        self.lblNguon.setText("Nhấn trên %s lúc %s" % (nguon, time.strftime("%H:%M:%S")))

    def _start_giao_dien(self):
        """Firmware khong co lenh START qua UART. Neu robot dang tam dung sau STOP:
        - dang PICK ma CHUA giu vat: CANCEL roi bat tu dong -> AI nhin lai camera, ra lenh moi
          (RESUME se gap lai dung vat ma AI da huy job -> co the gap 2 lan);
        - dang giu vat, hoac dang MOVE/HOME do: RESUME cho robot lam xong (mang vat toi hop / HOME xong),
          roi moi bat tu dong (cho_robot_ranh)."""
        td = self.robot_tam_dung
        if td is None or self.chi_camera:
            self.xep_lenh("START", "giao_dien", ai="START")
        elif td["viec"] == "PICK" and not td["giu_vat"]:
            self.ghi("                    robot đang tạm dừng, chưa giữ vật -> CANCEL rồi bật tự động")
            self.xep_lenh("START", "giao_dien", stm32="CANCEL", ai="START")
        else:
            ly_do = "đang giữ vật -> mang tới hộp" if td["giu_vat"] else "làm nốt %s" % (td["viec"] or "việc đang dở")
            self.ghi("                    robot đang tạm dừng, %s (RESUME); xong mới bật tự động" % ly_do,
                     tren_man_hinh=f"Robot làm tiếp việc dở ({ly_do}), xong mới bật tự động")
            self.cho_robot_ranh = True
            self.xep_lenh("RESUME", "giao_dien", stm32="RESUME")

    # ---------------- du lieu den ----------------
    def nhan_chuoi_ai(self, chuoi):
        for dong in chuoi.splitlines():
            dong = dong.strip()
            phan = dong.split()
            if not phan:
                continue
            self.ghi(f"AI   -> PC        : {dong}")
            ten, *tham_so = phan
            ten = ten.upper()
            if ten in HINH:
                try:
                    hop_le = len(tham_so) == 2 and all(isfinite(float(so)) for so in tham_so)
                except ValueError:
                    hop_le = False
                if not hop_le:
                    self.ghi_loi("AI", "Lệnh phân loại cần hai tọa độ số", boi_canh=f"Lệnh: {dong}")
                    continue
            elif ten != "STOP" or tham_so:
                self.ghi(f"Bỏ qua dòng AI ngoài bộ lệnh STM32: {dong}")
                continue
            self.xep_lenh(" ".join((ten, *tham_so)), "ai")

    def _nhan_vi_tri(self, toa_do):
        if len(toa_do) == 2:
            toa_do = (*toa_do, "0")    # tuong thich goi VITRI x y cua firmware cu
        try:
            x, y, z = toa_do
            hop_le = all(isfinite(float(truc)) for truc in toa_do)
        except ValueError:
            hop_le = False
        if not hop_le:
            self.ghi_loi("STM32", "Tọa độ không hợp lệ cho VITRI x y z")
            return

        self.vi_tri_gan_nhat = (x, y, z)
        if not self.dang_ngat:
            self.cap_nhat_vi_tri(x, y, z)

    def nhan_dong_stm32(self, dong):
        """Moi dong firmware gui len (dung thu tu). Xem DELTA_AI_VISION/docs/LOG_PHAN_HOI_LENH_UART.md."""
        phan = dong.split()
        ten = phan[0].upper() if phan else ""
        hoa = dong.upper()
        ket_qua = ten in DONG_KET_QUA
        self.ghi("STM32 -> PC       : %s" % dong, tren_man_hinh=f"STM32 → PC  {dong}" if ket_qua else None)
        if dong.startswith(">"):                    # firmware in lai lenh vua nhan
            self.echo_stm32 = dong[1:].strip()
            return
        if ten == "VITRI":                          # firmware cu: VITRI x y [z]
            self._nhan_vi_tri(phan[1:])
            return
        lenh_cho = self._lenh_stm32_dang_cho()      # lenh PC dang cho tra loi (truoc khi dong nay ACK no)

        # vi tri robot: READY / DONE ... / STOPPED ... deu kem "tip=(x, y, z)" = vi tri hien tai
        # (ACK PICK cung co tip= nhung la DIEM DICH, khong phai vi tri hien tai)
        if ten in ("READY", "DONE", "STOPPED") or hoa.startswith("E0="):
            m = TIP.search(dong)
            if m:
                self._nhan_vi_tri(m.groups())

        if ten.rstrip(":") in ("ERR", "ERROR"):
            boi_canh = f"Sau lệnh: {self.echo_stm32}" if self.echo_stm32 else ""
            self.ghi_loi("STM32", dong, boi_canh=boi_canh)
            self.cho_robot_ranh = False             # robot loi -> khong tu bat tu dong
            if hoa.startswith("ERR HOME"):
                self.robot_dang_home = False
            if not lenh_cho:                        # loi tu phat (vd ERR LIMIT): firmware huy viec + hang doi
                self.hinh_cho_dem.clear()

        if self.ai_worker is not None:              # moi dong (ACK/DONE/ERR...) cho module AI theo doi job
            self.ai_worker.gui_dong_stm32(dong)
        if ten.rstrip(":") in ("ERR", "ERROR"):
            self._stm32_bao_loi(dong)               # lenh dang cho that bai ngay, khong doi het gio
        else:
            self._nhan_ack("STM32", dong)

        # ---- trang thai robot + nut vat ly (firmware tu xu ly nut, PC chi thay ket qua) ----
        if ten == "STOPPED":                        # STOPPED PICK tai tip=(...) | dang giu vat: CO | ...
            self.robot_tam_dung = {"viec": phan[1].upper() if len(phan) > 1 else "",
                                   "giu_vat": "DANG GIU VAT: CO" in hoa}
            self.robot_dang_home = False
            self.cho_robot_ranh = False
            while len(self.hinh_cho_dem) > 1:      # "hang doi: da huy": chi con viec dang do (RESUME lam tiep)
                self.hinh_cho_dem.pop()
            if lenh_cho != "STOP":                  # PC khong gui STOP -> nut STOP tren mach (hoac '!')
                self.bam_nut("STOP")
        elif hoa.startswith("[RESUME]"):
            self.robot_tam_dung = None
            if lenh_cho != "RESUME":                # PC khong gui RESUME -> nut START tren mach
                self._bao_nut("START", "mạch (nút vật lý)")
                if "KHONG CO VIEC" in hoa:
                    self.xep_lenh("START", "mach")
                else:                               # robot lam tiep viec dang do -> xong moi bat tu dong
                    self.cho_robot_ranh = True
                    self.ghi("                    robot làm tiếp việc dở, xong mới bật tự động cho AI")
        elif hoa.startswith("[CANCEL]") or hoa.startswith("OK (KHONG CO VIEC"):
            self.robot_tam_dung = None
            self.hinh_cho_dem.clear()               # viec dang do bi huy: khong con DONE PICK nao
        elif hoa.startswith("[HOME]") and not self.robot_dang_home:
            self.robot_dang_home = True
            self.robot_tam_dung = None
            if lenh_cho != "HOME" and not self.cho_robot_ranh:   # PC khong gui HOME -> nut HOME tren mach
                self.bam_nut("HOME")
        if ten == "READY":
            self.robot_dang_home = False
            self.robot_tam_dung = None
            self.hinh_cho_dem.clear()               # HOME xong: robot khong con lenh nao
        if hoa.startswith("DONE PICK"):             # chi DONE PICK la xong (DONE PLACE/UP/SORT thi chua)
            self.robot_tam_dung = None
            hinh = self.hinh_cho_dem.popleft() if self.hinh_cho_dem else None   # lenh cu nhat xong truoc
            if hinh in self.so_san_pham:
                self.so_san_pham[hinh] += 1
                self.lblSoLuong[hinh].setText(str(self.so_san_pham[hinh]))
        if self.cho_robot_ranh and (hoa.startswith("DONE PICK") or hoa.startswith("DONE MOVE") or ten == "READY"):
            self.cho_robot_ranh = False
            self.ghi("                    robot đã xong việc dở -> bật tự động cho AI")
            self.xep_lenh("START", "mach")

        if len(phan) == 1 and ten in NUT:           # firmware cu: gui ten nut tran khi nhan nut vat ly
            self.bam_nut(ten)

    def _hien_camera_truc_tiep(self):
        if self.ai_worker is None or self.ai_worker.camera_preview is None:
            return
        self.so_khung_truc_tiep, anh = self.ai_worker.camera_preview.latest_preview(self.so_khung_truc_tiep)
        if anh is not None:
            self.hien_anh(anh)

    def hien_anh(self, anh):
        if self.ai_worker is None:          # khung den muon sau khi da ngat
            return
        anh = np.ascontiguousarray(anh)
        h, w = anh.shape[:2]
        if anh.ndim == 2:
            qimg = QImage(anh.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        else:
            qimg = QImage(anh.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy()
        self.pixmap = QPixmap.fromImage(qimg)
        self._ve_lai_anh()
        self.dem_khung += 1
        dt = time.monotonic() - self.t_fps
        if dt >= 1.0:
            che_do = "Trực tiếp" if self.dong_ho_camera.isActive() else "Ảnh AI"
            self.lblThongTinAnh.setText("%s   %d × %d   %.1f khung/s" % (che_do, w, h, self.dem_khung / dt))
            self.dem_khung, self.t_fps = 0, time.monotonic()

    def _ve_lai_anh(self):
        if self.pixmap is not None:
            self.lblCamera.setPixmap(self.pixmap.scaled(self.lblCamera.size(), Qt.KeepAspectRatio,
                                                        Qt.SmoothTransformation))

    def _kich_thuoc_ban_dau(self):
        """Cua so ban dau 1280x800 nhung khong vuot vung lam viec cua man hinh (tru thanh tac vu),
        de che do cua so thuong van thay duoc phan nhat ky."""
        man_hinh = self.screen() or QApplication.primaryScreen()
        if man_hinh is None:
            self.resize(1280, 800)
            return
        vung = man_hinh.availableGeometry()
        rong = min(1280, int(vung.width() * 0.95))
        cao = min(800, int(vung.height() * 0.90))    # chua cho thanh tieu de cua so
        self.resize(rong, cao)
        self.move(vung.x() + (vung.width() - rong) // 2, vung.y() + max(0, (vung.height() - cao) // 2 - 15))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._ve_lai_anh()

    def loi_ai(self, thong_bao):
        self.ghi_loi("AI", thong_bao)
        self.dong_ho_camera.stop()
        self.pixmap = None
        self.lblCamera.setText("Module AI dừng do lỗi:\n" + thong_bao)
        self.statusBar().showMessage("Lỗi module AI – xem nhật ký")

    # ---------------- dong ung dung ----------------
    def closeEvent(self, e):
        if self.ser is not None:                  # gui HOME cho AI, ngat ket noi xong moi dong cua so
            e.ignore()
            self.dong_sau_ngat = True
            self.ngat_co_home()
            return
        self.ngat_ket_noi("Đóng chương trình")
        self.hide()
        for th in list(self.luong_cho_dung):      # cho het cac luong (vd camera dang mo do) roi moi thoat
            th.wait()
        self.ghi("Thoát")
        self.file_log.close()
        super().closeEvent(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fullscreen", action="store_true", help="mo toan man hinh (Esc de thoat)")
    ap.add_argument("--ai", default="ai_delta",
                    help="ten file module AI (khong co .py), co class ModuleAI. Mac dinh ai_delta = code DELTA_AI_VISION "
                         "(thu muc cha cua pc_app); ai_gia = module gia lap")
    ap.add_argument("--model", choices=("yolo", "rfdetr"), default=None,
                    help="chi voi ai_delta: yolo (mac dinh, weights/yolo11s_seg_v7.pt) hoac "
                         "rfdetr (weights/checkpoint_best_ema.pth)")
    ap.add_argument("--bo-kiem-tra-hieu-chuan", action="store_true",
                    help="KHONG kiem tra hieu chuan tren net ve tam mica (vd net ve da xoa luc bao ve do an); "
                         "robot gap theo ban hieu chuan dang luu ma khong xac nhan")
    args = ap.parse_args()

    sys.path.insert(0, HERE)
    lop = importlib.import_module(args.ai).ModuleAI
    if args.model:
        if not hasattr(lop, "model"):
            ap.error("--model chỉ dùng với module ai_delta")
        lop.model = args.model
    ten = getattr(lop, "ten", args.ai)
    if getattr(lop, "model", None):
        ten += " – model " + lop.model
    if args.bo_kiem_tra_hieu_chuan:
        lop.kiem_tra_hieu_chuan = False
        ten += " – KHÔNG kiểm tra hiệu chuẩn"

    app = QApplication(sys.argv)
    w = MainWindow(lop, ten)
    if args.fullscreen:
        thoat_toan_man_hinh = QShortcut(QKeySequence(Qt.Key.Key_Escape), w)
        thoat_toan_man_hinh.activated.connect(w.showNormal)
        w.showFullScreen()
    else:
        w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
