# -*- coding: utf-8 -*-
"""Module AI GIA de thu giao dien khi chua co code YOLO.

Giao dien chi can 1 class ModuleAI co 3 ham:
    xu_ly()     -> (anh, chuoi)   xu ly 1 khung anh
                   anh  : anh BGR (numpy) da ve hop nhan dien -> hien len giao dien
                   chuoi: "TRON 12.5 -30.0\nVUONG -40.0 25.5" ... hoac "" neu khong gui gi
    lenh(ten)   ten = "HOME" / "START" / "STOP" (giao dien goi khi bam nut)
    dong()      giai phong camera

Ban gia nay:
  - mo camera that neu co (cam_index), khong co thi tu ve anh nen xam;
  - ve 3 vat gia TRON / VUONG / TAMGIAC len anh;
  - sau START: cu 3 s xuat 1 lo chuoi; STOP: ngung xuat; HOME: ngung xuat + doi vi tri vat.
"""
import random
import time

import cv2
import numpy as np

W, H = 640, 480
MM_MOI_PIXEL = 0.25          # gia: doi pixel -> mm quanh tam anh (code that dung ma tran H)
CHU_KY_XUAT = 3.0            # s, khoang cach giua 2 lo chuoi khi dang START
MAU = {"TRON": (0, 200, 0), "VUONG": (255, 160, 0), "TAMGIAC": (0, 0, 230)}


class ModuleAI:
    ten = "AI giả lập (ai_gia.py)"

    def __init__(self, cam_index=0):
        self.cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
        self.dang_chay = False       # True sau START
        self.t_xuat = 0.0
        self.vat = []
        self._sinh_vat()

    # ---------------- 3 ham giao dien goi ----------------
    def xu_ly(self):
        anh = self._chup()
        for loai, u, v in self.vat:
            self._ve(anh, loai, u, v)
        trang_thai = "DANG CHAY" if self.dang_chay else "CHO START"
        cv2.putText(anh, "AI GIA - " + trang_thai, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        chuoi = ""
        if self.dang_chay and time.monotonic() - self.t_xuat >= CHU_KY_XUAT:
            self.t_xuat = time.monotonic()
            dong = []
            for loai, u, v in self.vat:
                x = (u - W / 2) * MM_MOI_PIXEL
                y = (H / 2 - v) * MM_MOI_PIXEL
                dong.append("%s %.1f %.1f" % (loai, x, y))
            chuoi = "\n".join(dong)
            self._sinh_vat()             # lo sau vat o cho khac
        time.sleep(0.05)                 # ~20 khung/s, giong YOLO chay CPU
        return anh, chuoi

    def lenh(self, ten):
        if ten == "START":
            self.dang_chay = True
            self.t_xuat = 0.0            # xuat lo dau ngay
        elif ten == "STOP":
            self.dang_chay = False
        elif ten == "HOME":
            self.dang_chay = False
            self._sinh_vat()

    def dong(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    # ---------------- noi bo ----------------
    def _chup(self):
        if self.cap is not None:
            ok, anh = self.cap.read()
            if ok:
                return cv2.resize(anh, (W, H))
        anh = np.full((H, W, 3), 60, np.uint8)
        cv2.rectangle(anh, (120, 40), (520, 440), (0, 200, 255), 1)   # vung gap gia
        return anh

    def _sinh_vat(self):
        # moi vat 1 dai ngang rieng de khong de len nhau
        self.vat = [(loai, random.randint(160 + 110 * i, 260 + 110 * i), random.randint(90, 390))
                    for i, loai in enumerate(("TRON", "VUONG", "TAMGIAC"))]

    @staticmethod
    def _ve(anh, loai, u, v):
        c, r = MAU[loai], 28
        if loai == "TRON":
            cv2.circle(anh, (u, v), r - 6, c, -1)
        elif loai == "VUONG":
            cv2.rectangle(anh, (u - r + 6, v - r + 6), (u + r - 6, v + r - 6), c, -1)
        else:
            pts = np.array([[u, v - r + 4], [u - r + 4, v + r - 6], [u + r - 4, v + r - 6]], np.int32)
            cv2.fillPoly(anh, [pts], c)
        cv2.rectangle(anh, (u - r, v - r), (u + r, v + r), c, 2)
        cv2.putText(anh, loai, (u - r, v - r - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)


if __name__ == "__main__":
    # chay rieng de xem module: python ai_gia.py  (q de thoat, s = START, x = STOP, h = HOME)
    ai = ModuleAI()
    while True:
        anh, chuoi = ai.xu_ly()
        if chuoi:
            print(chuoi)
        cv2.imshow("ai_gia", anh)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        ai.lenh({ord("s"): "START", ord("x"): "STOP", ord("h"): "HOME"}.get(k, ""))
    ai.dong()
