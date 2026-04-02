"""
SEAT Cluster Validation Tool — Version 3 (Interface Modifiée)
=============================================================
Modifications apportées :
  - Suppression des onglets Diesel/Essence/Électrique/Hybride
  - Suppression du bouton "Charger Vidéo"
  - "Choisir Modèle" → "Choisir Type Détection" avec 2 choix seulement
  - Telltales Timeline → liste dynamique YES/NO de YOLO-15
  - Alert Messages Timeline → telltales YOLO-29 avec couleur/durée/confiance
  - Panneau droit → affiche uniquement les telltales détectés avec ✓ (rien si rien détecté)
"""

import sys
import os
import time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime
from collections import deque, Counter
from difflib import SequenceMatcher

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QFrame, QGridLayout,
    QButtonGroup, QFileDialog, QMessageBox, QSizePolicy, QScrollArea
)
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont, QColor, QPainter, QPen, QBrush, QPixmap, QImage

# ══════════════════════════════════════════════════════════════
#  ⚙️  CHEMINS DE VOS MODÈLES  — MODIFIEZ ICI SI BESOIN
# ══════════════════════════════════════════════════════════════
MODEL_PATH    = r"C:\Users\pc\Desktop\cluster_computer_vision\best_telltale_aug_final.pt"
MODEL_PATH_15 = r"C:\Users\pc\Desktop\cluster_computer_vision\best_15_telltales .pt"
ICON_FOLDER   = r"C:\Users\pc\Desktop\cluster_computer_vision\telltale_icons"

IMAGE_FOLDER  = "detected_symbols"
REPORT_FOLDER = "reports"
os.makedirs(IMAGE_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

# ══════════════════════════════════════════════════════════════
#  PARAMÈTRES DÉTECTION
# ══════════════════════════════════════════════════════════════
CONF_THRESHOLD     = 0.25
AVG_CONF_THRESHOLD = 0.5
FRAME_WIDTH        = 640
FRAME_HEIGHT       = 480
IGNORED_LABELS     = {"ACC", "ACC-2", "ACC_2", "ACC2"}
MIN_MSG_LENGTH     = 10

# Palette de couleurs pour les telltales YOLO-29
TELLTALE_COLORS = [
    "#ffc107", "#3399ff", "#9966cc", "#28a745", "#dc3545",
    "#17a2b8", "#fd7e14", "#e83e8c", "#20c997", "#6f42c1",
    "#adb5bd", "#f8f9fa", "#007bff", "#6610f2", "#00bcd4",
    "#ff5722", "#8bc34a", "#9c27b0", "#03a9f4", "#ff9800",
    "#4caf50", "#f44336", "#2196f3", "#e91e63", "#00e676",
    "#ffeb3b", "#7c4dff", "#40c4ff", "#69f0ae", "#ff6d00"
]

# ══════════════════════════════════════════════════════════════
#  THÈME SOMBRE
# ══════════════════════════════════════════════════════════════
DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #1a1a2e;
    color: #e0e0e0;
    font-family: 'Segoe UI', Arial;
    font-size: 13px;
}
QPushButton {
    background-color: #2d2d44;
    color: #e0e0e0;
    border: 1px solid #444466;
    border-radius: 5px;
    padding: 8px 14px;
}
QPushButton:hover  { background-color: #3a3a58; border-color: #6666aa; }
QPushButton:pressed{ background-color: #252540; }
QPushButton#btn_start_cam {
    background-color: #1a6b2e; border: 1px solid #28a745;
    color: white; font-weight: bold;
}
QPushButton#btn_start_cam:hover { background-color: #218838; }
QPushButton#btn_stop_cam {
    background-color: #8b1a1a; border: 1px solid #dc3545;
    color: white; font-weight: bold;
}
QPushButton#btn_stop_cam:hover { background-color: #c0392b; }
QPushButton#btn_lancer {
    background-color: #8b1a1a; border: 1px solid #dc3545;
    color: white; font-weight: bold; font-size: 14px;
}
QPushButton#btn_lancer:hover   { background-color: #c0392b; }
QPushButton#btn_lancer:disabled{ background-color: #444; border-color:#666; color:#888; }
QPushButton#btn_stop_test {
    background-color: #4a4a00; border: 1px solid #ffc107;
    color: #ffc107; font-weight: bold; font-size: 13px;
}
QPushButton#btn_stop_test:hover{ background-color: #666600; }
QPushButton#tab_btn {
    background-color: #2d2d44; border: 1px solid #444466;
    border-radius: 4px; padding: 6px 18px; color: #aaaacc;
}
QPushButton#tab_btn:checked {
    background-color: #28a745; border-color: #28a745;
    color: white; font-weight: bold;
}
QComboBox {
    background-color: #2d2d44; border: 1px solid #444466;
    border-radius: 4px; padding: 5px 8px; color: #e0e0e0;
}
QComboBox QAbstractItemView { background-color: #2d2d44; color: #e0e0e0; }
QFrame#left_panel  { background-color: #141428; border-right: 1px solid #2a2a40; }
QFrame#right_panel { background-color: #141428; border-left:  1px solid #2a2a40; }
QLabel#image_zone  {
    background-color: #0d0d1a; border: 1px solid #2a2a40;
    border-radius: 4px; color: #555577;
}
QPushButton#zone_btn {
    background-color: #252540; border: 1px solid #333355;
    border-radius: 3px; padding: 4px; font-size: 11px; color: #9999bb;
}
QPushButton#zone_btn:checked { background-color:#b8860b; border-color:#ffc107; color:white; }
QPushButton#presel_btn {
    background-color: #252540; border: 1px solid #333355;
    border-radius: 3px; padding: 4px 8px; font-size: 11px; color: #9999bb;
}
QPushButton#presel_btn:checked { background-color:#b8860b; border-color:#ffc107; color:white; }
QScrollBar:vertical { background: #1a1a2e; width: 6px; }
QScrollBar::handle:vertical { background: #444466; border-radius: 3px; }
QScrollArea { border: none; background-color: transparent; }
"""


# ══════════════════════════════════════════════════════════════
#  THREAD DE DÉTECTION
# ══════════════════════════════════════════════════════════════
class DetectionThread(QThread):
    frame_ready        = Signal(QImage, QImage)
    # Émet: { label: {"avg_conf": float, "detected": bool} }
    yolo15_update      = Signal(dict)
    # Émet: { label: {"avg_conf": float, "duration": float, "color_index": int} }
    yolo29_update      = Signal(dict)
    ocr_update         = Signal(str)
    test_finished      = Signal(str)
    error_signal       = Signal(str)

    def __init__(self):
        super().__init__()
        self._stop_flag = False

    def stop(self):
        self._stop_flag = True

    def _enhance_telltale(self, crop, size=220):
        if crop is None or crop.size == 0:
            return None
        den   = cv2.bilateralFilter(crop, 5, 40, 40)
        blur  = cv2.GaussianBlur(den, (0, 0), 1.2)
        sharp = cv2.addWeighted(den, 1.6, blur, -0.6, 0)
        return cv2.resize(sharp, (size, size))

    def _get_icon_path(self, label):
        for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
            path = os.path.join(ICON_FOLDER, f"{label}{ext}")
            if os.path.exists(path):
                return path
        return None

    def _most_common_text(self, texts):
        texts = [t for t in texts if t.strip()]
        if not texts:
            return ""
        return Counter(texts).most_common(1)[0][0]

    def _extract_text_from_paddle(self, result):
        text_parts = []
        if not result:
            return ""
        if (isinstance(result, list) and len(result) == 1
                and isinstance(result[0], list)
                and result[0]
                and isinstance(result[0][0], list)):
            maybe_lines = result[0]
        else:
            maybe_lines = result
        for line in maybe_lines:
            if not line:
                continue
            if isinstance(line, list) and len(line) >= 2:
                second = line[1]
                if isinstance(second, (list, tuple)) and len(second) >= 1:
                    text = second[0]
                else:
                    continue
                if isinstance(text, (list, tuple)) and len(text) > 0:
                    text = text[0]
                text = str(text).strip()
                if text:
                    text_parts.append(text)
        return " ".join(text_parts).strip().upper()

    def _is_valid_message(self, text):
        if len(text) < MIN_MSG_LENGTH:
            return False
        if len(text.split()) < 3:
            return False
        if sum(c.isalpha() for c in text) < 6:
            return False
        return True

    def _similarity(self, a, b):
        return SequenceMatcher(None, a, b).ratio()

    def _register_ocr_message(self, stable_text, now, ocr_detections):
        best_match, best_score = None, 0
        for existing in list(ocr_detections.keys()):
            score = (1.0 if (existing in stable_text or stable_text in existing)
                     else self._similarity(stable_text, existing))
            if score > best_score:
                best_score, best_match = score, existing
        if best_match and best_score >= 0.85:
            if len(stable_text) > len(best_match):
                ocr_detections[stable_text] = ocr_detections.pop(best_match)
                ocr_detections[stable_text]["last"] = now
            else:
                ocr_detections[best_match]["last"] = now
        else:
            if stable_text not in ocr_detections:
                ocr_detections[stable_text] = {"first": now, "last": now}
            else:
                ocr_detections[stable_text]["last"] = now

    def _run_yolo_detection(self, frame, model_used, detections_dict, bbox_color):
        results = model_used.track(frame, conf=CONF_THRESHOLD, persist=True, verbose=False)[0]
        if results.boxes is not None:
            boxes   = results.boxes.xyxy.cpu().numpy().astype(int)
            classes = results.boxes.cls.cpu().numpy().astype(int)
            confs   = results.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), cls, conf in zip(boxes, classes, confs):
                label = model_used.names[int(cls)]
                if label in IGNORED_LABELS:
                    continue
                crop      = frame[y1:y2, x1:x2]
                processed = self._enhance_telltale(crop)
                if processed is None:
                    continue
                now = time.time()
                if label not in detections_dict:
                    img_path = os.path.join(IMAGE_FOLDER, f"{label}_{int(now)}.png")
                    cv2.imwrite(img_path, processed)
                    detections_dict[label] = {
                        "first": now, "last": now,
                        "conf": [float(conf)], "image": img_path
                    }
                else:
                    detections_dict[label]["last"] = now
                    detections_dict[label]["conf"].append(float(conf))
                cv2.rectangle(frame, (x1, y1), (x2, y2), bbox_color, 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, bbox_color, 2)

    def _create_histogram(self, labels, starts, ends, path, title="Timeline (Sequential)"):
        if not labels:
            return
        data = sorted(zip(starts, labels, ends), key=lambda x: x[0])
        starts_s, labels_s, ends_s = zip(*data)
        durations = [e - s for s, e in zip(starts_s, ends_s)]
        fig, ax = plt.subplots(figsize=(14, max(6, len(labels_s) * 0.7)))
        colors = plt.cm.tab20.colors
        for i, (lbl, start, dur) in enumerate(zip(labels_s, starts_s, durations)):
            color = colors[i % len(colors)]
            ax.barh(i, dur, left=start, color=color, edgecolor='black', linewidth=0.5)
            if dur > 2:
                ax.text(start + dur / 2, i, lbl, ha='center', va='center',
                        fontsize=7, fontweight='bold', color='white')
            else:
                ax.text(start + dur + 0.3, i, lbl, ha='left', va='center',
                        fontsize=7, fontweight='bold', color='black')
        ax.set_yticks(range(len(labels_s)))
        ax.set_yticklabels(labels_s, fontsize=8)
        ax.set_xlabel("Time (s)", fontsize=10)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.xaxis.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()

    def _write_telltale_sheet(self, ws, detections_dict, hist_filename, hist_title, start_global):
        from openpyxl.drawing.image import Image as XLImage
        from openpyxl.styles import Font, PatternFill, Alignment

        headers = ["Label","First Seen","Last Seen","Duration","Avg Confidence","Start(s)","End(s)","Image"]
        ws.append(headers)
        for col in range(1, 9):
            cell = ws.cell(row=1, column=col)
            cell.font      = Font(bold=True, color="FFFFFF")
            cell.fill      = PatternFill("solid", fgColor="1F4E79")
            cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[1].height = 25
        for col, w in zip("ABCDEFGH", [30,22,22,12,16,12,12,20]):
            ws.column_dimensions[col].width = w

        tl_labels, tl_starts, tl_ends = [], [], []
        row_i = 2
        for label, data in detections_dict.items():
            avg_conf = sum(data["conf"]) / len(data["conf"])
            if avg_conf < AVG_CONF_THRESHOLD:
                continue
            first, last  = data["first"], data["last"]
            duration     = last - first
            start_s      = round(first - start_global, 2)
            end_s        = round(last  - start_global, 2)
            ws.cell(row=row_i, column=1).value = label
            ws.cell(row=row_i, column=2).value = str(datetime.fromtimestamp(first))
            ws.cell(row=row_i, column=3).value = str(datetime.fromtimestamp(last))
            ws.cell(row=row_i, column=4).value = round(duration, 2)
            ws.cell(row=row_i, column=5).value = round(avg_conf, 2)
            ws.cell(row=row_i, column=6).value = start_s
            ws.cell(row=row_i, column=7).value = end_s
            icon_path     = self._get_icon_path(label)
            img_src       = icon_path if icon_path else data["image"]
            xlimg         = XLImage(img_src)
            xlimg.width   = 120; xlimg.height = 120
            ws.row_dimensions[row_i].height = 95
            ws.add_image(xlimg, f"H{row_i}")
            if row_i % 2 == 0:
                for col in range(1, 8):
                    ws.cell(row=row_i, column=col).fill = PatternFill("solid", fgColor="D6E4F0")
            tl_labels.append(label); tl_starts.append(start_s); tl_ends.append(end_s)
            row_i += 1

        if tl_labels:
            hist_path = os.path.join(REPORT_FOLDER, hist_filename)
            self._create_histogram(tl_labels, tl_starts, tl_ends, hist_path, title=hist_title)
            xlimg       = XLImage(hist_path)
            xlimg.width = 900; xlimg.height = 450
            ws.add_image(xlimg, "J2")

    def run(self):
        try:
            from ultralytics import YOLO
            from paddleocr import PaddleOCR
            from openpyxl import Workbook

            model      = YOLO(MODEL_PATH)
            model_15   = YOLO(MODEL_PATH_15)
            ocr_engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)

            detections     = {}
            detections_15  = {}
            ocr_detections = {}
            ocr_history    = deque(maxlen=8)
            last_ocr_time  = 0
            stable_text    = ""
            start_global   = time.time()

            cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)  # ← Hikvision USB
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # (optionnel mais recommandé)

            if not cap.isOpened():
                self.error_signal.emit("❌ Caméra Hikvision non détectée")
                return

            self._stop_flag = False

            while not self._stop_flag:
                ret, frame = cap.read()
                if not ret:
                    break

                frame   = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
                display = frame.copy()

                self._run_yolo_detection(display, model,    detections,    (0, 255, 0))
                self._run_yolo_detection(display, model_15, detections_15, (0, 165, 255))

                h, w   = frame.shape[:2]
                x1_roi = int(w * 0.25); y1_roi = int(h * 0.42)
                x2_roi = int(w * 0.75); y2_roi = int(h * 0.65)
                roi    = frame[y1_roi:y2_roi, x1_roi:x2_roi]
                cv2.rectangle(display, (x1_roi, y1_roi), (x2_roi, y2_roi), (255, 0, 0), 2)

                now = time.time()
                if roi.size > 0 and now - last_ocr_time >= 0.25:
                    last_ocr_time = now
                    result        = ocr_engine.ocr(roi, cls=True)
                    detected_text = self._extract_text_from_paddle(result)
                    if detected_text:
                        ocr_history.append(detected_text)
                        stable_text = self._most_common_text(ocr_history)
                        if self._is_valid_message(stable_text):
                            self._register_ocr_message(stable_text, now, ocr_detections)

                cv2.putText(display, "Model 1 (29cl)", (10, FRAME_HEIGHT - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                cv2.putText(display, "Model 2 (15cl)", (10, FRAME_HEIGHT - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)

                orig_rgb   = cv2.cvtColor(frame,   cv2.COLOR_BGR2RGB)
                disp_rgb   = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                h2, w2, ch = orig_rgb.shape
                q_orig     = QImage(orig_rgb.data, w2, h2, ch * w2, QImage.Format_RGB888)
                q_disp     = QImage(disp_rgb.data, w2, h2, ch * w2, QImage.Format_RGB888)
                self.frame_ready.emit(q_orig.copy(), q_disp.copy())

                # ── Émettre YOLO-15 ──
                yolo15_result = {}
                for lbl, data in detections_15.items():
                    avg_c = sum(data["conf"]) / len(data["conf"])
                    yolo15_result[lbl] = {
                        "avg_conf": round(avg_c, 3),
                        "detected": avg_c >= AVG_CONF_THRESHOLD
                    }
                self.yolo15_update.emit(yolo15_result)

                # ── Émettre YOLO-29 ──
                yolo29_result = {}
                for idx, (lbl, data) in enumerate(detections.items()):
                    avg_c    = sum(data["conf"]) / len(data["conf"])
                    duration = data["last"] - data["first"]
                    yolo29_result[lbl] = {
                        "avg_conf":    round(avg_c * 100, 2),
                        "duration":    round(duration, 1),
                        "color_index": idx % len(TELLTALE_COLORS)
                    }
                self.yolo29_update.emit(yolo29_result)

                if stable_text:
                    self.ocr_update.emit(stable_text)

            cap.release()

            wb  = Workbook()
            ws1 = wb.active
            ws1.title = "Telltales Model1"
            self._write_telltale_sheet(ws1, detections, "timeline_model1.png",
                                       "Telltales Timeline - Model 1 (Sequential)", start_global)

            ws2 = wb.create_sheet("Telltales Model2 (15cls)")
            self._write_telltale_sheet(ws2, detections_15, "timeline_model2_15.png",
                                       "Telltales Timeline - Model 2 / 15 Classes (Sequential)", start_global)

            ws3 = wb.create_sheet("Alert Messages")
            from openpyxl.drawing.image import Image as XLImage
            from openpyxl.styles import Font, PatternFill, Alignment

            headers_ocr = ["Message","First Seen","Last Seen","Duration (s)","Start(s)","End(s)"]
            ws3.append(headers_ocr)
            for col in range(1, 7):
                cell = ws3.cell(row=1, column=col)
                cell.font      = Font(bold=True, color="FFFFFF")
                cell.fill      = PatternFill("solid", fgColor="1F4E79")
                cell.alignment = Alignment(horizontal="center", vertical="center")
            ws3.row_dimensions[1].height = 25
            for col, w in zip("ABCDEF", [50,22,22,15,12,12]):
                ws3.column_dimensions[col].width = w

            ocr_tl_labels, ocr_tl_starts, ocr_tl_ends = [], [], []
            row_ocr = 2
            for message, data in ocr_detections.items():
                first, last = data["first"], data["last"]
                start_s     = round(first - start_global, 2)
                end_s       = round(last  - start_global, 2)
                ws3.cell(row=row_ocr, column=1).value = message
                ws3.cell(row=row_ocr, column=2).value = str(datetime.fromtimestamp(first))
                ws3.cell(row=row_ocr, column=3).value = str(datetime.fromtimestamp(last))
                ws3.cell(row=row_ocr, column=4).value = round(last - first, 2)
                ws3.cell(row=row_ocr, column=5).value = start_s
                ws3.cell(row=row_ocr, column=6).value = end_s
                if row_ocr % 2 == 0:
                    for col in range(1, 7):
                        ws3.cell(row=row_ocr, column=col).fill = PatternFill("solid", fgColor="D6E4F0")
                ws3.row_dimensions[row_ocr].height = 20
                ocr_tl_labels.append(message)
                ocr_tl_starts.append(start_s)
                ocr_tl_ends.append(end_s)
                row_ocr += 1

            if ocr_tl_labels:
                hist_ocr_path = os.path.join(REPORT_FOLDER, "timeline_alerts.png")
                self._create_histogram(ocr_tl_labels, ocr_tl_starts, ocr_tl_ends,
                                       hist_ocr_path, title="Alert Messages Timeline (Sequential)")
                xlimg         = XLImage(hist_ocr_path)
                xlimg.width   = 900; xlimg.height = 450
                ws3.add_image(xlimg, "H2")

            report_path = os.path.join(
                REPORT_FOLDER,
                f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            )
            wb.save(report_path)
            self.test_finished.emit(report_path)

        except Exception as e:
            import traceback
            self.error_signal.emit(f"{str(e)}\n\n{traceback.format_exc()}")


# ══════════════════════════════════════════════════════════════
#  FENÊTRE PRINCIPALE
# ══════════════════════════════════════════════════════════════
class SEATClusterTool(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SEAT Cluster Validation Tool")
        self.setMinimumSize(1200, 680)
        self.resize(1280, 720)
        self.setStyleSheet(DARK_STYLESHEET)

        self.detection_thread = None

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        main_layout.addWidget(self._build_left_panel(),   stretch=0)
        main_layout.addWidget(self._build_center_panel(), stretch=1)
        main_layout.addWidget(self._build_right_panel(),  stretch=0)

    # ══════════════════════════════════════════
    #  PANNEAU GAUCHE
    # ══════════════════════════════════════════
    def _build_left_panel(self):
        panel = QFrame()
        panel.setObjectName("left_panel")
        panel.setFixedWidth(205)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 12, 10, 12)
        layout.setSpacing(8)

        # ── Charger Image seulement (Charger Vidéo supprimé) ──
        self.btn_image = QPushButton("Charger Image")
        self.btn_image.setFixedHeight(36)
        self.btn_image.clicked.connect(self._charger_image)
        layout.addWidget(self.btn_image)

        self.btn_start = QPushButton("Démarrer Caméra")
        self.btn_start.setObjectName("btn_start_cam")
        self.btn_start.setFixedHeight(36)
        self.btn_start.clicked.connect(self._demarrer_camera_seule)
        layout.addWidget(self.btn_start)

        self.btn_stop_cam = QPushButton("Arrêter Caméra")
        self.btn_stop_cam.setObjectName("btn_stop_cam")
        self.btn_stop_cam.setFixedHeight(36)
        self.btn_stop_cam.clicked.connect(self._arreter_detection)
        layout.addWidget(self.btn_stop_cam)

        layout.addSpacing(6)
        self._add_sep(layout)

        # ── CHOISIR TYPE DÉTECTION (2 choix seulement) ──
        lbl = QLabel("CHOISIR TYPE DÉTECTION :")
        lbl.setStyleSheet("color:#9999cc; font-size:11px; font-weight:bold;")
        layout.addWidget(lbl)

        self.combo = QComboBox()
        self.combo.addItems(["Telltales", "Messages d'Alerte", "Test Global"])
        layout.addWidget(self.combo)

        layout.addSpacing(6)
        self._add_sep(layout)

        lbl2 = QLabel("◆  ZONE À TESTER")
        lbl2.setStyleSheet("color:#ffc107; font-size:12px; font-weight:bold;")
        layout.addWidget(lbl2)

        grid = QGridLayout()
        grid.setSpacing(4)
        zones = [["3GHaut G.", "3GHaut C.", "3GHaut D."],
                 ["BGMil. G.", "CCCentre",  "BGMil. D."],
                 ["BGBas G.",  "BGBas C.",  "BGBas D."]]
        zg = QButtonGroup(self); zg.setExclusive(True)
        for r, row in enumerate(zones):
            for c, name in enumerate(row):
                b = QPushButton(name)
                b.setObjectName("zone_btn")
                b.setCheckable(True)
                b.setFixedHeight(26)
                if name == "CCCentre":
                    b.setChecked(True)
                    b.setStyleSheet("background-color:#b8860b;border:1px solid #ffc107;color:white;border-radius:3px;")
                zg.addButton(b)
                grid.addWidget(b, r, c)
        layout.addLayout(grid)

        lbl_zone = QLabel("● Zone : Centre")
        lbl_zone.setStyleSheet(
            "background-color:#252550;border:1px solid #6666aa;"
            "border-radius:4px;padding:5px 8px;color:#9999ff;"
        )
        layout.addWidget(lbl_zone)

        layout.addSpacing(4)
        lbl3 = QLabel("PRÉSÉLECTIONS RAPIDES :")
        lbl3.setStyleSheet("color:#9999cc; font-size:11px; font-weight:bold;")
        layout.addWidget(lbl3)

        pg = QGridLayout(); pg.setSpacing(4)
        for i, p in enumerate(["Jauge G.", "Centre", "Jauge D.", "Zone OCR", "Telltales", "Tout"]):
            b = QPushButton(p); b.setObjectName("presel_btn")
            b.setCheckable(True); b.setFixedHeight(26)
            if p == "Centre": b.setChecked(True)
            pg.addWidget(b, i // 3, i % 3)
        layout.addLayout(pg)

        layout.addStretch()
        self._add_sep(layout)

        self.btn_lancer = QPushButton("Lancer Test")
        self.btn_lancer.setObjectName("btn_lancer")
        self.btn_lancer.setFixedHeight(42)
        self.btn_lancer.setFont(QFont("Segoe UI", 13, QFont.Bold))
        self.btn_lancer.clicked.connect(self._on_lancer_test)
        layout.addWidget(self.btn_lancer)

        self.btn_stop_test = QPushButton("⏹ Arrêter et Sauvegarder")
        self.btn_stop_test.setObjectName("btn_stop_test")
        self.btn_stop_test.setFixedHeight(36)
        self.btn_stop_test.setVisible(False)
        self.btn_stop_test.clicked.connect(self._arreter_detection)
        layout.addWidget(self.btn_stop_test)

        return panel

    # ══════════════════════════════════════════
    #  PANNEAU CENTRAL
    # ══════════════════════════════════════════
    def _build_center_panel(self):
        panel = QFrame()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)

        # ── Zones images ──
        img_layout = QHBoxLayout(); img_layout.setSpacing(10)
        for attr, title in [("img_orig", "Image Originale"), ("img_detect", "Détection des Telltales")]:
            col = QVBoxLayout()
            lbl = QLabel(title)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("color:#9999cc; font-size:12px;")
            col.addWidget(lbl)
            img = QLabel()
            img.setObjectName("image_zone")
            img.setMinimumHeight(200)
            img.setAlignment(Qt.AlignCenter)
            img.setText("[ Aucune image chargée ]")
            setattr(self, attr, img)
            col.addWidget(img)
            img_layout.addLayout(col)
        layout.addLayout(img_layout)

        # ── Panneaux résultats (remplaçant les timelines) ──
        tl_layout = QHBoxLayout(); tl_layout.setSpacing(10)
        tl_layout.addWidget(self._build_yolo15_panel())
        tl_layout.addWidget(self._build_yolo29_panel())
        layout.addLayout(tl_layout)

        return panel

    # ──────────────────────────────────────────────────────────
    #  PANNEAU YOLO-15 : liste YES / NO  (remplace Telltales Timeline)
    # ──────────────────────────────────────────────────────────
    def _build_yolo15_panel(self):
        frame = QFrame()
        frame.setStyleSheet("background-color:#141428;border:1px solid #2a2a40;border-radius:6px;")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 10); layout.setSpacing(6)

        # Titre
        title = QLabel("Telltales YES / NO")
        title.setStyleSheet(
            "font-size:13px;font-weight:bold;color:#e0e0e0;border:none;"
            "border-bottom:1px solid #2a2a40;padding-bottom:6px;"
        )
        layout.addWidget(title)

        sub = QLabel("YOLO-15 classes — résultats en temps réel")
        sub.setStyleSheet("color:#777799;font-size:10px;border:none;")
        layout.addWidget(sub)

        # En-tête colonnes
        hdr = QHBoxLayout()
        h1  = QLabel("Telltale détecté"); h1.setStyleSheet("color:#9999cc;font-size:10px;font-weight:bold;border:none;")
        h2  = QLabel("Résultat");          h2.setStyleSheet("color:#9999cc;font-size:10px;font-weight:bold;border:none;")
        h2.setAlignment(Qt.AlignRight)
        hdr.addWidget(h1); hdr.addStretch(); hdr.addWidget(h2)
        layout.addLayout(hdr)
        self._add_sep(layout)

        # Zone scrollable pour les lignes YES/NO
        self.yolo15_scroll_content = QWidget()
        self.yolo15_scroll_content.setStyleSheet("background:transparent;")
        self.yolo15_rows_layout = QVBoxLayout(self.yolo15_scroll_content)
        self.yolo15_rows_layout.setContentsMargins(0,0,0,0)
        self.yolo15_rows_layout.setSpacing(3)
        self.yolo15_rows_layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(self.yolo15_scroll_content)
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(160)
        layout.addWidget(scroll)

        # Message "en attente"
        self.yolo15_empty_lbl = QLabel("⏳  En attente de détection...")
        self.yolo15_empty_lbl.setStyleSheet("color:#555577;font-size:11px;border:none;padding:10px 0;")
        self.yolo15_empty_lbl.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.yolo15_empty_lbl)

        # Dictionnaire pour garder les références des lignes
        self._yolo15_row_widgets = {}

        layout.addStretch()
        return frame

    # ──────────────────────────────────────────────────────────
    #  PANNEAU YOLO-29 : telltales avec couleur/durée/confiance
    #  (remplace Alert Messages Timeline)
    # ──────────────────────────────────────────────────────────
    def _build_yolo29_panel(self):
        frame = QFrame()
        frame.setStyleSheet("background-color:#141428;border:1px solid #2a2a40;border-radius:6px;")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 10); layout.setSpacing(6)

        # Titre
        title = QLabel("Telltales Détectés")
        title.setStyleSheet(
            "font-size:13px;font-weight:bold;color:#e0e0e0;border:none;"
            "border-bottom:1px solid #2a2a40;padding-bottom:6px;"
        )
        layout.addWidget(title)

        sub = QLabel("YOLO-29 classes — couleur · durée · confiance")
        sub.setStyleSheet("color:#777799;font-size:10px;border:none;")
        layout.addWidget(sub)

        # En-tête colonnes
        hdr = QHBoxLayout()
        for txt, w in [("●", 18), ("Telltale", 0), ("Durée", 55), ("Conf.", 45)]:
            h = QLabel(txt)
            h.setStyleSheet("color:#9999cc;font-size:10px;font-weight:bold;border:none;")
            if w:
                h.setFixedWidth(w)
            hdr.addWidget(h)
            if w == 0:
                hdr.addStretch()
        layout.addLayout(hdr)
        self._add_sep(layout)

        # Zone scrollable
        self.yolo29_scroll_content = QWidget()
        self.yolo29_scroll_content.setStyleSheet("background:transparent;")
        self.yolo29_rows_layout = QVBoxLayout(self.yolo29_scroll_content)
        self.yolo29_rows_layout.setContentsMargins(0,0,0,0)
        self.yolo29_rows_layout.setSpacing(3)
        self.yolo29_rows_layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(self.yolo29_scroll_content)
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(160)
        layout.addWidget(scroll)

        # Message "en attente"
        self.yolo29_empty_lbl = QLabel("⏳  En attente de détection...")
        self.yolo29_empty_lbl.setStyleSheet("color:#555577;font-size:11px;border:none;padding:10px 0;")
        self.yolo29_empty_lbl.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.yolo29_empty_lbl)

        self._yolo29_row_widgets = {}

        layout.addStretch()
        return frame

    # ══════════════════════════════════════════
    #  PANNEAU DROIT (modifié : affiche uniquement les telltales détectés)
    # ══════════════════════════════════════════
    def _build_right_panel(self):
        panel = QFrame()
        panel.setObjectName("right_panel")
        panel.setFixedWidth(240)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12); layout.setSpacing(10)

        lbl_title = QLabel("Résultats Détection")
        lbl_title.setStyleSheet("font-size:14px;font-weight:bold;color:#e0e0e0;")
        layout.addWidget(lbl_title)

        h = QHBoxLayout()
        h.addWidget(self._slbl("Telltales Détectés :"))
        yn = QLabel("✓"); yn.setStyleSheet("color:#9999cc;font-size:10px;")
        yn.setAlignment(Qt.AlignRight)
        h.addWidget(yn); layout.addLayout(h)

        # Zone scrollable pour les telltales détectés (dynamique)
        self.right_scroll_content = QWidget()
        self.right_scroll_content.setStyleSheet("background:transparent;")
        self.right_rows_layout = QVBoxLayout(self.right_scroll_content)
        self.right_rows_layout.setContentsMargins(0,0,0,0)
        self.right_rows_layout.setSpacing(4)
        self.right_rows_layout.addStretch()

        scroll_right = QScrollArea()
        scroll_right.setWidget(self.right_scroll_content)
        scroll_right.setWidgetResizable(True)
        scroll_right.setMaximumHeight(160)
        layout.addWidget(scroll_right)

        # Message "aucun détecté"
        self.right_empty_lbl = QLabel("Aucun telltale détecté")
        self.right_empty_lbl.setStyleSheet(
            "color:#555577;font-size:11px;border:none;"
            "padding:10px 0;font-style:italic;"
        )
        self.right_empty_lbl.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.right_empty_lbl)

        self._right_row_widgets = {}

        self._add_sep(layout)
        layout.addWidget(self._slbl("OCR MESSAGE :"))

        self.ocr_label = QLabel("—")
        self.ocr_label.setStyleSheet(
            "background-color:#f0f0f5;color:#1a1a2e;border-radius:4px;"
            "padding:8px 10px;font-weight:bold;font-size:13px;"
        )
        self.ocr_label.setWordWrap(True)
        layout.addWidget(self.ocr_label)

        self._add_sep(layout)
        layout.addWidget(self._slbl("STATUT GLOBAL :"))

        self.status_frame = QFrame()
        self.status_frame.setStyleSheet("background-color:#252540;border:2px solid #444466;border-radius:8px;padding:4px;")
        sf = QVBoxLayout(self.status_frame); sf.setContentsMargins(6,6,6,6); sf.setSpacing(2)
        self.lbl_statut_top = QLabel("STATUT")
        self.lbl_statut_top.setAlignment(Qt.AlignCenter)
        self.lbl_statut_top.setStyleSheet("color:#9999cc;font-size:11px;font-weight:bold;letter-spacing:2px;border:none;")
        self.lbl_statut_val = QLabel("EN ATTENTE")
        self.lbl_statut_val.setAlignment(Qt.AlignCenter)
        self.lbl_statut_val.setStyleSheet("color:#aaaaaa;font-size:18px;font-weight:bold;letter-spacing:2px;border:none;")
        sf.addWidget(self.lbl_statut_top); sf.addWidget(self.lbl_statut_val)
        layout.addWidget(self.status_frame)

        layout.addStretch()
        return panel

    # ══════════════════════════════════════════
    #  SLOTS : mise à jour YOLO-15
    # ══════════════════════════════════════════
    def _on_yolo15_update(self, results: dict):
        """
        Met à jour le panneau gauche central YOLO-15 (YES/NO).
        N'affiche que les telltales qui ont avg_conf >= seuil.
        """
        detected = {lbl: d for lbl, d in results.items() if d["detected"]}

        if not detected:
            self.yolo15_empty_lbl.setVisible(True)
            # Vider les lignes existantes
            for lbl in list(self._yolo15_row_widgets.keys()):
                w = self._yolo15_row_widgets.pop(lbl)
                self.yolo15_rows_layout.removeWidget(w)
                w.deleteLater()
            return

        self.yolo15_empty_lbl.setVisible(False)

        # Ajouter les nouvelles lignes
        for lbl, data in detected.items():
            if lbl not in self._yolo15_row_widgets:
                row_widget = self._make_yolo15_row(lbl, data["detected"])
                # Insérer avant le stretch
                count = self.yolo15_rows_layout.count()
                self.yolo15_rows_layout.insertWidget(count - 1, row_widget)
                self._yolo15_row_widgets[lbl] = row_widget
            else:
                # Mettre à jour le badge
                row_w = self._yolo15_row_widgets[lbl]
                badge = row_w.findChild(QLabel, "badge_y15")
                if badge:
                    self._style_badge_yes(badge)

        # Mettre à jour statut
        nb_yes = len(detected)
        total  = len(results)
        if nb_yes == 0:
            self._maj_statut("OK", "#33ff77", "#0a3a1a", "#28a745")
        elif nb_yes <= max(total // 2, 1):
            self._maj_statut("WARNING", "#ffcc00", "#4a3a00", "#ffc107")
        else:
            self._maj_statut("CRITICAL", "#ff3333", "#5a0a0a", "#dc3545")

    def _make_yolo15_row(self, label: str, detected: bool) -> QWidget:
        """Crée une ligne (widget) pour un telltale YOLO-15."""
        row_w = QWidget()
        row_w.setStyleSheet(
            "background-color:#1e1e38;border-radius:4px;"
            "border:1px solid #2a2a46;"
        )
        row_l = QHBoxLayout(row_w)
        row_l.setContentsMargins(8, 4, 8, 4); row_l.setSpacing(6)

        icon = QLabel("◉")
        icon.setStyleSheet("color:#28a745;font-size:12px;border:none;")
        icon.setFixedWidth(16)
        row_l.addWidget(icon)

        name_lbl = QLabel(label)
        name_lbl.setStyleSheet("color:#ddddff;font-size:11px;font-weight:bold;border:none;")
        row_l.addWidget(name_lbl)
        row_l.addStretch()

        badge = QLabel("YES")
        badge.setObjectName("badge_y15")
        self._style_badge_yes(badge)
        row_l.addWidget(badge)

        return row_w

    def _style_badge_yes(self, badge: QLabel):
        badge.setText("YES")
        badge.setStyleSheet(
            "background-color:#28a745;color:white;border-radius:3px;"
            "padding:2px 8px;font-size:10px;font-weight:bold;border:none;"
        )

    # ══════════════════════════════════════════
    #  SLOTS : mise à jour YOLO-29
    # ══════════════════════════════════════════
    def _on_yolo29_update(self, data: dict):
        """
        Met à jour le panneau YOLO-29 :
        couleur ● | nom telltale | durée | avg conf
        """
        if not data:
            self.yolo29_empty_lbl.setVisible(True)
            for lbl in list(self._yolo29_row_widgets.keys()):
                w = self._yolo29_row_widgets.pop(lbl)
                self.yolo29_rows_layout.removeWidget(w)
                w.deleteLater()
            return

        self.yolo29_empty_lbl.setVisible(False)

        for lbl, info in data.items():
            color = TELLTALE_COLORS[info["color_index"]]
            dur   = info["duration"]
            conf  = info["avg_conf"]

            if lbl not in self._yolo29_row_widgets:
                row_widget = self._make_yolo29_row(lbl, color, dur, conf)
                count = self.yolo29_rows_layout.count()
                self.yolo29_rows_layout.insertWidget(count - 1, row_widget)
                self._yolo29_row_widgets[lbl] = row_widget
            else:
                # Mettre à jour durée et confiance
                row_w = self._yolo29_row_widgets[lbl]
                dur_lbl  = row_w.findChild(QLabel, f"dur_{lbl}")
                conf_lbl = row_w.findChild(QLabel, f"conf_{lbl}")
                if dur_lbl:
                    dur_lbl.setText(f"{dur:.1f}s")
                if conf_lbl:
                    conf_lbl.setText(f"{conf:.1f}%")

        # Mettre à jour aussi le panneau droit
        self._update_right_panel(data)

    def _make_yolo29_row(self, label: str, color: str, duration: float, conf: float) -> QWidget:
        """Crée une ligne pour un telltale YOLO-29."""
        row_w = QWidget()
        row_w.setStyleSheet(
            "background-color:#1e1e38;border-radius:4px;"
            "border:1px solid #2a2a46;"
        )
        row_l = QHBoxLayout(row_w)
        row_l.setContentsMargins(8, 4, 8, 4); row_l.setSpacing(6)

        # Carré couleur
        dot = QLabel("■")
        dot.setStyleSheet(f"color:{color};font-size:14px;border:none;")
        dot.setFixedWidth(18)
        row_l.addWidget(dot)

        # Nom du telltale
        name_lbl = QLabel(label)
        name_lbl.setStyleSheet("color:#ddddff;font-size:11px;font-weight:bold;border:none;")
        row_l.addWidget(name_lbl)
        row_l.addStretch()

        # Durée
        dur_lbl = QLabel(f"{duration:.1f}s")
        dur_lbl.setObjectName(f"dur_{label}")
        dur_lbl.setFixedWidth(42)
        dur_lbl.setAlignment(Qt.AlignRight)
        dur_lbl.setStyleSheet("color:#aaaacc;font-size:10px;border:none;")
        row_l.addWidget(dur_lbl)

        # Confiance
        conf_lbl = QLabel(f"{conf:.1f}%")
        conf_lbl.setObjectName(f"conf_{label}")
        conf_lbl.setFixedWidth(42)
        conf_lbl.setAlignment(Qt.AlignRight)
        conf_lbl.setStyleSheet(f"color:{color};font-size:10px;font-weight:bold;border:none;")
        row_l.addWidget(conf_lbl)

        return row_w

    # ══════════════════════════════════════════
    #  PANNEAU DROIT : telltales avec ✓
    # ══════════════════════════════════════════
    def _update_right_panel(self, data: dict):
        """
        Met à jour le panneau droit :
        affiche uniquement les telltales détectés avec ✓ devant.
        Si rien détecté → affiche "Aucun telltale détecté".
        """
        if not data:
            self.right_empty_lbl.setVisible(True)
            for lbl in list(self._right_row_widgets.keys()):
                w = self._right_row_widgets.pop(lbl)
                self.right_rows_layout.removeWidget(w)
                w.deleteLater()
            return

        self.right_empty_lbl.setVisible(False)

        for lbl, info in data.items():
            color = TELLTALE_COLORS[info["color_index"]]
            if lbl not in self._right_row_widgets:
                row_widget = self._make_right_row(lbl, color)
                count = self.right_rows_layout.count()
                self.right_rows_layout.insertWidget(count - 1, row_widget)
                self._right_row_widgets[lbl] = row_widget

    def _make_right_row(self, label: str, color: str) -> QWidget:
        """Crée une ligne dans le panneau droit."""
        row_w = QWidget()
        row_w.setStyleSheet("background-color:#1e1e38;border-radius:4px;border:1px solid #2a2a46;")
        row_l = QHBoxLayout(row_w)
        row_l.setContentsMargins(8, 4, 8, 4); row_l.setSpacing(6)

        dot = QLabel("●")
        dot.setStyleSheet(f"color:{color};font-size:13px;border:none;")
        dot.setFixedWidth(16)
        row_l.addWidget(dot)

        name_lbl = QLabel(label)
        name_lbl.setStyleSheet("color:#ccccee;font-size:11px;border:none;")
        row_l.addWidget(name_lbl)
        row_l.addStretch()

        check = QLabel("✓")
        check.setStyleSheet(
            "background-color:#28a745;color:white;border-radius:3px;"
            "padding:2px 6px;font-size:11px;font-weight:bold;border:none;"
        )
        row_l.addWidget(check)

        return row_w

    # ══════════════════════════════════════════
    #  GESTION DU TEST
    # ══════════════════════════════════════════
    def _on_lancer_test(self):
        if self.detection_thread and self.detection_thread.isRunning():
            QMessageBox.information(self, "Déjà en cours", "Le test est déjà en cours d'exécution.")
            return

        self.btn_lancer.setEnabled(False)
        self.btn_lancer.setText("Test en cours...")
        self.btn_stop_test.setVisible(True)
        self._maj_statut("EN COURS", "#ffc107", "#4a3a00", "#ffc107")

        self.detection_thread = DetectionThread()
        self.detection_thread.frame_ready.connect(self._on_frame_ready)
        self.detection_thread.yolo15_update.connect(self._on_yolo15_update)
        self.detection_thread.yolo29_update.connect(self._on_yolo29_update)
        self.detection_thread.ocr_update.connect(self._on_ocr_update)
        self.detection_thread.test_finished.connect(self._on_test_finished)
        self.detection_thread.error_signal.connect(self._on_error)
        self.detection_thread.start()

    def _demarrer_camera_seule(self):
        self._on_lancer_test()

    def _arreter_detection(self):
        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.stop()
            self.btn_stop_test.setVisible(False)
            self.btn_lancer.setText("Sauvegarde...")

    def _on_frame_ready(self, q_orig: QImage, q_disp: QImage):
        self._show_qimage(self.img_orig,   q_orig)
        self._show_qimage(self.img_detect, q_disp)

    def _on_ocr_update(self, text: str):
        self.ocr_label.setText(text)

    def _on_test_finished(self, report_path: str):
        self.btn_lancer.setEnabled(True)
        self.btn_lancer.setText("Lancer Test")
        self.btn_stop_test.setVisible(False)
        QMessageBox.information(self, "✅ Test terminé", f"Rapport Excel généré :\n{report_path}")

    def _on_error(self, msg: str):
        self.btn_lancer.setEnabled(True)
        self.btn_lancer.setText("Lancer Test")
        self.btn_stop_test.setVisible(False)
        QMessageBox.critical(self, "❌ Erreur", msg)

    # ══════════════════════════════════════════
    #  UTILITAIRES
    # ══════════════════════════════════════════
    def _charger_image(self):
        chemin, _ = QFileDialog.getOpenFileName(
            self, "Choisir une image", "", "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if chemin:
            pixmap = QPixmap(chemin)
            self._show_pixmap(self.img_orig, pixmap)

    def _show_qimage(self, label: QLabel, qimg: QImage):
        pixmap = QPixmap.fromImage(qimg)
        self._show_pixmap(label, pixmap)

    def _show_pixmap(self, label: QLabel, pixmap: QPixmap):
        scaled = pixmap.scaled(label.width(), label.height(),
                               Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(scaled)

    def _maj_statut(self, text, text_color, bg_color, border_color):
        self.status_frame.setStyleSheet(
            f"background-color:{bg_color};border:2px solid {border_color};border-radius:8px;padding:4px;"
        )
        self.lbl_statut_val.setText(text)
        self.lbl_statut_val.setStyleSheet(
            f"color:{text_color};font-size:20px;font-weight:bold;letter-spacing:3px;border:none;"
        )

    def _slbl(self, text):
        l = QLabel(text)
        l.setStyleSheet("color:#9999cc;font-size:10px;font-weight:bold;letter-spacing:1px;")
        return l

    def _add_sep(self, layout):
        sep = QFrame(); sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color:#2a2a40;background-color:#2a2a40;border:none;max-height:1px;")
        layout.addWidget(sep)

    def closeEvent(self, event):
        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.stop()
            self.detection_thread.wait(3000)
        event.accept()


# ══════════════════════════════════════════════════════════════
#  LANCEMENT
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = SEATClusterTool()
    win.show()
    sys.exit(app.exec())