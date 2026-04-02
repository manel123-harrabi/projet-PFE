"""
SEAT Cluster Validation Tool — Version FINALE
==============================================
Ce fichier contient TOUT :
  - L'interface graphique PySide6
  - Votre logique YOLO + OCR intégrée directement
  - La caméra en direct dans l'interface
  - Les résultats (YES/NO, OCR, barres %) mis à jour en live
  - La génération du rapport Excel à la fin

COMMENT LANCER :
  1. Placez ce fichier dans le même dossier que vos modèles
     OU vérifiez que MODEL_PATH et MODEL_PATH_15 sont corrects
  2. Dans le terminal PyCharm :
       pip install PySide6 opencv-python ultralytics paddleocr openpyxl matplotlib
  3. Clic droit → Run
"""

import sys
import os
import time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")          # Pas de fenêtre matplotlib séparée
import matplotlib.pyplot as plt
from datetime import datetime
from collections import deque, Counter
from difflib import SequenceMatcher

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QFrame, QGridLayout,
    QButtonGroup, QFileDialog, QMessageBox, QSizePolicy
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
"""


# ══════════════════════════════════════════════════════════════
#  WIDGET : Barre de progression colorée
# ══════════════════════════════════════════════════════════════
class ColorBar(QWidget):
    def __init__(self, label="", percentage=0.0, color="#ffc107", parent=None):
        super().__init__(parent)
        self.label      = label
        self.percentage = percentage
        self.color      = color
        self.setFixedHeight(22)

    def set_value(self, pct, color=None):
        self.percentage = max(0.0, min(100.0, pct))
        if color:
            self.color = color
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor("#1a1a2e")))
        p.drawRect(0, 0, w, 22)
        bw = max(int(w * self.percentage / 100), 0)
        if bw > 0:
            p.setBrush(QBrush(QColor(self.color)))
            p.drawRoundedRect(0, 3, bw, 16, 3, 3)
        p.setFont(QFont("Segoe UI", 9, QFont.Bold))
        txt = f"{self.percentage:.1f}%"
        if bw > 50:
            p.setPen(QPen(QColor("white")))
            p.drawText(4, 3, bw - 8, 16, Qt.AlignVCenter, txt)
        else:
            p.setPen(QPen(QColor("#aaaacc")))
            p.drawText(bw + 4, 3, w - bw - 4, 16, Qt.AlignVCenter, txt)


# ══════════════════════════════════════════════════════════════
#  THREAD DE DÉTECTION  (toute votre logique YOLO + OCR ici)
# ══════════════════════════════════════════════════════════════
class DetectionThread(QThread):
    """
    Tourne en arrière-plan :
      - Lit la webcam
      - Lance YOLO modèle 1 + modèle 2
      - Lance OCR PaddleOCR
      - Émet des signaux pour mettre à jour l'interface en temps réel
      - À la fin (touche Q ou bouton Stop), génère le rapport Excel
    """

    # Signaux vers l'interface
    frame_ready        = Signal(QImage, QImage)   # (frame originale, frame avec bboxes)
    detection_update   = Signal(dict)             # résultats telltales {label: avg_conf}
    ocr_update         = Signal(str)              # dernier message OCR stable
    yolo29_update      = Signal(dict)             # {label: avg_conf} pour barres %
    test_finished      = Signal(str)              # chemin du rapport Excel
    error_signal       = Signal(str)

    def __init__(self):
        super().__init__()
        self._running   = False
        self._stop_flag = False

    def stop(self):
        self._stop_flag = True

    # ── Fonctions internes (votre code original) ──────────────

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
        for i, (start, end) in enumerate(zip(starts_s, ends_s)):
            ax.text(start, i + 0.38, f"{start:.1f}s", fontsize=6, color='gray')
            ax.text(end,   i + 0.38, f"{end:.1f}s",   fontsize=6, color='gray')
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

    # ── Boucle principale ─────────────────────────────────────
    def run(self):
        try:
            # Imports lourds dans le thread pour ne pas ralentir le démarrage
            from ultralytics import YOLO
            from paddleocr import PaddleOCR
            from openpyxl import Workbook

            # Chargement des modèles
            model    = YOLO(MODEL_PATH)
            model_15 = YOLO(MODEL_PATH_15)
            ocr_engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)

            # Variables de détection
            detections    = {}
            detections_15 = {}
            ocr_detections = {}
            ocr_history    = deque(maxlen=8)
            last_ocr_time  = 0
            stable_text    = ""
            start_global   = time.time()

            # Ouverture caméra
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

            if not cap.isOpened():
                self.error_signal.emit("❌ Webcam non détectée")
                return

            self._running   = True
            self._stop_flag = False

            while not self._stop_flag:
                ret, frame = cap.read()
                if not ret:
                    break

                frame   = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
                display = frame.copy()

                # Modèle 1 — bbox verte
                self._run_yolo_detection(display, model,    detections,    (0, 255, 0))
                # Modèle 2 — bbox orange
                self._run_yolo_detection(display, model_15, detections_15, (0, 165, 255))

                # OCR
                h, w   = frame.shape[:2]
                x1_roi = int(w * 0.25); y1_roi = int(h * 0.42)
                x2_roi = int(w * 0.75); y2_roi = int(h * 0.65)
                roi    = frame[y1_roi:y2_roi, x1_roi:x2_roi]
                cv2.rectangle(display, (x1_roi, y1_roi), (x2_roi, y2_roi), (255, 0, 0), 2)

                now = time.time()
                if roi.size > 0 and now - last_ocr_time >= 0.25:
                    last_ocr_time   = now
                    result          = ocr_engine.ocr(roi, cls=True)
                    detected_text   = self._extract_text_from_paddle(result)
                    if detected_text:
                        ocr_history.append(detected_text)
                        stable_text = self._most_common_text(ocr_history)
                        if self._is_valid_message(stable_text):
                            self._register_ocr_message(stable_text, now, ocr_detections)

                # Légende
                cv2.putText(display, "Model 1 (29cl)",     (10, FRAME_HEIGHT - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                cv2.putText(display, "Model 2 (15cl)",     (10, FRAME_HEIGHT - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)

                # ── Émettre les images vers l'interface ──
                orig_rgb    = cv2.cvtColor(frame,   cv2.COLOR_BGR2RGB)
                disp_rgb    = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                h2, w2, ch  = orig_rgb.shape
                q_orig      = QImage(orig_rgb.data, w2, h2, ch * w2, QImage.Format_RGB888)
                q_disp      = QImage(disp_rgb.data, w2, h2, ch * w2, QImage.Format_RGB888)
                self.frame_ready.emit(q_orig.copy(), q_disp.copy())

                # ── Émettre les détections toutes les secondes ──
                if int(now) % 1 == 0:
                    # Prépare résumé telltales (YES = avg_conf >= seuil)
                    telltale_result = {}
                    for lbl, data in {**detections, **detections_15}.items():
                        avg_c = sum(data["conf"]) / len(data["conf"])
                        telltale_result[lbl] = avg_c >= AVG_CONF_THRESHOLD

                    # Barres YOLO-29
                    yolo29_result = {}
                    for lbl, data in detections.items():
                        avg_c = sum(data["conf"]) / len(data["conf"])
                        yolo29_result[lbl] = round(avg_c * 100, 2)

                    self.detection_update.emit(telltale_result)
                    self.yolo29_update.emit(yolo29_result)

                # ── Émettre le message OCR stable ──
                if stable_text:
                    self.ocr_update.emit(stable_text)

            # ── Fin de la boucle : générer le rapport Excel ──
            cap.release()

            wb   = Workbook()
            ws1  = wb.active
            ws1.title = "Telltales Model1"
            self._write_telltale_sheet(ws1, detections, "timeline_model1.png",
                                       "Telltales Timeline - Model 1 (Sequential)", start_global)

            ws2  = wb.create_sheet("Telltales Model2 (15cls)")
            self._write_telltale_sheet(ws2, detections_15, "timeline_model2_15.png",
                                       "Telltales Timeline - Model 2 / 15 Classes (Sequential)", start_global)

            ws3  = wb.create_sheet("Alert Messages")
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

        self.btn_image = QPushButton("Charger Image")
        self.btn_video = QPushButton("Charger Vidéo")
        for btn in [self.btn_image, self.btn_video]:
            btn.setFixedHeight(36)
        self.btn_image.clicked.connect(self._charger_image)
        self.btn_video.clicked.connect(self._charger_video)
        layout.addWidget(self.btn_image)
        layout.addWidget(self.btn_video)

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

        lbl = QLabel("CHOISIR MODÈLE :")
        lbl.setStyleSheet("color:#9999cc; font-size:11px; font-weight:bold;")
        layout.addWidget(lbl)
        self.combo = QComboBox()
        self.combo.addItems(["YOLO - 29 classes", "YOLO - 15 classes", "OCR - Messages d'Alerte"])
        layout.addWidget(self.combo)

        for m in ["YOLO - 15 classes", "OCR - Messages d'Alerte"]:
            b = QPushButton(m)
            b.setObjectName("zone_btn")
            b.setCheckable(True)
            if m == "YOLO - 15 classes":
                b.setChecked(True)
            layout.addWidget(b)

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

        tab_layout = QHBoxLayout(); tab_layout.setSpacing(6)
        tg = QButtonGroup(self); tg.setExclusive(True)
        for t in ["Diesel", "Essence", "Électrique", "Hybride"]:
            b = QPushButton(t); b.setObjectName("tab_btn")
            b.setCheckable(True); b.setFixedHeight(30)
            if t == "Diesel": b.setChecked(True)
            tg.addButton(b); tab_layout.addWidget(b)
        tab_layout.addStretch()
        layout.addLayout(tab_layout)

        # Zones images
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

        # Timelines
        tl_layout = QHBoxLayout(); tl_layout.setSpacing(10)
        tl_layout.addWidget(self._build_telltales_timeline())
        tl_layout.addWidget(self._build_alert_timeline())
        layout.addLayout(tl_layout)

        return panel

    def _build_telltales_timeline(self):
        frame = QFrame()
        frame.setStyleSheet("background-color:#141428;border:1px solid #2a2a40;border-radius:6px;")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 10); layout.setSpacing(5)

        title = QLabel("Telltales Timeline <span style='color:#777799;font-size:11px;'>(Sequential)</span>")
        title.setTextFormat(Qt.RichText)
        title.setStyleSheet("font-size:13px;font-weight:bold;color:#e0e0e0;border:none;")
        layout.addWidget(title)

        lbl = QLabel("YOLO-15 (YES/NO)")
        lbl.setStyleSheet("color:#9999cc;font-size:11px;font-weight:bold;border:none;")
        layout.addWidget(lbl)

        self.bars_y15 = []
        for lb, pct, col in [("NO",30,"#666688"),("YES",75,"#28a745"),("YES",85,"#28a745")]:
            row = QHBoxLayout()
            l = QLabel(lb); l.setFixedWidth(30)
            l.setStyleSheet("color:#9999bb;font-size:11px;border:none;")
            row.addWidget(l)
            bar = ColorBar(lb, pct, col)
            self.bars_y15.append(bar)
            row.addWidget(bar)
            layout.addLayout(row)

        lbl2 = QLabel("YOLO-29 (COLOURS)")
        lbl2.setStyleSheet("color:#9999cc;font-size:11px;font-weight:bold;border:none;")
        layout.addWidget(lbl2)

        self.bars_y29 = []
        self.bars_y29_labels_w = []
        for lb, pct, col in [("glow-plug",42.33,"#ffc107"),("lane-dep",49.18,"#3399ff"),("syswrng",56.18,"#9966cc")]:
            row = QHBoxLayout()
            l = QLabel(lb); l.setFixedWidth(55)
            l.setStyleSheet("color:#9999bb;font-size:10px;border:none;")
            self.bars_y29_labels_w.append(l)
            row.addWidget(l)
            bar = ColorBar(lb, pct, col)
            self.bars_y29.append(bar)
            row.addWidget(bar)
            layout.addLayout(row)

        layout.addStretch()
        return frame

    def _build_alert_timeline(self):
        frame = QFrame()
        frame.setStyleSheet("background-color:#141428;border:1px solid #2a2a40;border-radius:6px;")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 10); layout.setSpacing(5)

        title = QLabel("Alert Messages Timeline <span style='color:#777799;font-size:11px;'>(Sequential)</span>")
        title.setTextFormat(Qt.RichText)
        title.setStyleSheet("font-size:13px;font-weight:bold;color:#e0e0e0;border:none;")
        layout.addWidget(title)

        lbl = QLabel("YOLO-29 (COLOURS)")
        lbl.setStyleSheet("color:#9999cc;font-size:11px;font-weight:bold;border:none;")
        layout.addWidget(lbl)

        self.alert_bars = []
        for msg, pct, col in [
            ("DEFAULT MDT FAITES REP",             45,"#3399ff"),
            ("FAUT MOTEUR TES REPARER LE VEHICULE",70,"#28a745"),
            ("DOOR AND TAILGATE OPEN",             58,"#ffc107"),
        ]:
            bar = ColorBar(msg, pct, col); bar.setFixedHeight(26)
            self.alert_bars.append(bar)
            layout.addWidget(bar)

        layout.addSpacing(4)
        self.legend_pct_labels = []
        for name, col, pct in [
            ("glow-plug warning","#ffc107","42,33%"),
            ("lane-departure warning","#3399ff","49,35%"),
            ("systemwarning","#9966cc","36,16%"),
        ]:
            row = QHBoxLayout()
            dot = QLabel("■"); dot.setFixedWidth(14)
            dot.setStyleSheet(f"color:{col};font-size:14px;border:none;")
            row.addWidget(dot)
            l = QLabel(name); l.setStyleSheet("color:#aaaacc;font-size:11px;border:none;")
            row.addWidget(l)
            row.addStretch()
            p = QLabel(pct); p.setStyleSheet(f"color:{col};font-size:11px;font-weight:bold;border:none;")
            self.legend_pct_labels.append(p)
            row.addWidget(p)
            layout.addLayout(row)

        layout.addStretch()
        return frame

    # ══════════════════════════════════════════
    #  PANNEAU DROIT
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
        yn = QLabel("YES/NO"); yn.setStyleSheet("color:#9999cc;font-size:10px;"); yn.setAlignment(Qt.AlignRight)
        h.addWidget(yn); layout.addLayout(h)

        self.telltale_badges = {}
        for name, dot_color in [("ABS","#ffc107"),("Check Engine","#dc3545"),("Battery","#28a745"),("Oil","#17a2b8")]:
            row = QHBoxLayout()
            dot = QLabel("●"); dot.setFixedWidth(16)
            dot.setStyleSheet(f"color:{dot_color};font-size:13px;")
            row.addWidget(dot)
            l = QLabel(name); l.setStyleSheet("color:#ccccee;font-size:12px;")
            row.addWidget(l); row.addStretch()
            badge = QLabel("—")
            badge.setStyleSheet("background-color:#333355;color:#888899;border-radius:3px;padding:2px 8px;font-size:10px;font-weight:bold;")
            self.telltale_badges[name] = badge
            row.addWidget(badge); layout.addLayout(row)

        self._add_sep(layout)
        layout.addWidget(self._slbl("YOLO - 29 CLASSES (COLOURS):"))

        self.yolo29_right = {}
        for name, col, pct in [
            ("glow-plug warning","#ffc107","—"),
            ("lane-departure warning","#3399ff","—"),
            ("systemwarning","#9966cc","—"),
        ]:
            row = QHBoxLayout()
            dot = QLabel("■"); dot.setFixedWidth(14)
            dot.setStyleSheet(f"color:{col};font-size:12px;")
            row.addWidget(dot)
            l = QLabel(name); l.setStyleSheet("color:#bbbbdd;font-size:11px;")
            row.addWidget(l); row.addStretch()
            p = QLabel(pct); p.setStyleSheet(f"color:{col};font-size:11px;font-weight:bold;")
            self.yolo29_right[name] = p
            row.addWidget(p); layout.addLayout(row)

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
    #  CONNEXION AUX SIGNAUX DU THREAD
    # ══════════════════════════════════════════
    def _on_lancer_test(self):
        """Démarre la caméra + YOLO + OCR en un clic."""
        if self.detection_thread and self.detection_thread.isRunning():
            QMessageBox.information(self, "Déjà en cours", "Le test est déjà en cours d'exécution.")
            return

        self.btn_lancer.setEnabled(False)
        self.btn_lancer.setText("Test en cours...")
        self.btn_stop_test.setVisible(True)
        self._maj_statut("EN COURS", "#ffc107", "#4a3a00", "#ffc107")

        self.detection_thread = DetectionThread()
        self.detection_thread.frame_ready.connect(self._on_frame_ready)
        self.detection_thread.detection_update.connect(self._on_detection_update)
        self.detection_thread.ocr_update.connect(self._on_ocr_update)
        self.detection_thread.yolo29_update.connect(self._on_yolo29_update)
        self.detection_thread.test_finished.connect(self._on_test_finished)
        self.detection_thread.error_signal.connect(self._on_error)
        self.detection_thread.start()

    def _demarrer_camera_seule(self):
        """Démarre uniquement la caméra (sans lancer le test YOLO)."""
        self._on_lancer_test()

    def _arreter_detection(self):
        """Arrête le test et déclenche la sauvegarde du rapport."""
        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.stop()
            self.btn_stop_test.setVisible(False)
            self.btn_lancer.setText("Sauvegarde...")

    # ── Slots (appelés depuis le thread) ──────────────────────

    def _on_frame_ready(self, q_orig: QImage, q_disp: QImage):
        """Met à jour les deux zones images avec la frame courante."""
        self._show_qimage(self.img_orig,   q_orig)
        self._show_qimage(self.img_detect, q_disp)

    def _on_detection_update(self, results: dict):
        """Met à jour les badges YES/NO dans le panneau droit."""
        # Badges fixes (ABS, Check Engine, Battery, Oil)
        for name, badge in self.telltale_badges.items():
            # Cherche le label dans les résultats (insensible à casse / espace)
            found = False
            for key, val in results.items():
                if key.lower().replace(" ", "") == name.lower().replace(" ", ""):
                    found = val
                    break
            self._style_badge(badge, bool(found))

        # Statut global
        nb_yes = sum(1 for v in results.values() if v)
        total  = len(results)
        if total == 0:
            self._maj_statut("EN ATTENTE", "#aaaaaa", "#252540", "#444466")
        elif nb_yes == 0:
            self._maj_statut("OK", "#33ff77", "#0a3a1a", "#28a745")
        elif nb_yes <= total // 2:
            self._maj_statut("WARNING", "#ffcc00", "#4a3a00", "#ffc107")
        else:
            self._maj_statut("CRITICAL", "#ff3333", "#5a0a0a", "#dc3545")

    def _on_ocr_update(self, text: str):
        """Met à jour le message OCR."""
        self.ocr_label.setText(text)

    def _on_yolo29_update(self, data: dict):
        """Met à jour les barres de pourcentage YOLO-29."""
        keys   = list(data.keys())
        colors = ["#ffc107", "#3399ff", "#9966cc"]
        for i, bar in enumerate(self.bars_y29):
            if i < len(keys):
                pct = min(data[keys[i]], 100.0)
                bar.set_value(pct, colors[i % len(colors)])
                self.bars_y29_labels_w[i].setText(keys[i][:10])

        # Légende panneau droit
        right_keys = list(self.yolo29_right.keys())
        for i, name in enumerate(right_keys):
            if i < len(keys):
                pct = data[keys[i]]
                self.yolo29_right[name].setText(f"{pct:.2f}%")
                if i < len(self.legend_pct_labels):
                    self.legend_pct_labels[i].setText(f"{pct:.2f}%")

    def _on_test_finished(self, report_path: str):
        """Appelé quand le rapport Excel est prêt."""
        self.btn_lancer.setEnabled(True)
        self.btn_lancer.setText("Lancer Test")
        self.btn_stop_test.setVisible(False)
        QMessageBox.information(
            self, "✅ Test terminé",
            f"Rapport Excel généré :\n{report_path}"
        )
        print(f"✅ Rapport généré : {report_path}")

    def _on_error(self, msg: str):
        """Affiche les erreurs."""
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

    def _charger_video(self):
        chemin, _ = QFileDialog.getOpenFileName(
            self, "Choisir une vidéo", "", "Vidéos (*.mp4 *.avi *.mov *.mkv)"
        )
        if chemin:
            print(f"Vidéo chargée : {chemin}")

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

    def _style_badge(self, badge: QLabel, yes: bool):
        if yes:
            badge.setText("YES")
            badge.setStyleSheet("background-color:#28a745;color:white;border-radius:3px;padding:2px 8px;font-size:10px;font-weight:bold;")
        else:
            badge.setText("NO")
            badge.setStyleSheet("background-color:#dc3545;color:white;border-radius:3px;padding:2px 8px;font-size:10px;font-weight:bold;")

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