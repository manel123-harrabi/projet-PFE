import sys
import os
import time
import re
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime
from collections import deque, Counter
from difflib import SequenceMatcher

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QFrame, QGridLayout,
    QButtonGroup, QMessageBox, QScrollArea, QFileDialog
)
from PySide6.QtCore import Qt, QThread, Signal, QMutex, QMutexLocker
from PySide6.QtGui import QFont, QPixmap, QImage

MODEL_PATH    = r"C:\Users\pc\Desktop\cluster_computer_vision\best_telltale_aug_final.pt"
MODEL_PATH_15 = r"C:\Users\pc\Desktop\cluster_computer_vision\best_15_telltales .pt"
ICON_FOLDER   = r"C:\Users\pc\Desktop\cluster_computer_vision\telltale_icons"

IMAGE_FOLDER  = "detected_symbols"
REPORT_FOLDER = "reports"
os.makedirs(IMAGE_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

CONF_THRESHOLD     = 0.25
AVG_CONF_THRESHOLD = 0.5
FRAME_WIDTH        = 640
FRAME_HEIGHT       = 480
IGNORED_LABELS     = {"ACC", "ACC-2", "ACC_2", "ACC2"}
MIN_MSG_LENGTH     = 10
MIN_OCR_DURATION_FOR_REPORT = 1.0

TELLTALE_COLORS = [
    "#ffc107", "#3399ff", "#9966cc", "#28a745", "#dc3545",
    "#17a2b8", "#fd7e14", "#e83e8c", "#20c997", "#6f42c1",
    "#adb5bd", "#f8f9fa", "#007bff", "#6610f2", "#00bcd4",
    "#ff5722", "#8bc34a", "#9c27b0", "#03a9f4", "#ff9800",
    "#4caf50", "#f44336", "#2196f3", "#e91e63", "#00e676",
    "#ffeb3b", "#7c4dff", "#40c4ff", "#69f0ae", "#ff6d00"
]

ZONE_COORDS = {
    "3GHaut G.":  (0.00, 0.00, 0.33, 0.33),
    "3GHaut C.":  (0.33, 0.00, 0.66, 0.33),
    "3GHaut D.":  (0.66, 0.00, 1.00, 0.33),
    "BGMil. G.":  (0.00, 0.33, 0.33, 0.66),
    "CCCentre":   (0.25, 0.25, 0.75, 0.75),
    "BGMil. D.":  (0.66, 0.33, 1.00, 0.66),
    "BGBas G.":   (0.00, 0.66, 0.33, 1.00),
    "BGBas C.":   (0.33, 0.66, 0.66, 1.00),
    "BGBas D.":   (0.66, 0.66, 1.00, 1.00),
    "Jauge G.":   (0.00, 0.10, 0.25, 0.90),
    "Centre":     (0.25, 0.25, 0.75, 0.75),
    "Jauge D.":   (0.75, 0.10, 1.00, 0.90),
    "Zone OCR":   (0.25, 0.42, 0.75, 0.65),
    "Telltales":  (0.00, 0.00, 1.00, 0.40),
    "Tout":       (0.00, 0.00, 1.00, 1.00),
}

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
QPushButton#btn_load_video {
    background-color: #3a2d6b; border: 1px solid #7c4dff;
    color: white; font-weight: bold;
}
QPushButton#btn_load_video:hover { background-color: #503a8b; }
QPushButton#btn_preview_cam {
    background-color: #1d4d63; border: 1px solid #17a2b8;
    color: white; font-weight: bold;
}
QPushButton#btn_preview_cam:hover { background-color: #22657f; }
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
QPushButton#btn_voir_rapport {
    background-color: #1a3a6b; border: 1px solid #3399ff;
    color: #3399ff; font-weight: bold; font-size: 12px;
}
QPushButton#btn_voir_rapport:hover { background-color: #1e4d8c; border-color:#66bbff; color:white; }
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

def bgr_to_qimage(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()


class VideoPreviewThread(QThread):
    frame_ready = Signal(QImage, QImage)
    error_signal = Signal(str)

    def __init__(self, source_type="camera", source_path=None, camera_index=1, zone_ratios=(0.0, 0.0, 1.0, 1.0)):
        super().__init__()
        self._stop_flag = False
        self.source_type = source_type
        self.source_path = source_path
        self.camera_index = camera_index
        self.zone_ratios = zone_ratios
        self._mutex = QMutex()

    def stop(self):
        self._stop_flag = True

    def set_zone_ratios(self, zone_ratios):
        with QMutexLocker(self._mutex):
            self.zone_ratios = zone_ratios

    def get_zone_ratios(self):
        with QMutexLocker(self._mutex):
            return self.zone_ratios

    def _open_source(self):
        if self.source_type == "video":
            if not self.source_path or not os.path.exists(self.source_path):
                self.error_signal.emit("❌ Vidéo introuvable")
                return None
            cap = cv2.VideoCapture(self.source_path)
        else:
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def run(self):
        cap = self._open_source()
        if cap is None or not cap.isOpened():
            self.error_signal.emit("❌ Impossible d'ouvrir la source de prévisualisation")
            return

        while not self._stop_flag:
            ret, frame = cap.read()
            if not ret:
                if self.source_type == "video":
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            preview = frame.copy()

            h, w = frame.shape[:2]
            x1r, y1r, x2r, y2r = self.get_zone_ratios()
            zx1 = int(w * x1r)
            zy1 = int(h * y1r)
            zx2 = int(w * x2r)
            zy2 = int(h * y2r)

            cv2.rectangle(preview, (zx1, zy1), (zx2, zy2), (255, 200, 0), 2)
            cv2.putText(preview, "PREVIEW - Zone active", (zx1 + 4, zy1 + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1)
            src_txt = "VIDEO" if self.source_type == "video" else "CAMERA"
            cv2.putText(preview, f"Source: {src_txt}", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            self.frame_ready.emit(bgr_to_qimage(frame), bgr_to_qimage(preview))
            time.sleep(0.03)

        cap.release()


class DetectionThread(QThread):
    frame_ready   = Signal(QImage, QImage)
    yolo15_update = Signal(dict)
    yolo29_update = Signal(dict)
    ocr_update    = Signal(str)
    test_finished = Signal(str)
    error_signal  = Signal(str)

    def __init__(self, mode="telltales", zone_ratios=(0.0, 0.0, 1.0, 1.0),
                 source_type="camera", source_path=None, camera_index=1):
        super().__init__()
        self._stop_flag = False
        self.mode = mode
        self.zone_ratios = zone_ratios
        self.source_type = source_type
        self.source_path = source_path
        self.camera_index = camera_index
        self._mutex = QMutex()
        self._stable_text = ""
        self._last_mode_seen = mode
        self._ocr_canonical = {}

    def stop(self):
        self._stop_flag = True

    def set_mode(self, mode):
        with QMutexLocker(self._mutex):
            self.mode = mode

    def get_mode(self):
        with QMutexLocker(self._mutex):
            return self.mode

    def set_zone_ratios(self, zone_ratios):
        with QMutexLocker(self._mutex):
            self.zone_ratios = zone_ratios

    def get_zone_ratios(self):
        with QMutexLocker(self._mutex):
            return self.zone_ratios

    def _open_source(self):
        if self.source_type == "video":
            if not self.source_path or not os.path.exists(self.source_path):
                self.error_signal.emit("❌ Vidéo introuvable")
                return None
            cap = cv2.VideoCapture(self.source_path)
        else:
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _enhance_telltale(self, crop, size=220):
        if crop is None or crop.size == 0:
            return None
        den = cv2.bilateralFilter(crop, 5, 40, 40)
        blur = cv2.GaussianBlur(den, (0, 0), 1.2)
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
        words = text.split()
        return (
            len(text) >= 15
            and len(words) >= 4
            and sum(c.isalpha() for c in text) >= 10
        )

    def _similarity(self, a, b):
        return SequenceMatcher(None, a, b).ratio()

    def _normalize_ocr_text(self, text):
        text = text.upper().strip()
        text = text.replace("\n", " ")
        text = re.sub(r"\s+", " ", text)

        replacements = {
            " OPEND": " OPEN",
            " OPENC": " OPEN",
            " CLOSD": " CLOSED",
            " CL0SED": " CLOSED",
            " TEILLGATE": " TAILGATE",
            " TEILGATE": " TAILGATE",
            " TELLGATE": " TAILGATE",
            " TALLGATE": " TAILGATE",
            " TALGATE": " TAILGATE",
            " TAILQATE": " TAILGATE",
            " DO0R": " DOOR",
            " D0OR": " DOOR",
            " ANO ": " AND ",
            " ANG ": " AND ",
        }

        for old, new in replacements.items():
            text = text.replace(old, new)

        text = re.sub(r"[^A-Z0-9 /_-]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _ocr_text_score(self, text):
        if not text:
            return 0
        words = text.split()
        alpha_count = sum(c.isalpha() for c in text)
        digit_count = sum(c.isdigit() for c in text)

        score = 0
        score += len(text)
        score += len(words) * 5
        score += alpha_count * 0.2
        score -= digit_count * 2

        if len(words) >= 3:
            score += 8
        if text.endswith(" OPEN") or text.endswith(" CLOSED") or text.endswith(" AJAR"):
            score += 8
        if len(words) <= 2:
            score -= 20
        return score

    def _word_overlap_ratio(self, a, b):
        a_words = a.split()
        b_words = b.split()
        if not a_words or not b_words:
            return 0.0

        matched = 0
        for aw in a_words:
            if aw in b_words:
                matched += 1
            else:
                for bw in b_words:
                    if self._similarity(aw, bw) >= 0.80:
                        matched += 1
                        break
        return matched / max(len(a_words), 1)

    def _find_best_canonical_message(self, text):
        text = self._normalize_ocr_text(text)
        if not text:
            return None, 0.0

        best_key = None
        best_score = 0.0

        for existing in self._ocr_canonical.keys():
            ex = self._normalize_ocr_text(existing)

            if text == ex:
                return existing, 1.0

            sim = self._similarity(text, ex)
            overlap1 = self._word_overlap_ratio(text, ex)
            overlap2 = self._word_overlap_ratio(ex, text)
            score = max(sim, overlap1, overlap2)

            if text in ex and len(text.split()) >= 2:
                score = max(score, 0.93)

            if score > best_score:
                best_score = score
                best_key = existing

        return best_key, best_score

    def _register_ocr_message(self, stable_text, now):
        stable_text = self._normalize_ocr_text(stable_text)
        if not stable_text:
            return ""

        best_key, best_score = self._find_best_canonical_message(stable_text)

        if best_key and best_score >= 0.72:
            old_score = self._ocr_text_score(best_key)
            new_score = self._ocr_text_score(stable_text)

            if new_score >= old_score + 8 and len(stable_text) > len(best_key):
                first_seen = self._ocr_canonical[best_key]["first"]
                self._ocr_canonical.pop(best_key)
                self._ocr_canonical[stable_text] = {"first": first_seen, "last": now}
                return stable_text
            else:
                self._ocr_canonical[best_key]["last"] = now
                return best_key

        if len(stable_text.split()) < 4:
            return ""
        if self._ocr_text_score(stable_text) < 40:
            return ""

        self._ocr_canonical[stable_text] = {"first": now, "last": now}
        return stable_text

    def _get_final_ocr_messages(self):
        items = []
        for msg, data in self._ocr_canonical.items():
            norm = self._normalize_ocr_text(msg)
            duration = data["last"] - data["first"]
            word_count = len(norm.split())

            if word_count < 4:
                continue
            if duration < MIN_OCR_DURATION_FOR_REPORT:
                continue

            items.append((msg, data, norm, duration))

        items.sort(
            key=lambda x: (len(x[2].split()), len(x[2]), self._ocr_text_score(x[0])),
            reverse=True
        )

        kept = []
        for msg, data, norm_msg, duration in items:
            is_fragment = False
            for kept_msg, kept_data, kept_norm, kept_duration in kept:
                if norm_msg in kept_norm and len(norm_msg) < len(kept_norm):
                    is_fragment = True
                    break

                overlap = self._word_overlap_ratio(norm_msg, kept_norm)
                if overlap >= 0.75 and len(norm_msg.split()) < len(kept_norm.split()):
                    is_fragment = True
                    break

            if not is_fragment:
                kept.append((msg, data, norm_msg, duration))

        kept.sort(key=lambda x: x[1]["first"])
        return {msg: data for msg, data, _, _ in kept}

    def _run_yolo_detection(self, zone_frame, model_used, detections_dict, bbox_color):
        if model_used is None or zone_frame is None or zone_frame.size == 0:
            return

        results = model_used.track(zone_frame, conf=CONF_THRESHOLD, persist=True, verbose=False)[0]
        if results.boxes is None:
            return

        boxes   = results.boxes.xyxy.cpu().numpy().astype(int)
        classes = results.boxes.cls.cpu().numpy().astype(int)
        confs   = results.boxes.conf.cpu().numpy()

        h, w = zone_frame.shape[:2]

        for (x1, y1, x2, y2), cls, conf in zip(boxes, classes, confs):
            label = model_used.names[int(cls)]
            if label in IGNORED_LABELS:
                continue

            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))

            if x2 <= x1 or y2 <= y1:
                continue

            crop = zone_frame[y1:y2, x1:x2]
            processed = self._enhance_telltale(crop)
            if processed is None:
                continue

            now = time.time()
            if label not in detections_dict:
                img_path = os.path.join(IMAGE_FOLDER, f"{label}_{int(now)}.png")
                cv2.imwrite(img_path, processed)
                detections_dict[label] = {
                    "first": now,
                    "last": now,
                    "conf": [float(conf)],
                    "image": img_path
                }
            else:
                detections_dict[label]["last"] = now
                detections_dict[label]["conf"].append(float(conf))

            cv2.rectangle(zone_frame, (x1, y1), (x2, y2), bbox_color, 2)
            cv2.putText(zone_frame, f"{label} {conf:.2f}",
                        (x1, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, bbox_color, 2)

    def _create_histogram(self, labels, starts, ends, path, title="Timeline"):
        if not labels:
            return

        data = sorted(zip(starts, labels, ends), key=lambda x: x[0])
        starts_s, labels_s, ends_s = zip(*data)
        fig, ax = plt.subplots(figsize=(14, max(6, len(labels_s) * 0.7)))
        colors = plt.cm.tab20.colors

        for i, (lbl, start, dur) in enumerate(
                zip(labels_s, starts_s, [e - s for s, e in zip(starts_s, ends_s)])):
            ax.barh(i, dur, left=start, color=colors[i % len(colors)],
                    edgecolor='black', linewidth=0.5)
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

        headers = ["Label", "First Seen", "Last Seen", "Duration", "Avg Confidence", "Start(s)", "End(s)", "Image"]
        ws.append(headers)

        for col in range(1, 9):
            cell = ws.cell(row=1, column=col)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E79")
            cell.alignment = Alignment(horizontal="center", vertical="center")

        ws.row_dimensions[1].height = 25
        for col, w in zip("ABCDEFGH", [30, 22, 22, 12, 16, 12, 12, 20]):
            ws.column_dimensions[col].width = w

        tl_labels, tl_starts, tl_ends = [], [], []
        row_i = 2

        for label, data in detections_dict.items():
            avg_conf = sum(data["conf"]) / len(data["conf"])
            if avg_conf < AVG_CONF_THRESHOLD:
                continue

            first, last = data["first"], data["last"]
            start_s = round(first - start_global, 2)
            end_s = round(last - start_global, 2)

            ws.cell(row=row_i, column=1).value = label
            ws.cell(row=row_i, column=2).value = str(datetime.fromtimestamp(first))
            ws.cell(row=row_i, column=3).value = str(datetime.fromtimestamp(last))
            ws.cell(row=row_i, column=4).value = round(last - first, 2)
            ws.cell(row=row_i, column=5).value = round(avg_conf, 2)
            ws.cell(row=row_i, column=6).value = start_s
            ws.cell(row=row_i, column=7).value = end_s

            icon_path = self._get_icon_path(label)
            img_src = icon_path if icon_path else data["image"]
            xlimg = XLImage(img_src)
            xlimg.width = 120
            xlimg.height = 120
            ws.row_dimensions[row_i].height = 95
            ws.add_image(xlimg, f"H{row_i}")

            if row_i % 2 == 0:
                for col in range(1, 8):
                    ws.cell(row=row_i, column=col).fill = PatternFill("solid", fgColor="D6E4F0")

            tl_labels.append(label)
            tl_starts.append(start_s)
            tl_ends.append(end_s)
            row_i += 1

        if tl_labels:
            hist_path = os.path.join(REPORT_FOLDER, hist_filename)
            self._create_histogram(tl_labels, tl_starts, tl_ends, hist_path, title=hist_title)
            xlimg = XLImage(hist_path)
            xlimg.width = 900
            xlimg.height = 450
            ws.add_image(xlimg, "J2")

    def run(self):
        try:
            from ultralytics import YOLO
            from paddleocr import PaddleOCR
            from openpyxl import Workbook
            from openpyxl.drawing.image import Image as XLImage
            from openpyxl.styles import Font, PatternFill, Alignment

            model = YOLO(MODEL_PATH)
            model_15 = YOLO(MODEL_PATH_15)
            ocr_engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)

            detections = {}
            detections_15 = {}
            ocr_history = deque(maxlen=8)
            last_ocr_time = 0
            start_global = time.time()

            cap = self._open_source()
            if cap is None or not cap.isOpened():
                self.error_signal.emit("❌ Impossible d'ouvrir la source")
                return

            self._stop_flag = False
            zone_color_yolo = (255, 200, 0)
            zone_color_ocr = (255, 100, 0)

            while not self._stop_flag:
                ret, frame = cap.read()
                if not ret:
                    if self.source_type == "video":
                        break
                    else:
                        break

                current_mode = self.get_mode()

                if current_mode != self._last_mode_seen:
                    self._stable_text = ""
                    ocr_history.clear()
                    self.ocr_update.emit("")

                    if current_mode == "alerte":
                        self.yolo15_update.emit({})
                        self.yolo29_update.emit({})
                    elif current_mode == "telltales":
                        self.ocr_update.emit("")

                    self._last_mode_seen = current_mode

                frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
                display = frame.copy()
                h, w = frame.shape[:2]

                x1r, y1r, x2r, y2r = self.get_zone_ratios()
                zx1 = int(w * x1r)
                zy1 = int(h * y1r)
                zx2 = int(w * x2r)
                zy2 = int(h * y2r)

                zx1 = max(0, min(zx1, w - 1))
                zy1 = max(0, min(zy1, h - 1))
                zx2 = max(1, min(zx2, w))
                zy2 = max(1, min(zy2, h))

                if current_mode == "telltales":
                    zone_frame = frame[zy1:zy2, zx1:zx2].copy()

                    if zone_frame.size > 0:
                        self._run_yolo_detection(zone_frame, model, detections, (0, 255, 0))
                        self._run_yolo_detection(zone_frame, model_15, detections_15, (0, 165, 255))
                        display[zy1:zy2, zx1:zx2] = zone_frame

                    cv2.rectangle(display, (zx1, zy1), (zx2, zy2), zone_color_yolo, 2)
                    cv2.putText(display, "Zone active", (zx1 + 4, zy1 + 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, zone_color_yolo, 1)

                    cv2.putText(display, "Model 1 (29cl)", (10, FRAME_HEIGHT - 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                    cv2.putText(display, "Model 2 (15cl)", (10, FRAME_HEIGHT - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)

                    yolo15_result = {}
                    for lbl, data in detections_15.items():
                        avg_c = sum(data["conf"]) / len(data["conf"])
                        yolo15_result[lbl] = {
                            "avg_conf": round(avg_c, 3),
                            "detected": avg_c >= AVG_CONF_THRESHOLD
                        }
                    self.yolo15_update.emit(yolo15_result)

                    yolo29_result = {}
                    for idx, (lbl, data) in enumerate(detections.items()):
                        avg_c = sum(data["conf"]) / len(data["conf"])
                        duration = data["last"] - data["first"]
                        yolo29_result[lbl] = {
                            "avg_conf": round(avg_c * 100, 2),
                            "duration": round(duration, 1),
                            "color_index": idx % len(TELLTALE_COLORS)
                        }
                    self.yolo29_update.emit(yolo29_result)

                    self.ocr_update.emit("")
                    self._stable_text = ""

                elif current_mode == "alerte":
                    self.yolo15_update.emit({})
                    self.yolo29_update.emit({})

                    ocr_x1r, ocr_y1r, ocr_x2r, ocr_y2r = ZONE_COORDS["Zone OCR"]
                    ocr_zx1 = int(w * ocr_x1r)
                    ocr_zy1 = int(h * ocr_y1r)
                    ocr_zx2 = int(w * ocr_x2r)
                    ocr_zy2 = int(h * ocr_y2r)

                    roi = frame[ocr_zy1:ocr_zy2, ocr_zx1:ocr_zx2]

                    cv2.rectangle(display, (ocr_zx1, ocr_zy1), (ocr_zx2, ocr_zy2), zone_color_ocr, 2)
                    cv2.putText(display, "Zone OCR", (ocr_zx1 + 4, ocr_zy1 + 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, zone_color_ocr, 1)

                    now = time.time()
                    if roi.size > 0 and now - last_ocr_time >= 0.25:
                        last_ocr_time = now
                        result = ocr_engine.ocr(roi, cls=True)
                        detected_text = self._extract_text_from_paddle(result)

                        if detected_text:
                            ocr_history.append(detected_text)
                            candidate_text = self._most_common_text(ocr_history)
                            candidate_text = self._normalize_ocr_text(candidate_text)

                            if self._is_valid_message(candidate_text):
                                canonical_text = self._register_ocr_message(candidate_text, now)
                                if canonical_text:
                                    self._stable_text = canonical_text
                            else:
                                best_key, best_score = self._find_best_canonical_message(candidate_text)
                                if best_key and best_score >= 0.72:
                                    self._ocr_canonical[best_key]["last"] = now
                                    self._stable_text = best_key

                    self.ocr_update.emit(self._stable_text if self._stable_text else "")

                elif current_mode == "global":
                    zone_frame = frame[zy1:zy2, zx1:zx2].copy()

                    if zone_frame.size > 0:
                        self._run_yolo_detection(zone_frame, model, detections, (0, 255, 0))
                        self._run_yolo_detection(zone_frame, model_15, detections_15, (0, 165, 255))
                        display[zy1:zy2, zx1:zx2] = zone_frame

                    cv2.rectangle(display, (zx1, zy1), (zx2, zy2), zone_color_yolo, 2)
                    cv2.putText(display, "Zone active", (zx1 + 4, zy1 + 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, zone_color_yolo, 1)

                    ocr_x1r, ocr_y1r, ocr_x2r, ocr_y2r = ZONE_COORDS["Zone OCR"]
                    ocr_zx1 = int(w * ocr_x1r)
                    ocr_zy1 = int(h * ocr_y1r)
                    ocr_zx2 = int(w * ocr_x2r)
                    ocr_zy2 = int(h * ocr_y2r)

                    roi = frame[ocr_zy1:ocr_zy2, ocr_zx1:ocr_zx2]
                    cv2.rectangle(display, (ocr_zx1, ocr_zy1), (ocr_zx2, ocr_zy2), zone_color_ocr, 2)
                    cv2.putText(display, "Zone OCR", (ocr_zx1 + 4, ocr_zy1 + 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, zone_color_ocr, 1)

                    cv2.putText(display, "Model 1 (29cl)", (10, FRAME_HEIGHT - 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                    cv2.putText(display, "Model 2 (15cl)", (10, FRAME_HEIGHT - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)

                    yolo15_result = {}
                    for lbl, data in detections_15.items():
                        avg_c = sum(data["conf"]) / len(data["conf"])
                        yolo15_result[lbl] = {
                            "avg_conf": round(avg_c, 3),
                            "detected": avg_c >= AVG_CONF_THRESHOLD
                        }
                    self.yolo15_update.emit(yolo15_result)

                    yolo29_result = {}
                    for idx, (lbl, data) in enumerate(detections.items()):
                        avg_c = sum(data["conf"]) / len(data["conf"])
                        duration = data["last"] - data["first"]
                        yolo29_result[lbl] = {
                            "avg_conf": round(avg_c * 100, 2),
                            "duration": round(duration, 1),
                            "color_index": idx % len(TELLTALE_COLORS)
                        }
                    self.yolo29_update.emit(yolo29_result)

                    now = time.time()
                    if roi.size > 0 and now - last_ocr_time >= 0.25:
                        last_ocr_time = now
                        result = ocr_engine.ocr(roi, cls=True)
                        detected_text = self._extract_text_from_paddle(result)

                        if detected_text:
                            ocr_history.append(detected_text)
                            candidate_text = self._most_common_text(ocr_history)
                            candidate_text = self._normalize_ocr_text(candidate_text)

                            if self._is_valid_message(candidate_text):
                                canonical_text = self._register_ocr_message(candidate_text, now)
                                if canonical_text:
                                    self._stable_text = canonical_text
                            else:
                                best_key, best_score = self._find_best_canonical_message(candidate_text)
                                if best_key and best_score >= 0.72:
                                    self._ocr_canonical[best_key]["last"] = now
                                    self._stable_text = best_key

                    self.ocr_update.emit(self._stable_text if self._stable_text else "")

                self.frame_ready.emit(bgr_to_qimage(frame), bgr_to_qimage(display))

                if self.source_type == "video":
                    time.sleep(0.02)

            cap.release()

            wb = Workbook()
            ws1 = wb.active
            ws1.title = "Telltales Model1"
            self._write_telltale_sheet(ws1, detections, "timeline_model1.png",
                                       "Telltales Timeline - Model 1", start_global)

            ws2 = wb.create_sheet("Telltales Model2 (15cls)")
            self._write_telltale_sheet(ws2, detections_15, "timeline_model2_15.png",
                                       "Telltales Timeline - Model 2 / 15 Classes", start_global)

            ws3 = wb.create_sheet("Alert Messages")
            headers_ocr = ["Message", "First Seen", "Last Seen", "Duration (s)", "Start(s)", "End(s)"]
            ws3.append(headers_ocr)

            for col in range(1, 7):
                cell = ws3.cell(row=1, column=col)
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F4E79")
                cell.alignment = Alignment(horizontal="center", vertical="center")

            ws3.row_dimensions[1].height = 25
            for col, cw in zip("ABCDEF", [50, 22, 22, 15, 12, 12]):
                ws3.column_dimensions[col].width = cw

            ocr_tl_labels, ocr_tl_starts, ocr_tl_ends = [], [], []
            row_ocr = 2
            final_ocr_detections = self._get_final_ocr_messages()

            for message, data in final_ocr_detections.items():
                first, last = data["first"], data["last"]
                start_s = round(first - start_global, 2)
                end_s = round(last - start_global, 2)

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
                                       hist_ocr_path, title="Alert Messages Timeline")
                xlimg = XLImage(hist_ocr_path)
                xlimg.width = 900
                xlimg.height = 450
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


class SEATClusterTool(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SEAT Cluster Validation Tool")
        self.setMinimumSize(1200, 680)
        self.resize(1280, 720)
        self.setStyleSheet(DARK_STYLESHEET)

        self.detection_thread = None
        self.preview_thread = None
        self._last_report_path = None
        self._current_zone = "CCCentre"
        self._zone_group = None
        self._presel_group = None
        self._video_path = None
        self._source_type = "camera"
        self._camera_index = 1

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        main_layout.addWidget(self._build_left_panel(),   stretch=0)
        main_layout.addWidget(self._build_center_panel(), stretch=1)
        main_layout.addWidget(self._build_right_panel(),  stretch=0)

    def _get_selected_mode(self):
        if self.combo.currentIndex() == 0:
            return "telltales"
        elif self.combo.currentIndex() == 1:
            return "alerte"
        else:
            return "global"

    def _build_left_panel(self):
        panel = QFrame()
        panel.setObjectName("left_panel")
        panel.setFixedWidth(220)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 12, 10, 12)
        layout.setSpacing(8)

        self.btn_load_video = QPushButton("Charger Vidéo")
        self.btn_load_video.setObjectName("btn_load_video")
        self.btn_load_video.setFixedHeight(36)
        self.btn_load_video.clicked.connect(self._on_load_video)
        layout.addWidget(self.btn_load_video)

        self.btn_preview = QPushButton("Prévisualiser Caméra")
        self.btn_preview.setObjectName("btn_preview_cam")
        self.btn_preview.setFixedHeight(36)
        self.btn_preview.clicked.connect(self._on_preview_camera)
        layout.addWidget(self.btn_preview)

        self.btn_start = QPushButton("Démarrer Caméra")
        self.btn_start.setObjectName("btn_start_cam")
        self.btn_start.setFixedHeight(36)
        self.btn_start.clicked.connect(self._on_use_camera_source)
        layout.addWidget(self.btn_start)

        self.btn_stop_cam = QPushButton("Arrêter Caméra")
        self.btn_stop_cam.setObjectName("btn_stop_cam")
        self.btn_stop_cam.setFixedHeight(36)
        self.btn_stop_cam.clicked.connect(self._arreter_detection)
        layout.addWidget(self.btn_stop_cam)

        self.lbl_source = QLabel("Source : Caméra")
        self.lbl_source.setStyleSheet(
            "background-color:#252550;border:1px solid #6666aa;border-radius:4px;padding:5px 8px;color:#9fd3ff;"
        )
        layout.addWidget(self.lbl_source)

        layout.addSpacing(6)
        self._add_sep(layout)

        lbl = QLabel("CHOISIR TYPE DÉTECTION :")
        lbl.setStyleSheet("color:#9999cc; font-size:11px; font-weight:bold;")
        layout.addWidget(lbl)

        self.combo = QComboBox()
        self.combo.addItems(["Telltales", "Messages d'Alerte", "Test Global"])
        self.combo.currentIndexChanged.connect(self._on_mode_changed)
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

        self._zone_group = QButtonGroup(self)
        self._zone_group.setExclusive(True)

        for r, row in enumerate(zones):
            for c, name in enumerate(row):
                b = QPushButton(name)
                b.setObjectName("zone_btn")
                b.setCheckable(True)
                b.setFixedHeight(26)
                if name == "CCCentre":
                    b.setChecked(True)
                    b.setStyleSheet("background-color:#b8860b;border:1px solid #ffc107;color:white;border-radius:3px;")
                self._zone_group.addButton(b)
                b.clicked.connect(lambda checked, n=name: self._on_zone_changed(n))
                grid.addWidget(b, r, c)
        layout.addLayout(grid)

        self.lbl_zone_active = QLabel("● Zone : Centre")
        self.lbl_zone_active.setStyleSheet(
            "background-color:#252550;border:1px solid #6666aa;border-radius:4px;padding:5px 8px;color:#9999ff;"
        )
        layout.addWidget(self.lbl_zone_active)

        layout.addSpacing(4)
        lbl3 = QLabel("PRÉSÉLECTIONS RAPIDES :")
        lbl3.setStyleSheet("color:#9999cc; font-size:11px; font-weight:bold;")
        layout.addWidget(lbl3)

        pg = QGridLayout()
        pg.setSpacing(4)
        self._presel_group = QButtonGroup(self)
        self._presel_group.setExclusive(True)

        for i, p in enumerate(["Jauge G.", "Centre", "Jauge D.", "Zone OCR", "Telltales", "Tout"]):
            b = QPushButton(p)
            b.setObjectName("presel_btn")
            b.setCheckable(True)
            b.setFixedHeight(26)
            if p == "Centre":
                b.setChecked(True)
            self._presel_group.addButton(b)
            b.clicked.connect(lambda checked, n=p: self._on_zone_changed(n))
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

        self.btn_voir_rapport = QPushButton("📊 Voir Rapport Excel")
        self.btn_voir_rapport.setObjectName("btn_voir_rapport")
        self.btn_voir_rapport.setFixedHeight(36)
        self.btn_voir_rapport.setVisible(False)
        self.btn_voir_rapport.clicked.connect(self._ouvrir_rapport)
        layout.addWidget(self.btn_voir_rapport)

        return panel

    def _build_center_panel(self):
        panel = QFrame()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)

        img_layout = QHBoxLayout()
        img_layout.setSpacing(10)
        for attr, title in [("img_orig", "Image Originale"), ("img_detect", "Détection / Preview")]:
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

        tl_layout = QHBoxLayout()
        tl_layout.setSpacing(10)
        tl_layout.addWidget(self._build_yolo15_panel())
        tl_layout.addWidget(self._build_yolo29_panel())
        layout.addLayout(tl_layout)

        return panel

    def _build_yolo15_panel(self):
        frame = QFrame()
        frame.setStyleSheet("background-color:#141428;border:1px solid #2a2a40;border-radius:6px;")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        title = QLabel("Telltales YES / NO")
        title.setStyleSheet("font-size:13px;font-weight:bold;color:#e0e0e0;border:none;border-bottom:1px solid #2a2a40;padding-bottom:6px;")
        layout.addWidget(title)

        hdr = QHBoxLayout()
        h1 = QLabel("Telltale détecté")
        h1.setStyleSheet("color:#9999cc;font-size:10px;font-weight:bold;border:none;")
        h2 = QLabel("Résultat")
        h2.setStyleSheet("color:#9999cc;font-size:10px;font-weight:bold;border:none;")
        h2.setAlignment(Qt.AlignRight)
        hdr.addWidget(h1)
        hdr.addStretch()
        hdr.addWidget(h2)
        layout.addLayout(hdr)
        self._add_sep(layout)

        self.yolo15_scroll_content = QWidget()
        self.yolo15_scroll_content.setStyleSheet("background:transparent;")
        self.yolo15_rows_layout = QVBoxLayout(self.yolo15_scroll_content)
        self.yolo15_rows_layout.setContentsMargins(0, 0, 0, 0)
        self.yolo15_rows_layout.setSpacing(3)
        self.yolo15_rows_layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(self.yolo15_scroll_content)
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(150)
        layout.addWidget(scroll)

        self.yolo15_empty_lbl = QLabel("⏳  En attente de détection...")
        self.yolo15_empty_lbl.setStyleSheet("color:#555577;font-size:11px;border:none;padding:8px 0;")
        self.yolo15_empty_lbl.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.yolo15_empty_lbl)

        self._yolo15_row_widgets = {}
        layout.addStretch()
        return frame

    def _build_yolo29_panel(self):
        frame = QFrame()
        frame.setStyleSheet("background-color:#141428;border:1px solid #2a2a40;border-radius:6px;")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        title = QLabel("Telltales Détectés")
        title.setStyleSheet("font-size:13px;font-weight:bold;color:#e0e0e0;border:none;border-bottom:1px solid #2a2a40;padding-bottom:6px;")
        layout.addWidget(title)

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

        self.yolo29_scroll_content = QWidget()
        self.yolo29_scroll_content.setStyleSheet("background:transparent;")
        self.yolo29_rows_layout = QVBoxLayout(self.yolo29_scroll_content)
        self.yolo29_rows_layout.setContentsMargins(0, 0, 0, 0)
        self.yolo29_rows_layout.setSpacing(3)
        self.yolo29_rows_layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(self.yolo29_scroll_content)
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(150)
        layout.addWidget(scroll)

        self.yolo29_empty_lbl = QLabel("⏳  En attente de détection...")
        self.yolo29_empty_lbl.setStyleSheet("color:#555577;font-size:11px;border:none;padding:8px 0;")
        self.yolo29_empty_lbl.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.yolo29_empty_lbl)

        self._yolo29_row_widgets = {}
        layout.addStretch()
        return frame

    def _build_right_panel(self):
        panel = QFrame()
        panel.setObjectName("right_panel")
        panel.setFixedWidth(240)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        lbl_title = QLabel("Résultats Détection")
        lbl_title.setStyleSheet("font-size:14px;font-weight:bold;color:#e0e0e0;")
        layout.addWidget(lbl_title)

        h = QHBoxLayout()
        h.addWidget(self._slbl("Telltales Détectés :"))
        yn = QLabel("✓")
        yn.setStyleSheet("color:#9999cc;font-size:10px;")
        yn.setAlignment(Qt.AlignRight)
        h.addWidget(yn)
        layout.addLayout(h)

        self.right_scroll_content = QWidget()
        self.right_scroll_content.setStyleSheet("background:transparent;")
        self.right_rows_layout = QVBoxLayout(self.right_scroll_content)
        self.right_rows_layout.setContentsMargins(0, 0, 0, 0)
        self.right_rows_layout.setSpacing(4)
        self.right_rows_layout.addStretch()

        scroll_right = QScrollArea()
        scroll_right.setWidget(self.right_scroll_content)
        scroll_right.setWidgetResizable(True)
        scroll_right.setMaximumHeight(150)
        layout.addWidget(scroll_right)

        self.right_empty_lbl = QLabel("Aucun telltale détecté")
        self.right_empty_lbl.setStyleSheet(
            "color:#555577;font-size:11px;border:none;padding:8px 0;font-style:italic;"
        )
        self.right_empty_lbl.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.right_empty_lbl)

        self._right_row_widgets = {}
        self._add_sep(layout)

        self.lbl_msg_detected_title = self._slbl("MESSAGE DÉTECTÉ :")
        layout.addWidget(self.lbl_msg_detected_title)

        self.ocr_label = QLabel("—")
        self.ocr_label.setStyleSheet(
            "background-color:#f0f0f5;color:#1a1a2e;border-radius:4px;padding:8px 10px;font-weight:bold;font-size:13px;"
        )
        self.ocr_label.setWordWrap(True)
        layout.addWidget(self.ocr_label)

        self._on_mode_changed(0)

        self._add_sep(layout)
        layout.addWidget(self._slbl("STATUT GLOBAL :"))

        self.status_frame = QFrame()
        self.status_frame.setStyleSheet(
            "background-color:#252540;border:2px solid #444466;border-radius:8px;padding:4px;"
        )
        sf = QVBoxLayout(self.status_frame)
        sf.setContentsMargins(6, 6, 6, 6)
        sf.setSpacing(2)

        self.lbl_statut_top = QLabel("STATUT")
        self.lbl_statut_top.setAlignment(Qt.AlignCenter)
        self.lbl_statut_top.setStyleSheet(
            "color:#9999cc;font-size:11px;font-weight:bold;letter-spacing:2px;border:none;"
        )
        self.lbl_statut_val = QLabel("EN ATTENTE")
        self.lbl_statut_val.setAlignment(Qt.AlignCenter)
        self.lbl_statut_val.setStyleSheet(
            "color:#aaaaaa;font-size:18px;font-weight:bold;letter-spacing:2px;border:none;"
        )
        sf.addWidget(self.lbl_statut_top)
        sf.addWidget(self.lbl_statut_val)
        layout.addWidget(self.status_frame)

        layout.addStretch()
        return panel

    def _stop_preview_if_running(self):
        if self.preview_thread and self.preview_thread.isRunning():
            self.preview_thread.stop()
            self.preview_thread.wait(2000)
        self.preview_thread = None

    def _on_load_video(self):
        self._stop_preview_if_running()
        if self.detection_thread and self.detection_thread.isRunning():
            QMessageBox.warning(self, "Test en cours", "Arrêtez d'abord le test en cours.")
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Choisir une vidéo",
            "",
            "Videos (*.mp4 *.avi *.mov *.mkv *.wmv);;Tous les fichiers (*.*)"
        )
        if not file_path:
            return

        self._video_path = file_path
        self._source_type = "video"
        self.lbl_source.setText(f"Source : Vidéo\n{os.path.basename(file_path)}")
        QMessageBox.information(self, "Vidéo chargée", f"Vidéo sélectionnée :\n{file_path}")

    def _on_use_camera_source(self):
        self._source_type = "camera"
        self.lbl_source.setText("Source : Caméra")
        QMessageBox.information(self, "Source caméra", "La source active est maintenant la caméra.")

    def _on_preview_camera(self):
        if self.detection_thread and self.detection_thread.isRunning():
            QMessageBox.warning(self, "Test en cours", "Arrêtez d'abord le test avant la prévisualisation.")
            return

        self._stop_preview_if_running()

        source_type = self._source_type
        source_path = self._video_path if source_type == "video" else None

        self.preview_thread = VideoPreviewThread(
            source_type=source_type,
            source_path=source_path,
            camera_index=self._camera_index,
            zone_ratios=self._get_zone_ratios()
        )
        self.preview_thread.frame_ready.connect(self._on_frame_ready)
        self.preview_thread.error_signal.connect(self._on_error)
        self.preview_thread.start()

        src_txt = "la caméra" if source_type == "camera" else "la vidéo"
        QMessageBox.information(
            self,
            "Prévisualisation",
            f"Prévisualisation lancée avec {src_txt}.\nVérifiez maintenant le cadrage du cluster."
        )

    def _on_mode_changed(self, index):
        show_message = (index in [1, 2])
        self.lbl_msg_detected_title.setVisible(show_message)
        self.ocr_label.setVisible(show_message)

        if not show_message:
            self.ocr_label.setText("—")

        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.set_mode(self._get_selected_mode())

    def _on_zone_changed(self, zone_name: str):
        self._current_zone = zone_name
        self.lbl_zone_active.setText(f"● Zone : {zone_name}")

        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.set_zone_ratios(self._get_zone_ratios())

        if self.preview_thread and self.preview_thread.isRunning():
            self.preview_thread.set_zone_ratios(self._get_zone_ratios())

    def _get_zone_ratios(self) -> tuple:
        return ZONE_COORDS.get(self._current_zone, (0.0, 0.0, 1.0, 1.0))

    def _clear_results_ui(self):
        self.yolo15_empty_lbl.setVisible(True)
        self.yolo29_empty_lbl.setVisible(True)
        self.right_empty_lbl.setVisible(True)
        self.ocr_label.setText("—")

        for store, layout in [
            (self._yolo15_row_widgets, self.yolo15_rows_layout),
            (self._yolo29_row_widgets, self.yolo29_rows_layout),
            (self._right_row_widgets, self.right_rows_layout),
        ]:
            for lbl in list(store.keys()):
                w = store.pop(lbl)
                layout.removeWidget(w)
                w.deleteLater()

    def _on_yolo15_update(self, results: dict):
        detected = {lbl: d for lbl, d in results.items() if d["detected"]}

        for lbl in list(self._yolo15_row_widgets.keys()):
            if lbl not in detected:
                w = self._yolo15_row_widgets.pop(lbl)
                self.yolo15_rows_layout.removeWidget(w)
                w.deleteLater()

        if not detected:
            self.yolo15_empty_lbl.setVisible(True)
            return

        self.yolo15_empty_lbl.setVisible(False)
        for lbl in detected:
            if lbl not in self._yolo15_row_widgets:
                row_widget = self._make_yolo15_row(lbl)
                count = self.yolo15_rows_layout.count()
                self.yolo15_rows_layout.insertWidget(count - 1, row_widget)
                self._yolo15_row_widgets[lbl] = row_widget

        nb_yes = len(detected)
        total = max(len(results), 1)
        if nb_yes == 0:
            self._maj_statut("OK", "#33ff77", "#0a3a1a", "#28a745")
        elif nb_yes <= total // 2:
            self._maj_statut("WARNING", "#ffcc00", "#4a3a00", "#ffc107")
        else:
            self._maj_statut("CRITICAL", "#ff3333", "#5a0a0a", "#dc3545")

    def _make_yolo15_row(self, label: str) -> QWidget:
        row_w = QWidget()
        row_w.setStyleSheet("background-color:#1e1e38;border-radius:4px;border:1px solid #2a2a46;")
        row_l = QHBoxLayout(row_w)
        row_l.setContentsMargins(8, 4, 8, 4)
        row_l.setSpacing(6)

        icon = QLabel("◉")
        icon.setStyleSheet("color:#28a745;font-size:12px;border:none;")
        icon.setFixedWidth(16)
        row_l.addWidget(icon)

        name_lbl = QLabel(label)
        name_lbl.setStyleSheet("color:#ddddff;font-size:11px;font-weight:bold;border:none;")
        row_l.addWidget(name_lbl)
        row_l.addStretch()

        badge = QLabel("YES")
        badge.setStyleSheet(
            "background-color:#28a745;color:white;border-radius:3px;padding:2px 8px;font-size:10px;font-weight:bold;border:none;"
        )
        row_l.addWidget(badge)
        return row_w

    def _on_yolo29_update(self, data: dict):
        if not data:
            self.yolo29_empty_lbl.setVisible(True)
            for lbl in list(self._yolo29_row_widgets.keys()):
                w = self._yolo29_row_widgets.pop(lbl)
                self.yolo29_rows_layout.removeWidget(w)
                w.deleteLater()
            self._update_right_panel({})
            return

        self.yolo29_empty_lbl.setVisible(False)

        for lbl, info in data.items():
            color = TELLTALE_COLORS[info["color_index"]]
            dur = info["duration"]
            conf = info["avg_conf"]

            if lbl not in self._yolo29_row_widgets:
                row_widget = self._make_yolo29_row(lbl, color, dur, conf)
                count = self.yolo29_rows_layout.count()
                self.yolo29_rows_layout.insertWidget(count - 1, row_widget)
                self._yolo29_row_widgets[lbl] = row_widget
            else:
                row_w = self._yolo29_row_widgets[lbl]
                dur_lbl = row_w.findChild(QLabel, f"dur_{lbl}")
                conf_lbl = row_w.findChild(QLabel, f"conf_{lbl}")
                if dur_lbl:
                    dur_lbl.setText(f"{dur:.1f}s")
                if conf_lbl:
                    conf_lbl.setText(f"{conf:.1f}%")

        self._update_right_panel(data)

    def _make_yolo29_row(self, label: str, color: str, duration: float, conf: float) -> QWidget:
        row_w = QWidget()
        row_w.setStyleSheet("background-color:#1e1e38;border-radius:4px;border:1px solid #2a2a46;")
        row_l = QHBoxLayout(row_w)
        row_l.setContentsMargins(8, 4, 8, 4)
        row_l.setSpacing(6)

        dot = QLabel("■")
        dot.setStyleSheet(f"color:{color};font-size:14px;border:none;")
        dot.setFixedWidth(18)
        row_l.addWidget(dot)

        name_lbl = QLabel(label)
        name_lbl.setStyleSheet("color:#ddddff;font-size:11px;font-weight:bold;border:none;")
        row_l.addWidget(name_lbl)
        row_l.addStretch()

        dur_lbl = QLabel(f"{duration:.1f}s")
        dur_lbl.setObjectName(f"dur_{label}")
        dur_lbl.setFixedWidth(42)
        dur_lbl.setAlignment(Qt.AlignRight)
        dur_lbl.setStyleSheet("color:#aaaacc;font-size:10px;border:none;")
        row_l.addWidget(dur_lbl)

        conf_lbl = QLabel(f"{conf:.1f}%")
        conf_lbl.setObjectName(f"conf_{label}")
        conf_lbl.setFixedWidth(42)
        conf_lbl.setAlignment(Qt.AlignRight)
        conf_lbl.setStyleSheet(f"color:{color};font-size:10px;font-weight:bold;border:none;")
        row_l.addWidget(conf_lbl)

        return row_w

    def _update_right_panel(self, data: dict):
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
        row_w = QWidget()
        row_w.setStyleSheet("background-color:#1e1e38;border-radius:4px;border:1px solid #2a2a46;")
        row_l = QHBoxLayout(row_w)
        row_l.setContentsMargins(8, 4, 8, 4)
        row_l.setSpacing(6)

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
            "background-color:#28a745;color:white;border-radius:3px;padding:2px 6px;font-size:11px;font-weight:bold;border:none;"
        )
        row_l.addWidget(check)
        return row_w

    def _on_lancer_test(self):
        if self.detection_thread and self.detection_thread.isRunning():
            QMessageBox.information(self, "Déjà en cours", "Le test est déjà en cours.")
            return

        self._stop_preview_if_running()
        self._clear_results_ui()

        mode = self._get_selected_mode()
        source_path = self._video_path if self._source_type == "video" else None

        if self._source_type == "video" and not source_path:
            QMessageBox.warning(self, "Vidéo manquante", "Chargez d'abord une vidéo.")
            return

        self.btn_lancer.setEnabled(False)
        self.btn_lancer.setText("Test en cours...")
        self.btn_stop_test.setVisible(True)
        self.btn_voir_rapport.setVisible(False)
        self._maj_statut("EN COURS", "#ffc107", "#4a3a00", "#ffc107")

        self.detection_thread = DetectionThread(
            mode=mode,
            zone_ratios=self._get_zone_ratios(),
            source_type=self._source_type,
            source_path=source_path,
            camera_index=self._camera_index
        )
        self.detection_thread.frame_ready.connect(self._on_frame_ready)
        self.detection_thread.yolo15_update.connect(self._on_yolo15_update)
        self.detection_thread.yolo29_update.connect(self._on_yolo29_update)
        self.detection_thread.ocr_update.connect(self._on_ocr_update)
        self.detection_thread.test_finished.connect(self._on_test_finished)
        self.detection_thread.error_signal.connect(self._on_error)
        self.detection_thread.start()

    def _arreter_detection(self):
        self._stop_preview_if_running()

        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.stop()
            self.btn_stop_test.setVisible(False)
            self.btn_lancer.setText("Sauvegarde...")

    def _on_frame_ready(self, q_orig: QImage, q_disp: QImage):
        self._show_qimage(self.img_orig, q_orig)
        self._show_qimage(self.img_detect, q_disp)

    def _on_ocr_update(self, text: str):
        if self.combo.currentIndex() in [1, 2]:
            self.ocr_label.setText(text if text else "—")

    def _on_test_finished(self, report_path: str):
        self._last_report_path = report_path
        self.btn_lancer.setEnabled(True)
        self.btn_lancer.setText("Lancer Test")
        self.btn_stop_test.setVisible(False)
        self.btn_voir_rapport.setVisible(True)
        QMessageBox.information(
            self, "✅ Test terminé",
            f"Rapport Excel généré :\n{report_path}"
        )

    def _on_error(self, msg: str):
        self.btn_lancer.setEnabled(True)
        self.btn_lancer.setText("Lancer Test")
        self.btn_stop_test.setVisible(False)
        QMessageBox.critical(self, "❌ Erreur", msg)

    def _ouvrir_rapport(self):
        if not self._last_report_path or not os.path.exists(self._last_report_path):
            QMessageBox.warning(self, "Rapport introuvable",
                                "Aucun rapport disponible.\nLancez d'abord un test.")
            return

        import subprocess
        try:
            if sys.platform == "win32":
                os.startfile(self._last_report_path)
            elif sys.platform == "darwin":
                subprocess.call(["open", self._last_report_path])
            else:
                subprocess.call(["xdg-open", self._last_report_path])
        except Exception as e:
            QMessageBox.critical(self, "Erreur", f"Impossible d'ouvrir le rapport :\n{e}")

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
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color:#2a2a40;background-color:#2a2a40;border:none;max-height:1px;")
        layout.addWidget(sep)

    def closeEvent(self, event):
        self._stop_preview_if_running()
        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.stop()
            self.detection_thread.wait(3000)
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = SEATClusterTool()
    win.show()
    sys.exit(app.exec())