import cv2
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from ultralytics import YOLO
from openpyxl import Workbook
from openpyxl.drawing.image import Image
from openpyxl.styles import Font, PatternFill, Alignment
from paddleocr import PaddleOCR
from collections import deque, Counter
from difflib import SequenceMatcher

# --------------------------------------------------
# MODELES
# --------------------------------------------------
MODEL_PATH = r"C:\Users\pc\Desktop\cluster_computer_vision\best_telltale_aug_final.pt"
MODEL_PATH_15 = r"C:\Users\pc\Desktop\cluster_computer_vision\best_15_telltales .pt"

model = YOLO(MODEL_PATH)
model_15 = YOLO(MODEL_PATH_15)

# --------------------------------------------------
# PARAMETRES
# --------------------------------------------------
CONF_THRESHOLD = 0.25
AVG_CONF_THRESHOLD = 0.5

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

IGNORED_LABELS = {"ACC", "ACC-2", "ACC_2", "ACC2"}

IMAGE_FOLDER = "detected_symbols"
REPORT_FOLDER = "reports"
ICON_FOLDER = r"C:\Users\pc\Desktop\cluster_computer_vision\telltale_icons"

os.makedirs(IMAGE_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

# Détections modèle 1 (original)
detections = {}

# Détections modèle 2 (best_15_telltales)
detections_15 = {}

# --------------------------------------------------
# OCR - PARAMETRES
# --------------------------------------------------
ocr_history = deque(maxlen=8)
ocr_interval = 0.25
last_ocr_time = 0
stable_text = ""
ocr_detections = {}
MIN_MSG_LENGTH = 10

ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)

# --------------------------------------------------
# FONCTIONS
# --------------------------------------------------
def enhance_telltale(crop, size=220):
    if crop is None or crop.size == 0:
        return None
    den = cv2.bilateralFilter(crop, 5, 40, 40)
    blur = cv2.GaussianBlur(den, (0, 0), 1.2)
    sharp = cv2.addWeighted(den, 1.6, blur, -0.6, 0)
    return cv2.resize(sharp, (size, size))


def get_icon_path(label):
    extensions = [".png", ".jpg", ".jpeg", ".bmp"]
    for ext in extensions:
        path = os.path.join(ICON_FOLDER, f"{label}{ext}")
        if os.path.exists(path):
            return path
    return None


def most_common_text(texts):
    texts = [t for t in texts if t.strip()]
    if not texts:
        return ""
    return Counter(texts).most_common(1)[0][0]


def extract_text_from_paddle(result):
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


def is_valid_message(text):
    if len(text) < MIN_MSG_LENGTH:
        return False
    words = text.split()
    if len(words) < 3:
        return False
    alpha_chars = sum(c.isalpha() for c in text)
    if alpha_chars < 6:
        return False
    return True


def similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()


def register_ocr_message(stable_text, now):
    best_match = None
    best_score = 0

    for existing_msg in list(ocr_detections.keys()):
        if existing_msg in stable_text or stable_text in existing_msg:
            score = 1.0
        else:
            score = similarity(stable_text, existing_msg)

        if score > best_score:
            best_score = score
            best_match = existing_msg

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


def run_yolo_detection(frame, model_used, detections_dict, bbox_color):
    """
    Fonction générique pour faire tourner un modèle YOLO sur une frame.
    Utilisée pour model ET model_15.
    """
    results = model_used.track(frame, conf=CONF_THRESHOLD, persist=True, verbose=False)[0]

    if results.boxes is not None:
        boxes = results.boxes.xyxy.cpu().numpy().astype(int)
        classes = results.boxes.cls.cpu().numpy().astype(int)
        confs = results.boxes.conf.cpu().numpy()

        for (x1, y1, x2, y2), cls, conf in zip(boxes, classes, confs):
            label = model_used.names[int(cls)]

            if label in IGNORED_LABELS:
                continue

            crop = frame[y1:y2, x1:x2]
            processed = enhance_telltale(crop)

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

            cv2.rectangle(frame, (x1, y1), (x2, y2), bbox_color, 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, bbox_color, 2)


def create_histogram(labels, starts, ends, path, title="Timeline (Sequential)"):
    if len(labels) == 0:
        return

    data = sorted(zip(starts, labels, ends), key=lambda x: x[0])
    starts_sorted, labels_sorted, ends_sorted = zip(*data)
    durations = [e - s for s, e in zip(starts_sorted, ends_sorted)]

    fig, ax = plt.subplots(figsize=(14, max(6, len(labels_sorted) * 0.7)))
    colors = plt.cm.tab20.colors

    for i, (label, start, duration) in enumerate(zip(labels_sorted, starts_sorted, durations)):
        color = colors[i % len(colors)]
        ax.barh(i, duration, left=start, color=color, edgecolor='black', linewidth=0.5)

        if duration > 2:
            ax.text(start + duration / 2, i, label,
                    ha='center', va='center',
                    fontsize=7, fontweight='bold', color='white')
        else:
            ax.text(start + duration + 0.3, i, label,
                    ha='left', va='center',
                    fontsize=7, fontweight='bold', color='black')

    ax.set_yticks(range(len(labels_sorted)))
    ax.set_yticklabels(labels_sorted, fontsize=8)
    ax.set_xlabel("Time (s)", fontsize=10)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.xaxis.grid(True, linestyle='--', alpha=0.5)

    for i, (start, end) in enumerate(zip(starts_sorted, ends_sorted)):
        ax.text(start, i + 0.38, f"{start:.1f}s", fontsize=6, color='gray')
        ax.text(end,   i + 0.38, f"{end:.1f}s",   fontsize=6, color='gray')

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def write_telltale_sheet(ws, detections_dict, sheet_title, hist_filename, hist_title):
    """
    Fonction générique pour écrire une feuille Excel de telltales.
    Utilisée pour model ET model_15.
    """
    headers = [
        "Label", "First Seen", "Last Seen",
        "Duration", "Avg Confidence",
        "Start(s)", "End(s)", "Image"
    ]
    ws.append(headers)

    for col in range(1, 9):
        cell = ws.cell(row=1, column=col)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E79")
        cell.alignment = Alignment(horizontal="center", vertical="center")

    ws.row_dimensions[1].height = 25
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 22
    ws.column_dimensions["C"].width = 22
    ws.column_dimensions["D"].width = 12
    ws.column_dimensions["E"].width = 16
    ws.column_dimensions["F"].width = 12
    ws.column_dimensions["G"].width = 12
    ws.column_dimensions["H"].width = 20

    timeline_labels = []
    timeline_starts = []
    timeline_ends = []
    row_index = 2

    for label, data in detections_dict.items():
        avg_conf = sum(data["conf"]) / len(data["conf"])

        if avg_conf < AVG_CONF_THRESHOLD:
            continue

        first = data["first"]
        last = data["last"]
        duration = last - first
        start_s = round(first - start_global, 2)
        end_s = round(last - start_global, 2)

        ws.cell(row=row_index, column=1).value = label
        ws.cell(row=row_index, column=2).value = str(datetime.fromtimestamp(first))
        ws.cell(row=row_index, column=3).value = str(datetime.fromtimestamp(last))
        ws.cell(row=row_index, column=4).value = round(duration, 2)
        ws.cell(row=row_index, column=5).value = round(avg_conf, 2)
        ws.cell(row=row_index, column=6).value = start_s
        ws.cell(row=row_index, column=7).value = end_s

        icon_path = get_icon_path(label)
        image_to_use = icon_path if icon_path else data["image"]

        img = Image(image_to_use)
        img.width = 120
        img.height = 120
        ws.row_dimensions[row_index].height = 95
        ws.add_image(img, f"H{row_index}")

        if row_index % 2 == 0:
            for col in range(1, 8):
                ws.cell(row=row_index, column=col).fill = PatternFill("solid", fgColor="D6E4F0")

        timeline_labels.append(label)
        timeline_starts.append(start_s)
        timeline_ends.append(end_s)

        row_index += 1

    if len(timeline_labels) > 0:
        hist_path = os.path.join(REPORT_FOLDER, hist_filename)
        create_histogram(timeline_labels, timeline_starts, timeline_ends,
                         hist_path, title=hist_title)
        img = Image(hist_path)
        img.width = 900
        img.height = 450
        ws.add_image(img, "J2")


# --------------------------------------------------
# WEBCAM
# --------------------------------------------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

print("Press 'q' to quit")
print(f"Modèle 1 classes : {list(model.names.values())}")
print(f"Modèle 2 classes : {list(model_15.names.values())}")

start_global = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Webcam non détectée")
        break

    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
    display = frame.copy()

    # ------------------------------------------------
    # MODELE 1 — bbox verte
    # ------------------------------------------------
    run_yolo_detection(display, model, detections, (0, 255, 0))

    # ------------------------------------------------
    # MODELE 2 (best_15_telltales) — bbox orange
    # ------------------------------------------------
    run_yolo_detection(display, model_15, detections_15, (0, 165, 255))

    # ------------------------------------------------
    # OCR - détection messages d'alerte
    # ------------------------------------------------
    h, w = frame.shape[:2]
    x1_roi = int(w * 0.25)
    y1_roi = int(h * 0.42)
    x2_roi = int(w * 0.75)
    y2_roi = int(h * 0.65)
    roi = frame[y1_roi:y2_roi, x1_roi:x2_roi]

    cv2.rectangle(display, (x1_roi, y1_roi), (x2_roi, y2_roi), (255, 0, 0), 2)

    now = time.time()
    if roi.size > 0 and now - last_ocr_time >= ocr_interval:
        last_ocr_time = now

        result = ocr.ocr(roi, cls=True)
        detected_text = extract_text_from_paddle(result)

        if detected_text:
            ocr_history.append(detected_text)
            stable_text = most_common_text(ocr_history)

            if is_valid_message(stable_text):
                register_ocr_message(stable_text, now)

    if stable_text:
        text_size = cv2.getTextSize(stable_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        text_x = (display.shape[1] - text_size[0]) // 2
        cv2.putText(display, stable_text, (text_x, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

    # Légende modèles
    cv2.putText(display, "Model 1", (10, FRAME_HEIGHT - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    cv2.putText(display, "Model 2 (15 classes)", (10, FRAME_HEIGHT - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

    cv2.imshow("Telltale + OCR Detection", display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# --------------------------------------------------
# EXCEL
# --------------------------------------------------
wb = Workbook()

# FEUILLE 1 : Telltales modèle 1
ws1 = wb.active
ws1.title = "Telltales Model1"
write_telltale_sheet(
    ws1, detections,
    sheet_title="Telltales Model1",
    hist_filename="timeline_model1.png",
    hist_title="Telltales Timeline - Model 1 (Sequential)"
)

# FEUILLE 2 : Telltales modèle 2 (15 classes)
ws2 = wb.create_sheet(title="Telltales Model2 (15cls)")
write_telltale_sheet(
    ws2, detections_15,
    sheet_title="Telltales Model2 (15cls)",
    hist_filename="timeline_model2_15.png",
    hist_title="Telltales Timeline - Model 2 / 15 Classes (Sequential)"
)

# FEUILLE 3 : Messages OCR
ws3 = wb.create_sheet(title="Alert Messages")

headers_ocr = [
    "Message", "First Seen", "Last Seen", "Duration (s)", "Start(s)", "End(s)"
]
ws3.append(headers_ocr)

for col in range(1, 7):
    cell = ws3.cell(row=1, column=col)
    cell.font = Font(bold=True, color="FFFFFF")
    cell.fill = PatternFill("solid", fgColor="1F4E79")
    cell.alignment = Alignment(horizontal="center", vertical="center")

ws3.row_dimensions[1].height = 25
ws3.column_dimensions["A"].width = 50
ws3.column_dimensions["B"].width = 22
ws3.column_dimensions["C"].width = 22
ws3.column_dimensions["D"].width = 15
ws3.column_dimensions["E"].width = 12
ws3.column_dimensions["F"].width = 12

ocr_timeline_labels = []
ocr_timeline_starts = []
ocr_timeline_ends   = []

row_ocr = 2

for message, data in ocr_detections.items():
    first = data["first"]
    last = data["last"]
    duration = round(last - first, 2)
    start_s = round(first - start_global, 2)
    end_s = round(last - start_global, 2)

    ws3.cell(row=row_ocr, column=1).value = message
    ws3.cell(row=row_ocr, column=2).value = str(datetime.fromtimestamp(first))
    ws3.cell(row=row_ocr, column=3).value = str(datetime.fromtimestamp(last))
    ws3.cell(row=row_ocr, column=4).value = duration
    ws3.cell(row=row_ocr, column=5).value = start_s
    ws3.cell(row=row_ocr, column=6).value = end_s

    if row_ocr % 2 == 0:
        for col in range(1, 7):
            ws3.cell(row=row_ocr, column=col).fill = PatternFill("solid", fgColor="D6E4F0")

    ws3.row_dimensions[row_ocr].height = 20

    ocr_timeline_labels.append(message)
    ocr_timeline_starts.append(start_s)
    ocr_timeline_ends.append(end_s)

    row_ocr += 1

# Histogramme Alert Messages
if len(ocr_timeline_labels) > 0:
    hist_ocr_path = os.path.join(REPORT_FOLDER, "timeline_alerts.png")
    create_histogram(
        ocr_timeline_labels, ocr_timeline_starts, ocr_timeline_ends,
        hist_ocr_path,
        title="Alert Messages Timeline (Sequential)"
    )
    img = Image(hist_ocr_path)
    img.width = 900
    img.height = 450
    ws3.add_image(img, "H2")

# --------------------------------------------------
# SAVE
# --------------------------------------------------
report_path = os.path.join(
    REPORT_FOLDER,
    f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
)

wb.save(report_path)
print("✅ Rapport généré :", report_path)