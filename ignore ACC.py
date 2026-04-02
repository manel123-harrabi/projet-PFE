import cv2
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from ultralytics import YOLO
from openpyxl import Workbook
from openpyxl.drawing.image import Image

# --------------------------------------------------
# MODELE
# --------------------------------------------------
MODEL_PATH = r"C:\Users\pc\Desktop\cluster_computer_vision\best_telltale_aug_final.pt"
model = YOLO(MODEL_PATH)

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
ICON_FOLDER = r"C:\Users\pc\Desktop\cluster_computer_vision\telltale_icons"  # ✅ AJOUT

os.makedirs(IMAGE_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

detections = {}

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
    """Cherche l'icône du telltale dans le dossier telltale_icons"""
    extensions = [".png", ".jpg", ".jpeg", ".bmp"]
    for ext in extensions:
        path = os.path.join(ICON_FOLDER, f"{label}{ext}")
        if os.path.exists(path):
            return path
    return None  # si pas trouvé


def create_histogram(labels, starts, ends, path):
    if len(labels) == 0:
        return

    # Tri par ordre d'apparition (start time)
    data = sorted(zip(starts, labels, ends), key=lambda x: x[0])
    starts_sorted, labels_sorted, ends_sorted = zip(*data)

    durations = [e - s for s, e in zip(starts_sorted, ends_sorted)]

    fig, ax = plt.subplots(figsize=(14, max(6, len(labels_sorted) * 0.6)))

    colors = plt.cm.tab20.colors  # couleurs distinctes par telltale

    for i, (label, start, duration) in enumerate(zip(labels_sorted, starts_sorted, durations)):
        color = colors[i % len(colors)]
        ax.barh(i, duration, left=start, color=color, edgecolor='black', linewidth=0.5)

        # Affiche le label à l'intérieur de la barre
        ax.text(start + duration / 2, i, label,
                ha='center', va='center',
                fontsize=7, fontweight='bold', color='white')

    ax.set_yticks(range(len(labels_sorted)))
    ax.set_yticklabels(labels_sorted, fontsize=8)
    ax.set_xlabel("Time (s)", fontsize=10)
    ax.set_title("Telltales Timeline (Sequential)", fontsize=13, fontweight='bold')
    ax.xaxis.grid(True, linestyle='--', alpha=0.5)

    # Annotations start/end sur chaque barre
    for i, (start, end) in enumerate(zip(starts_sorted, ends_sorted)):
        ax.text(start, i + 0.35, f"{start:.1f}s", fontsize=6, color='gray')
        ax.text(end, i + 0.35, f"{end:.1f}s", fontsize=6, color='gray')

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# --------------------------------------------------
# WEBCAM
# --------------------------------------------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

print("Press 'q' to quit")

start_global = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Webcam non détectée")
        break

    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
    display = frame.copy()

    results = model.track(frame, conf=CONF_THRESHOLD, persist=True, verbose=False)[0]

    if results.boxes is not None:
        boxes = results.boxes.xyxy.cpu().numpy().astype(int)
        classes = results.boxes.cls.cpu().numpy().astype(int)
        confs = results.boxes.conf.cpu().numpy()

        for (x1, y1, x2, y2), cls, conf in zip(boxes, classes, confs):

            label = model.names[int(cls)]

            if label in IGNORED_LABELS:
                continue

            crop = frame[y1:y2, x1:x2]
            processed = enhance_telltale(crop)

            if processed is None:
                continue

            now = time.time()

            if label not in detections:
                path = os.path.join(IMAGE_FOLDER, f"{label}_{int(now)}.png")
                cv2.imwrite(path, processed)

                detections[label] = {
                    "first": now,
                    "last": now,
                    "conf": [float(conf)],
                    "image": path
                }
            else:
                detections[label]["last"] = now
                detections[label]["conf"].append(float(conf))

            # affichage bbox
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display, f"{label} {conf:.2f}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Telltale Detection", display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# --------------------------------------------------
# EXCEL
# --------------------------------------------------
wb = Workbook()
ws = wb.active

headers = [
    "Label", "First Seen", "Last Seen",
    "Duration", "Avg Confidence",
    "Start(s)", "End(s)", "Image"
]
ws.append(headers)

timeline_labels = []
timeline_starts = []
timeline_ends = []

row_index = 2

for label, data in detections.items():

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

    # ✅ Utilise l'icône du dossier telltale_icons en priorité
    icon_path = get_icon_path(label)
    image_to_use = icon_path if icon_path else data["image"]  # fallback = webcam

    img = Image(image_to_use)
    img.width = 120
    img.height = 120

    ws.row_dimensions[row_index].height = 95
    ws.add_image(img, f"H{row_index}")

    timeline_labels.append(label)
    timeline_starts.append(start_s)
    timeline_ends.append(end_s)

    row_index += 1

# --------------------------------------------------
# HISTOGRAMME
# --------------------------------------------------
if len(timeline_labels) > 0:
    hist_path = os.path.join(REPORT_FOLDER, "timeline.png")

    create_histogram(
        timeline_labels,
        timeline_starts,
        timeline_ends,
        hist_path
    )

    img = Image(hist_path)
    img.width = 900
    img.height = 450
    ws.add_image(img, "J2")

# --------------------------------------------------
# SAVE
# --------------------------------------------------
report_path = os.path.join(
    REPORT_FOLDER,
    f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
)

wb.save(report_path)

print("✅ Rapport généré :", report_path)