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
# CHARGEMENT DU MODELE YOLO
# --------------------------------------------------
MODEL_PATH = r"C:\Users\pc\Desktop\cluster_computer_vision\best_telltale_aug_final.pt"
model = YOLO(MODEL_PATH)

# --------------------------------------------------
# PARAMETRES
# --------------------------------------------------
CONF_THRESHOLD = 0.30
PADDING = 0.06
EXPORT_SIZE = 220
MIN_BOX_SIZE = 18

# taille plus petite de la frame pour réduire les erreurs
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# dossiers
IMAGE_FOLDER = "detected_symbols"
REPORT_FOLDER = "reports"
ICON_FOLDER = "telltale_icons"

os.makedirs(IMAGE_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)
os.makedirs(ICON_FOLDER, exist_ok=True)

# --------------------------------------------------
# PREPARATION DU FICHIER EXCEL
# --------------------------------------------------
wb = Workbook()
ws = wb.active
ws.title = "Telltales Report"

headers = [
    "Label",
    "First Seen",
    "Last Seen",
    "Duration (s)",
    "Avg Confidence",
    "Start Time (s)",
    "End Time (s)",
    "Image"
]
ws.append(headers)

ws.column_dimensions["A"].width = 28
ws.column_dimensions["B"].width = 24
ws.column_dimensions["C"].width = 24
ws.column_dimensions["D"].width = 14
ws.column_dimensions["E"].width = 16
ws.column_dimensions["F"].width = 16
ws.column_dimensions["G"].width = 16
ws.column_dimensions["H"].width = 28

row_index = 2
detections = {}

# --------------------------------------------------
# FONCTIONS UTILES
# --------------------------------------------------
def variance_of_laplacian(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def enhance_telltale(crop, output_size=220):
    if crop is None or crop.size == 0:
        return None

    h, w = crop.shape[:2]
    if h < 5 or w < 5:
        return None

    den = cv2.bilateralFilter(crop, 5, 40, 40)
    blur = cv2.GaussianBlur(den, (0, 0), 1.2)
    sharp = cv2.addWeighted(den, 1.6, blur, -0.6, 0)

    h, w = sharp.shape[:2]
    scale = min((output_size - 20) / w, (output_size - 20) / h)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    resized = cv2.resize(sharp, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((output_size, output_size, 3), dtype=np.uint8)

    x = (output_size - new_w) // 2
    y = (output_size - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized

    return canvas


def get_crop(frame, x1, y1, x2, y2, padding=0.06):
    H, W = frame.shape[:2]

    bw = x2 - x1
    bh = y2 - y1

    x1p = max(0, int(x1 - padding * bw))
    y1p = max(0, int(y1 - padding * bh))
    x2p = min(W - 1, int(x2 + padding * bw))
    y2p = min(H - 1, int(y2 + padding * bh))

    crop = frame[y1p:y2p, x1p:x2p]
    return crop, (x1p, y1p, x2p, y2p)


def quality_score(crop, conf):
    if crop is None or crop.size == 0:
        return 0

    h, w = crop.shape[:2]
    sharpness = variance_of_laplacian(crop)
    area = h * w

    score = (float(conf) * 100) + (sharpness * 0.15) + (area * 0.002)
    return score


def create_temporal_histogram(labels, start_times, end_times, output_path):
    if len(labels) == 0:
        return None

    durations = [end - start for start, end in zip(start_times, end_times)]

    plt.figure(figsize=(12, 6))

    y_pos = np.arange(len(labels))
    plt.barh(y_pos, durations, left=start_times)

    plt.yticks(y_pos, labels)
    plt.xlabel("Time (s)")
    plt.title("Temporal Histogram (Telltales Timeline)")

    for i, (start, end) in enumerate(zip(start_times, end_times)):
        plt.text(start, i, f" {start:.2f}s", va="center", ha="left")
        plt.text(end, i, f" {end:.2f}s", va="center", ha="left")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()

    return output_path


# --------------------------------------------------
# DEMARRAGE WEBCAM
# --------------------------------------------------
cap = cv2.VideoCapture(0)

# résolution réduite
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

print("Press 'q' to stop webcam...")

test_start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # resize forcé pour stabiliser la taille d'entrée
    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

    result = model.track(frame, conf=CONF_THRESHOLD, persist=True, verbose=False)[0]
    display = frame.copy()

    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()

        for (x1, y1, x2, y2), cls, conf in zip(boxes, classes, confidences):
            label = model.names[int(cls)]

            bw = x2 - x1
            bh = y2 - y1

            if bw < MIN_BOX_SIZE or bh < MIN_BOX_SIZE:
                continue

            crop_raw, (x1p, y1p, x2p, y2p) = get_crop(frame, x1, y1, x2, y2, PADDING)

            if crop_raw is None or crop_raw.size == 0:
                continue

            score = quality_score(crop_raw, conf)
            processed_crop = enhance_telltale(crop_raw, EXPORT_SIZE)

            if processed_crop is None:
                continue

            current_time = time.time()

            if label not in detections:
                image_path = os.path.join(IMAGE_FOLDER, f"{label}_{int(current_time)}.png")
                cv2.imwrite(image_path, processed_crop)

                detections[label] = {
                    "first": current_time,
                    "last": current_time,
                    "conf": [float(conf)],
                    "image": image_path,
                    "best_score": score
                }
            else:
                detections[label]["last"] = current_time
                detections[label]["conf"].append(float(conf))

                if score > detections[label]["best_score"]:
                    image_path = detections[label]["image"]
                    cv2.imwrite(image_path, processed_crop)
                    detections[label]["best_score"] = score

            cv2.rectangle(display, (x1p, y1p), (x2p, y2p), (0, 255, 0), 2)
            cv2.putText(
                display,
                f"{label} {conf:.2f}",
                (x1p, max(20, y1p - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

    cv2.imshow("Telltale Detection", display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# --------------------------------------------------
# GENERATION RAPPORT EXCEL
# --------------------------------------------------
timeline_labels = []
timeline_starts = []
timeline_ends = []

for label, data in detections.items():
    first_seen = datetime.fromtimestamp(data["first"])
    last_seen = datetime.fromtimestamp(data["last"])
    duration = data["last"] - data["first"]
    avg_conf = sum(data["conf"]) / len(data["conf"])

    start_time_s = round(data["first"] - test_start_time, 2)
    end_time_s = round(data["last"] - test_start_time, 2)

    timeline_labels.append(label)
    timeline_starts.append(start_time_s)
    timeline_ends.append(end_time_s)

    ws.cell(row=row_index, column=1).value = label
    ws.cell(row=row_index, column=2).value = str(first_seen)
    ws.cell(row=row_index, column=3).value = str(last_seen)
    ws.cell(row=row_index, column=4).value = round(duration, 2)
    ws.cell(row=row_index, column=5).value = round(avg_conf, 2)
    ws.cell(row=row_index, column=6).value = start_time_s
    ws.cell(row=row_index, column=7).value = end_time_s

    icon_path_jpg = os.path.join(ICON_FOLDER, f"{label}.jpg")
    icon_path_png = os.path.join(ICON_FOLDER, f"{label}.png")

    if os.path.exists(icon_path_jpg):
        img = Image(icon_path_jpg)
    elif os.path.exists(icon_path_png):
        img = Image(icon_path_png)
    else:
        img = Image(data["image"])

    img.width = 120
    img.height = 120

    ws.row_dimensions[row_index].height = 95
    ws.add_image(img, f"H{row_index}")

    row_index += 1

# --------------------------------------------------
# AJOUT HISTOGRAMME TEMPOREL DANS EXCEL
# --------------------------------------------------
if len(timeline_labels) > 0:
    timeline_path = os.path.join(
        REPORT_FOLDER,
        f"temporal_histogram_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    )

    create_temporal_histogram(
        timeline_labels,
        timeline_starts,
        timeline_ends,
        timeline_path
    )

    timeline_img = Image(timeline_path)
    timeline_img.width = 900
    timeline_img.height = 450
    ws.add_image(timeline_img, "J2")

report_name = os.path.join(
    REPORT_FOLDER,
    f"telltales_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
)
wb.save(report_name)

print("✅ Rapport Excel généré :", report_name)