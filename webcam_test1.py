import cv2
import os
import time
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
CONF_THRESHOLD = 0.15
PADDING = 0.12

# dossiers
IMAGE_FOLDER = "detected_symbols"
REPORT_FOLDER = "reports"

os.makedirs(IMAGE_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

# --------------------------------------------------
# PREPARATION DU FICHIER EXCEL
# --------------------------------------------------
wb = Workbook()
ws = wb.active
ws.title = "Telltales Report"

headers = ["Label", "First Seen", "Last Seen", "Duration (s)", "Avg Confidence", "Image"]
ws.append(headers)

# largeur colonne image
ws.column_dimensions["F"].width = 30

row_index = 2

# dictionnaire pour stocker les detections
detections = {}

# --------------------------------------------------
# DEMARRAGE WEBCAM
# --------------------------------------------------
cap = cv2.VideoCapture(0)

print("Press 'q' to stop webcam...")

while True:

    ret, frame = cap.read()
    if not ret:
        break

    result = model.track(frame, conf=CONF_THRESHOLD, persist=True, verbose=False)[0]
    display = frame.copy()

    if result.boxes is not None and len(result.boxes) > 0:

        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()

        H, W = display.shape[:2]

        for (x1, y1, x2, y2), cls, conf in zip(boxes, classes, confidences):

            label = model.names[int(cls)]

            bw = x2 - x1
            bh = y2 - y1

            # padding autour du symbole
            x1p = max(0, int(x1 - PADDING * bw))
            y1p = max(0, int(y1 - PADDING * bh))
            x2p = min(W - 1, int(x2 + PADDING * bw))
            y2p = min(H - 1, int(y2 + PADDING * bh))

            crop = display[y1p:y2p, x1p:x2p]

            # agrandir l'image pour Excel
            if crop.size > 0:
                crop = cv2.resize(crop, (200, 200), interpolation=cv2.INTER_CUBIC)

            current_time = time.time()

            # premiere detection
            if label not in detections:

                image_path = f"{IMAGE_FOLDER}/{label}_{int(current_time)}.png"
                cv2.imwrite(image_path, crop)

                detections[label] = {
                    "first": current_time,
                    "last": current_time,
                    "conf": [conf],
                    "image": image_path
                }

            else:

                detections[label]["last"] = current_time
                detections[label]["conf"].append(conf)

            # affichage detection
            cv2.rectangle(display, (x1p, y1p), (x2p, y2p), (0,255,0), 2)
            cv2.putText(display,
                        f"{label} {conf:.2f}",
                        (x1p, max(20, y1p - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0,255,0),
                        2)

    cv2.imshow("Telltale Detection", display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# --------------------------------------------------
# GENERATION RAPPORT EXCEL
# --------------------------------------------------

for label, data in detections.items():

    first_seen = datetime.fromtimestamp(data["first"])
    last_seen = datetime.fromtimestamp(data["last"])

    duration = data["last"] - data["first"]
    avg_conf = sum(data["conf"]) / len(data["conf"])

    ws.cell(row=row_index, column=1).value = label
    ws.cell(row=row_index, column=2).value = str(first_seen)
    ws.cell(row=row_index, column=3).value = str(last_seen)
    ws.cell(row=row_index, column=4).value = round(duration, 2)
    ws.cell(row=row_index, column=5).value = round(avg_conf, 2)

    # inserer image
    img = Image(data["image"])
    img.width = 150
    img.height = 150

    ws.row_dimensions[row_index].height = 120
    ws.add_image(img, f"F{row_index}")

    row_index += 1

# sauvegarde rapport avec timestamp
report_name = f"{REPORT_FOLDER}/telltales_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
wb.save(report_name)

print("✅ Rapport Excel généré :", report_name)