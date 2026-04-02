from ultralytics import YOLO
import cv2
import os
import pandas as pd
from datetime import datetime

# ====== CONFIG ======
MODEL_PATH = r"C:\Users\pc\Desktop\cluster_computer_vision\cluster_computer_vis\best_telltale_v2.pt"
CONFIDENCE_THRESHOLD = 0.4
DURATION_THRESHOLD = 2.0  # secondes
MISSING_GRACE = 0.6       # tolérance disparition (anti-flicker)
# ====================
# ====================

if not os.path.exists(MODEL_PATH):
    print("❌ best_telltale_v2.pt introuvable dans le dossier.")
    raise SystemExit

model = YOLO(MODEL_PATH)
print("✅ Modèle chargé")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("❌ Impossible d'ouvrir la webcam")
    raise SystemExit

print("📷 Webcam ouverte. Appuie sur 'q' pour quitter.")

# Stockage
active_labels = {}   # labels vus actuellement
appearance_log = []  # événements validés

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Impossible de lire la webcam.")
        break

    results = model(frame, conf=CONFIDENCE_THRESHOLD)
    timestamp = datetime.now()

    # Labels vus dans cette frame
    current_labels = set()

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < CONFIDENCE_THRESHOLD:
                continue

            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            current_labels.add(label)

            if label not in active_labels:
                active_labels[label] = {
                    "First Seen": timestamp,
                    "Last Seen": timestamp,
                    "Confidences": [conf]
                }
            else:
                active_labels[label]["Last Seen"] = timestamp
                active_labels[label]["Confidences"].append(conf)

    # Labels disparus => on valide et loggue
    disappeared = set(active_labels.keys()) - current_labels
    for label in disappeared:
        data = active_labels[label]
        duration = (data["Last Seen"] - data["First Seen"]).total_seconds()
        avg_conf = sum(data["Confidences"]) / len(data["Confidences"])

        if avg_conf >= CONFIDENCE_THRESHOLD and duration >= DURATION_THRESHOLD:
            appearance_log.append({
                "Label": label,
                "First Seen": data["First Seen"].strftime("%Y-%m-%d %H:%M:%S"),
                "Last Seen": data["Last Seen"].strftime("%Y-%m-%d %H:%M:%S"),
                "Duration (s)": round(duration, 2),
                "Avg Confidence": round(avg_conf, 2)
            })

        del active_labels[label]

    # Affichage
    annotated = results[0].plot()
    cv2.imshow("Telltale Detection - Temps Reel", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Log des labels encore actifs au moment de quitter
for label, data in list(active_labels.items()):
    duration = (data["Last Seen"] - data["First Seen"]).total_seconds()
    avg_conf = sum(data["Confidences"]) / len(data["Confidences"])

    if avg_conf >= CONFIDENCE_THRESHOLD and duration >= DURATION_THRESHOLD:
        appearance_log.append({
            "Label": label,
            "First Seen": data["First Seen"].strftime("%Y-%m-%d %H:%M:%S"),
            "Last Seen": data["Last Seen"].strftime("%Y-%m-%d %H:%M:%S"),
            "Duration (s)": round(duration, 2),
            "Avg Confidence": round(avg_conf, 2)
        })

# Sauvegarde Excel
df = pd.DataFrame(appearance_log)
now = datetime.now()
filename = f"telltale_detections_{now.strftime('%d_%m_%Y_%H-%M-%S')}.xlsx"

df.to_excel(filename, index=False)
print(f"✅ Excel sauvegardé : {filename}")
