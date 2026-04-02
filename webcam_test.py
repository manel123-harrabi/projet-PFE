import cv2
import numpy as np
from ultralytics import YOLO

# 🔁 Modèles
DET_MODEL_PATH = r"C:\Users\pc\Desktop\cluster_computer_vision\cluster_computer_vis\best_telltale_v2.pt"
CLS_MODEL_PATH = r"C:\Users\pc\Desktop\cluster_computer_vision\cls_confusable_best.pt"

# Charger modèles
det = YOLO(DET_MODEL_PATH)
cls = YOLO(CLS_MODEL_PATH)

# ⚠️ Mets ici EXACTEMENT les noms comme dans det.names
CONFUSABLE_NAMES = [
    "BatteryWarning",
    "High-Voltage-Battery-Warning",
    "ACC-1",
    "ACC-2",
]

# Petite marge autour du crop (garde le contexte)
PAD = 0.12
CONF = 0.15

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    res = det.track(frame, conf=CONF, persist=True, verbose=False)[0]
    vis = frame.copy()

    if res.boxes is not None and len(res.boxes) > 0:
        boxes = res.boxes.xyxy.cpu().numpy().astype(int)
        clses = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()

        H, W = vis.shape[:2]

        for (x1, y1, x2, y2), c, cf in zip(boxes, clses, confs):
            label = det.names[int(c)]

            # --- padding ---
            bw = x2 - x1
            bh = y2 - y1
            x1p = max(0, int(x1 - PAD * bw))
            y1p = max(0, int(y1 - PAD * bh))
            x2p = min(W - 1, int(x2 + PAD * bw))
            y2p = min(H - 1, int(y2 + PAD * bh))

            # --- correction uniquement pour classes confondables ---
            if label in CONFUSABLE_NAMES:
                crop = vis[y1p:y2p, x1p:x2p]
                if crop.size > 0:
                    pred = cls.predict(crop, imgsz=224, verbose=False)[0]
                    refined_name = cls.names[int(pred.probs.top1)]
                    label = f"{refined_name} (ref)"

            # --- draw ---
            cv2.rectangle(vis, (x1p, y1p), (x2p, y2p), (0, 255, 0), 2)
            cv2.putText(
                vis,
                f"{label} {cf:.2f}",
                (x1p, max(20, y1p - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    cv2.imshow("YOLO + Correction (NEW)", vis)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
