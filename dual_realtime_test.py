import os
import cv2
import time
from collections import deque, Counter

from ultralytics import YOLO
from paddleocr import PaddleOCR
from openpyxl import Workbook


# =========================
# CONFIG
# =========================
DET_MODEL_PATH = r"C:\Users\pc\Desktop\cluster_computer_vision\best_telltale_aug_final.pt"
CAM_INDEX = 0

# YOLO
CONF_YOLO = 0.40         # <-- plus élevé pour réduire faux positifs
PAD = 0.12
YOLO_IMGSZ = 1280
MIN_HITS = 5             # <-- label doit être vu au moins 5 fois

# OCR
OCR_LANG = "en"
OCR_INTERVAL = 0.20
HISTORY_LEN = 5

# ROI OCR (zone message) en % de l'image
ROI_X1 = 0.30
ROI_Y1 = 0.52
ROI_X2 = 0.70
ROI_Y2 = 0.62

# Output
LOG_DIR = "logs"


# =========================
# OCR UTILS
# =========================
history = deque(maxlen=HISTORY_LEN)

def most_common_text(texts):
    texts = [t for t in texts if t.strip()]
    if not texts:
        return ""
    return Counter(texts).most_common(1)[0][0]

def extract_text_from_paddle(result):
    text_parts = []
    if not result:
        return ""

    # PaddleOCR parfois renvoie: [ [line1, line2...] ]
    if isinstance(result, list) and len(result) == 1 and isinstance(result[0], list) and result[0] and isinstance(result[0][0], list):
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

def preprocess_roi_for_ocr(roi_bgr):
    """
    Pré-traitement doux (évite de casser le texte):
    - grayscale
    - resize x2
    - CLAHE pour contraste
    """
    if roi_bgr is None or roi_bgr.size == 0:
        return roi_bgr

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    return gray


# =========================
# STATS
# =========================
# telltales_stats[label] = {"first","last","conf_sum","conf_n","hits"}
telltales_stats = {}

def update_telltale(label, t, conf):
    if label not in telltales_stats:
        telltales_stats[label] = {
            "first": t,
            "last": t,
            "conf_sum": 0.0,
            "conf_n": 0,
            "hits": 0
        }
    telltales_stats[label]["last"] = t
    telltales_stats[label]["conf_sum"] += float(conf)
    telltales_stats[label]["conf_n"] += 1
    telltales_stats[label]["hits"] += 1

# messages segments
message_segments = []
current_msg = ""
current_msg_first = None
current_msg_last = None
current_msg_count = 0

def close_current_message():
    global current_msg, current_msg_first, current_msg_last, current_msg_count
    if current_msg and current_msg_first is not None and current_msg_last is not None:
        message_segments.append({
            "msg": current_msg,
            "first": current_msg_first,
            "last": current_msg_last,
            "count": current_msg_count
        })
    current_msg = ""
    current_msg_first = None
    current_msg_last = None
    current_msg_count = 0

def fmt_time(ts):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


# =========================
# INIT
# =========================
os.makedirs(LOG_DIR, exist_ok=True)

# fichier unique (évite PermissionError si excel est ouvert)
stamp = time.strftime("%Y%m%d_%H%M%S")
EXCEL_PATH = os.path.join(LOG_DIR, f"report_first_last_{stamp}.xlsx")

print("[INFO] Loading YOLO...")
det = YOLO(DET_MODEL_PATH)

print("[INFO] Loading OCR...")
ocr = PaddleOCR(use_angle_cls=True, lang=OCR_LANG, show_log=False)

cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)

# Essayer 1280x720
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

print("Webcam actual width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("Webcam actual height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if not cap.isOpened():
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise RuntimeError("Impossible d'ouvrir la webcam (0/1).")

last_ocr_time = 0.0
stable_text = ""

print("[INFO] Running... Press 'q' to quit.")


# =========================
# LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    vis = frame.copy()
    H, W = vis.shape[:2]
    now = time.time()

    # ---- ROI OCR ----
    x1 = int(W * ROI_X1); y1 = int(H * ROI_Y1)
    x2 = int(W * ROI_X2); y2 = int(H * ROI_Y2)
    roi = frame[y1:y2, x1:x2]

    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 0), 2)
    cv2.putText(vis, "OCR ROI", (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # ---- OCR (interval) ----
    if roi.size > 0 and (now - last_ocr_time >= OCR_INTERVAL):
        last_ocr_time = now

        roi_for_ocr = preprocess_roi_for_ocr(roi)
        cv2.imshow("ROI_OCR_PREVIEW", roi_for_ocr)

        result = ocr.ocr(roi_for_ocr, cls=True)
        detected_text = extract_text_from_paddle(result)

        if detected_text:
            history.append(detected_text)
            stable_text = most_common_text(history)

            # enregistrer message segmenté
            if stable_text.strip():
                if stable_text != current_msg:
                    close_current_message()
                    current_msg = stable_text
                    current_msg_first = now
                    current_msg_last = now
                    current_msg_count = 1
                else:
                    current_msg_last = now
                    current_msg_count += 1

    # ---- YOLO (predict au lieu de track -> moins de "persist") ----
    res = det.predict(frame, conf=CONF_YOLO, imgsz=YOLO_IMGSZ, verbose=False)[0]

    if res.boxes is not None and len(res.boxes) > 0:
        boxes = res.boxes.xyxy.cpu().numpy().astype(int)
        clses = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()

        for (bx1, by1, bx2, by2), c, cf in zip(boxes, clses, confs):

            # Filtre fort contre faux positifs (double sécurité)
            if cf < CONF_YOLO:
                continue

            label = det.names[int(c)]
            update_telltale(label, now, cf)

            # padding pour affichage
            bw = bx2 - bx1
            bh = by2 - by1
            px1 = max(0, int(bx1 - PAD * bw))
            py1 = max(0, int(by1 - PAD * bh))
            px2 = min(W - 1, int(bx2 + PAD * bw))
            py2 = min(H - 1, int(by2 + PAD * bh))

            cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 255, 0), 2)
            cv2.putText(vis, f"{label} {cf:.2f}", (px1, max(20, py1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # ---- Afficher OCR ----
    show_text = stable_text if stable_text.strip() else "NO OCR"
    cv2.putText(vis, show_text, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3, cv2.LINE_AA)

    cv2.imshow("DUAL TEST - YOLO Telltales + OCR Message", vis)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# fermer dernier message
close_current_message()


# =========================
# SAVE EXCEL
# =========================
wb = Workbook()

# Sheet telltales
ws1 = wb.active
ws1.title = "Telltales"
ws1.append(["Label", "First Seen", "Last Seen", "Duration (s)", "Avg Confidence", "Hits"])

for label, d in sorted(telltales_stats.items(), key=lambda x: x[0].lower()):

    # stabilité: ignorer labels vus trop peu de fois
    if d["hits"] < MIN_HITS:
        continue

    first_t = d["first"]
    last_t = d["last"]
    duration = max(0.0, last_t - first_t)
    avg_conf = (d["conf_sum"] / d["conf_n"]) if d["conf_n"] > 0 else 0.0

    ws1.append([
        label,
        fmt_time(first_t),
        fmt_time(last_t),
        round(duration, 2),
        round(avg_conf, 2),
        int(d["hits"])
    ])

# Sheet messages
ws2 = wb.create_sheet("Messages")
ws2.append(["Message", "First Seen", "Last Seen", "Duration (s)", "Count"])

for seg in message_segments:
    first_t = seg["first"]
    last_t = seg["last"]
    duration = max(0.0, last_t - first_t)

    ws2.append([
        seg["msg"],
        fmt_time(first_t),
        fmt_time(last_t),
        round(duration, 2),
        int(seg["count"])
    ])

try:
    wb.save(EXCEL_PATH)
    print(f"[DONE] Excel report saved to: {EXCEL_PATH}")
except PermissionError:
    print("[ERROR] Permission denied when saving Excel.")
    print("=> Ferme Excel si le fichier est ouvert, ou change de dossier.")