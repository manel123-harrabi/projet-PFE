import cv2
from paddleocr import PaddleOCR
from collections import deque, Counter
import time

# 1) Charger le modèle OCR
ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)

# 2) Anti-clignotement
history = deque(maxlen=8)

def most_common_text(texts):
    texts = [t for t in texts if t.strip()]
    if not texts:
        return ""
    return Counter(texts).most_common(1)[0][0]

def extract_text_from_paddle(result):
    """
    Retourne une chaine texte depuis la sortie PaddleOCR,
    même si le format change (liste, liste de listes, etc.).
    """
    text_parts = []

    if not result:
        return ""

    # Cas A: result = [ [box, (text, score)], ... ]
    # Cas B: result = [ [ [box, (text, score)], ... ] ]  (une couche en plus)
    if isinstance(result, list) and len(result) == 1 and isinstance(result[0], list) and result[0] and isinstance(result[0][0], list):
        # si c'est une liste imbriquée, on prend la première couche
        # (ça évite result[0] obligatoire)
        # Exemple: result = [ [line1, line2, ...] ]
        maybe_lines = result[0]
    else:
        maybe_lines = result

    for line in maybe_lines:
        if not line:
            continue

        # Format attendu: line = [box, (text, score)]
        if isinstance(line, list) and len(line) >= 2:
            second = line[1]

            # second peut être (text, score) ou [text, score]
            if isinstance(second, (list, tuple)) and len(second) >= 1:
                text = second[0]
            else:
                continue

            # sécurité : parfois text est aussi une liste/tuple
            if isinstance(text, (list, tuple)) and len(text) > 0:
                text = text[0]

            text = str(text).strip()
            if text:
                text_parts.append(text)

    return " ".join(text_parts).strip().upper()

# 3) Ouvrir la webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise RuntimeError("Impossible d'ouvrir la webcam. Essaie 0/1 ou vérifie la caméra.")

ocr_interval = 0.25
last_ocr_time = 0
stable_text = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    # 4) ROI (zone message)
    x1, y1 = int(w * 0.25), int(h * 0.42)
    x2, y2 = int(w * 0.75), int(h * 0.65)
    roi = frame[y1:y2, x1:x2]

    cv2.imshow("ROI", roi)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    if roi.size == 0:
        cv2.putText(frame, "ROI vide: ajuste x1,y1,x2,y2", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("Webcam OCR - Cluster Message", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    now = time.time()
    if now - last_ocr_time >= ocr_interval:
        last_ocr_time = now

        # 5) OCR
        result = ocr.ocr(roi, cls=True)

        # 6) Récupérer le texte (robuste)
        detected_text = extract_text_from_paddle(result)

        # 7) Stabilisation
        if detected_text:
            history.append(detected_text)
            stable_text = most_common_text(history)

    # 8) Afficher le message en haut (centré)
    text_to_show = stable_text

    text_size = cv2.getTextSize(text_to_show, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)[0]
    text_x = (frame.shape[1] - text_size[0]) // 2
    text_y = 50

    cv2.putText(frame, text_to_show, (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3, cv2.LINE_AA)

    cv2.imshow("Webcam OCR - Cluster Message", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()