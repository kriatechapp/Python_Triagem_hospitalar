"""
Triagem inteligente via webcam (prototipo) - por  Renato Oliveira -Poços de Calds
- Pulso (rPPG via sinal verde de ROI na testa)
- Cor da pele (média RGB/Hue -> proxy de palidez/hipóxia)
- Microexpressões simples via landmarks (sobrancelhas/olhos)
- Gera alertas visuais + logs

Dependências:
 pip install opencv-python mediapipe numpy scipy tensorflow pandas
"""

import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import butter, filtfilt, welch
import time
from collections import deque
import pandas as pd
import math
import os
# Optional: tensorflow se vc quiser micro expressões,eu usei..fica a dica
# import tensorflow as tf

# ----------- CONFIG -------------
CAMERA_ID = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30

# rPPG parameters
BUFFER_SEC = 10            # janela para cálculo (segundos)
MIN_HR = 40                # bpm
MAX_HR = 180               # bpm

# Alert thresholds (heuristic)
HR_LOW = 50
HR_HIGH = 110
PALE_THRESHOLD = 0.65      # HSV V or normalized metric -> lower means paler (heuristic)
EYE_CLOSED_TIME = 1.2      # seconds continuous eye closure -> possible issue

LOG_FILE = "triagem_log.csv"
# -------------------------------

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# buffer sizes derived from FPS and WINDOW
BUFFER_SIZE = int(BUFFER_SEC * FPS)

# helper: bandpass filter
def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut, highcut, fs, order=4):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = filtfilt(b, a, data)
    return y

# rPPG using average green channel in ROI
class RPPG:
    def __init__(self, fps=30, buffer_size=300):
        self.fps = fps
        self.buffer_size = buffer_size
        self.ts = deque(maxlen=buffer_size)
        self.green = deque(maxlen=buffer_size)  # store mean green values
        self.last_hr = None

    def push(self, timestamp, roi_frame):
        # roi_frame: BGR image crop
        g = np.mean(roi_frame[:, :, 1])
        self.ts.append(timestamp)
        self.green.append(g)

    def estimate_hr(self):
        if len(self.green) < int(self.fps * 4):  # need at least 4 seconds
            return None

        times = np.array(self.ts)
        x = np.array(self.green)
        # detrend
        x = (x - np.mean(x)) / np.std(x)
        # bandpass 0.7 - 4.0 Hz -> 42 - 240 bpm (wide)
        try:
            y = bandpass_filter(x, 0.7, 4.0, self.fps, order=4)
        except Exception as e:
            return None

        # PSD estimate for dominant frequency
        freqs, psd = welch(y, fs=self.fps, nperseg=min(len(y), 256))
        # limit to plausible heart-rate freq range
        idx = np.where((freqs >= 0.7) & (freqs <= 4.0))
        if idx[0].size == 0:
            return None
        freqs_slice = freqs[idx]
        psd_slice = psd[idx]
        peak_idx = np.argmax(psd_slice)
        peak_freq = freqs_slice[peak_idx]
        hr_bpm = peak_freq * 60.0
        # sanity clamp
        if hr_bpm < MIN_HR or hr_bpm > MAX_HR:
            return None
        self.last_hr = hr_bpm
        return hr_bpm

# skin pallor heuristic (ROI average HSV/value)
def skin_paleness_score(roi_bgr):
    # Convert to HSV, compute normalized "darkness" or low saturation/value
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    # Normalize and compute score: higher = paler (heuristic)
    # If value (brightness) low -> not pale, if saturation very low -> pale
    sat_mean = np.mean(s) / 255.0
    val_mean = np.mean(v) / 255.0
    # paleness increases when saturation decreases for similar brightness
    paleness = (1.0 - sat_mean) * (1.0 - (val_mean - 0.3))
    paleness = np.clip(paleness, 0.0, 1.0)
    return paleness, sat_mean, val_mean

# microexpression heuristics: eyebrow raise / eye closure
def compute_eyebrow_eye_metrics(landmarks, image_w, image_h):
    # Using face mesh landmarks indices:
    # left eye: 33 (outer), 133 (inner)
    # right eye: 362, 263
    # eyelid approximate: use 159 (upper mid) and 145 (lower mid) for left; 386 and 374 for right
    # eyebrow positions approximate: 105, 334 etc. We'll use relative vertical distances.
    def _norm(y):
        return y / image_h

    # get coords helper
    def coord(idx):
        lm = landmarks[idx]
        return int(lm.x * image_w), int(lm.y * image_h)

    metrics = {}
    try:
        # left eye opening
        up_left = landmarks[159]
        low_left = landmarks[145]
        left_open = (low_left.y - up_left.y) * image_h

        up_right = landmarks[386]
        low_right = landmarks[374]
        right_open = (low_right.y - up_right.y) * image_h

        # eyebrow heights relative to eye
        brow_left = landmarks[105]
        brow_right = landmarks[334]
        eye_left_center = landmarks[33]
        eye_right_center = landmarks[362]
        brow_left_height = (eye_left_center.y - brow_left.y) * image_h
        brow_right_height = (eye_right_center.y - brow_right.y) * image_h

        metrics['left_eye_open'] = left_open
        metrics['right_eye_open'] = right_open
        metrics['brow_left_height'] = brow_left_height
        metrics['brow_right_height'] = brow_right_height
    except Exception:
        pass
    return metrics

# initialize logger
if not os.path.exists(LOG_FILE):
    df_init = pd.DataFrame(columns=[
        "timestamp","hr_bpm","paleness","sat_mean","val_mean",
        "left_eye_open","right_eye_open","brow_left_height","brow_right_height","risk_score"
    ])
    df_init.to_csv(LOG_FILE, index=False)

def main():
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)

    # Mediapipe face mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    rppg = RPPG(fps=FPS, buffer_size=BUFFER_SIZE)

    eye_closed_start = None

    print("Iniciando captura. Pressione 'q' para sair.")
    last_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Câmera não disponível.")
            break

        timestamp = time.time()
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(img)

        overlay = frame.copy()
        risk_score = 0.0
        hr_bpm = None
        paleness = 0.0
        left_eye_open = None
        right_eye_open = None
        brow_left_height = None
        brow_right_height = None

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            landmarks = face_landmarks.landmark

            h, w, _ = frame.shape

            # draw face mesh (optional)
            mp_drawing.draw_landmarks(
                overlay,
                face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION,
                mp_drawing.DrawingSpec(color=(0,255,0), thickness=1, circle_radius=1),
                mp_drawing.DrawingSpec(color=(0,128,255), thickness=1)
            )

            # Compute forehead ROI using landmarks: take points between eyebrows and hairline ~ use points above eyebrows
            # We'll estimate a rectangle above the nose/eyes
            # Landmarks for eyes: left eye center ~ 168? We'll approximate using bounding box of eyes/forehead region.
            xs = np.array([lm.x for lm in landmarks])
            ys = np.array([lm.y for lm in landmarks])
            min_x = int(np.min(xs) * w)
            max_x = int(np.max(xs) * w)
            min_y = int(np.min(ys) * h)
            max_y = int(np.max(ys) * h)
            # forehead rectangle: use top quarter of face bounding box
            face_h = max_y - min_y
            forehead_y1 = max(int(min_y - 0.2 * face_h), 0)
            forehead_y2 = max(int(min_y + 0.05 * face_h), 0)
            forehead_x1 = min_x + int(0.15 * (max_x - min_x))
            forehead_x2 = max_x - int(0.15 * (max_x - min_x))

            # guardrails
            forehead_x1 = np.clip(forehead_x1, 0, w-1)
            forehead_x2 = np.clip(forehead_x2, 0, w-1)
            forehead_y1 = np.clip(forehead_y1, 0, h-1)
            forehead_y2 = np.clip(forehead_y2, 0, h-1)

            if forehead_x2 - forehead_x1 > 5 and forehead_y2 - forehead_y1 > 5:
                forehead_roi = frame[forehead_y1:forehead_y2, forehead_x1:forehead_x2]
                # push to rPPG
                rppg.push(timestamp, forehead_roi)
                # paleness
                paleness, sat_mean, val_mean = skin_paleness_score(forehead_roi)
                # draw rect
                cv2.rectangle(overlay, (forehead_x1, forehead_y1), (forehead_x2, forehead_y2), (255,0,0), 2)
                cv2.putText(overlay, f"Paleness:{paleness:.2f}", (forehead_x1, forehead_y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 1)

            # rPPG estimate
            hr_bpm = rppg.estimate_hr()
            if hr_bpm is not None:
                cv2.putText(overlay, f"HR: {hr_bpm:.1f} bpm", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

            # microexpression heuristics
            metrics = compute_eyebrow_eye_metrics(landmarks, w, h)
            left_eye_open = metrics.get('left_eye_open', None)
            right_eye_open = metrics.get('right_eye_open', None)
            brow_left_height = metrics.get('brow_left_height', None)
            brow_right_height = metrics.get('brow_right_height', None)

            # Eye closure detection (both eyes closed for > threshold)
            if left_eye_open is not None and right_eye_open is not None:
                # normalize by face height
                avg_eye_open = (left_eye_open + right_eye_open) / 2.0
                # heuristic threshold for "closed": small vertical opening
                closed_thresh = 4.0  # pixels, heuristic (depends on frame size)
                if avg_eye_open < closed_thresh:
                    if eye_closed_start is None:
                        eye_closed_start = timestamp
                    else:
                        elapsed = timestamp - eye_closed_start
                        if elapsed > EYE_CLOSED_TIME:
                            # alert severe
                            risk_score += 0.5
                            cv2.putText(overlay, "ALERTA: Olhos fechados por muito tempo", (10,80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                else:
                    eye_closed_start = None

            # eyebrow asymmetry -> pain or microexpression heuristic
            if brow_left_height is not None and brow_right_height is not None:
                brow_diff = abs(brow_left_height - brow_right_height)
                if brow_diff > 6:  # pixels
                    cv2.putText(overlay, "Sinal: Assimetria de sobrancelhas", (10,110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,140,255), 2)
                    risk_score += 0.2

            # paleness risk
            if paleness > PALE_THRESHOLD:
                cv2.putText(overlay, f"ALERTA: Palidez detectada (score {paleness:.2f})", (10,140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                risk_score += 0.3

            # HR risk
            if hr_bpm is not None:
                if hr_bpm < HR_LOW:
                    cv2.putText(overlay, f"ALERTA: Bradicardia ({hr_bpm:.0f} bpm)", (10,170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                    risk_score += 0.4
                elif hr_bpm > HR_HIGH:
                    cv2.putText(overlay, f"ALERTA: Taquicardia ({hr_bpm:.0f} bpm)", (10,170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                    risk_score += 0.4

            # final risk overlay
            risk_pct = min(1.0, risk_score)
            risk_text = f"Risk score: {risk_pct*100:.0f}%"
            cv2.putText(overlay, risk_text, (10,210), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255 if risk_pct<0.5 else 0,0 if risk_pct<0.5 else 255), 2)

            # log row
            log_row = {
                "timestamp": timestamp,
                "hr_bpm": hr_bpm if hr_bpm is not None else "",
                "paleness": paleness,
                "sat_mean": sat_mean if 'sat_mean' in locals() else "",
                "val_mean": val_mean if 'val_mean' in locals() else "",
                "left_eye_open": left_eye_open if left_eye_open is not None else "",
                "right_eye_open": right_eye_open if right_eye_open is not None else "",
                "brow_left_height": brow_left_height if brow_left_height is not None else "",
                "brow_right_height": brow_right_height if brow_right_height is not None else "",
                "risk_score": risk_pct
            }
            try:
                df = pd.DataFrame([log_row])
                df.to_csv(LOG_FILE, mode='a', header=False, index=False)
            except Exception as e:
                pass

        # show overlay
        combined = cv2.addWeighted(overlay, 0.8, frame, 0.2, 0)
        cv2.imshow("Triagem Inteligente - Press 'q' to quit", combined)

        # keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    print("Encerrado.")

if __name__ == "__main__":
    main()
