# ============================================================
#  AIR DRAW — Python Version (FULL + UPGRADED)
# ============================================================

import cv2
import mediapipe as mp
import numpy as np
import time
import os

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

hands_detector = mp_hands.Hands(
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.72,
    min_tracking_confidence=0.65,
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

WIDTH  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
HEIGHT = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

canvas = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)

COLORS = {
    '1': ('Pink',   (180, 105, 255)),
    '2': ('White',  (255, 255, 255)),
    '3': ('Cyan',   (255, 255,   0)),
    '4': ('Green',  (  0, 255, 170)),
    '5': ('Orange', (  0, 153, 255)),
    '6': ('Purple', (255, 136, 204)),
}

state = {
    'color':      (180, 105, 255),
    'color_name': 'Pink',
    'size':       8,
    'glow':       True,
    'erase_mode': False,
    'prev':       None,
    'gesture':    'none',
    'status':     'Show your hand!',
}

trails = []
prev_time = time.time()

# ✅ NEW: gesture stabilization buffer
gesture_buffer = []

# ─────────────────────────────────────────────

def finger_up(lm, tip, pip):
    return lm[tip].y < lm[pip].y


def get_gesture(lm):
    index = finger_up(lm, 8, 6)
    mid   = finger_up(lm, 12, 10)
    ring  = finger_up(lm, 16, 14)
    pinky = finger_up(lm, 20, 18)

    if index and mid and ring and pinky:
        return 'erase-big'
    if pinky and not index and not mid and not ring:
        return 'erase-small'
    if index and not mid:
        return 'draw'
    if index and mid and not ring:
        return 'pause'
    return 'idle'


def lm_to_px(lm, w, h):
    return int(lm.x * w), int(lm.y * h)


def draw_glow_line(canvas, x1, y1, x2, y2, color, size, glow):
    b, g, r = color

    if glow:
        # ✅ UPDATED glow
        cv2.line(canvas,(x1,y1),(x2,y2),(b,g,r,8), size*7, cv2.LINE_AA)
        cv2.line(canvas,(x1,y1),(x2,y2),(b,g,r,60),size*4, cv2.LINE_AA)
        cv2.line(canvas,(x1,y1),(x2,y2),(b,g,r,140),size*2, cv2.LINE_AA)

    cv2.line(canvas,(x1,y1),(x2,y2),
             (255,255,255,230),max(1,size//2),cv2.LINE_AA)


def erase_at(canvas, x, y, r):
    cv2.circle(canvas, (x, y), r, (0,0,0,0), -1)


def overlay_canvas(frame, canvas):
    b,g,r,a = cv2.split(canvas)
    alpha = a/255.0
    for i, ch in enumerate([b,g,r]):
        frame[:,:,i] = (frame[:,:,i]*(1-alpha) + ch*alpha).astype(np.uint8)
    return frame


# ─────────────────────────────────────────────

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame,1)

    curr_time = time.time()
    fps = int(1 / max(curr_time - prev_time, 0.001))
    prev_time = curr_time

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands_detector.process(rgb)

    if result.multi_hand_landmarks:
        lms = result.multi_hand_landmarks[0].landmark

        # ✅ NEW: gesture stabilization
        gesture_buffer.append(get_gesture(lms))
        if len(gesture_buffer) > 5:
            gesture_buffer.pop(0)

        gesture = max(set(gesture_buffer), key=gesture_buffer.count)
        state['gesture'] = gesture

        tx, ty = lm_to_px(lms[8], WIDTH, HEIGHT)

        # ── ERASE ──
        if gesture == 'erase-big':
            erase_at(canvas, tx, ty, 65)
            state['prev'] = None

        elif gesture == 'erase-small':
            erase_at(canvas, tx, ty, 20)
            state['prev'] = None

        # ── DRAW ──
        elif gesture == 'draw':
            if state['prev']:
                px, py = state['prev']

                # ✅ NEW: smooth interpolation
                for i in range(1,6):
                    ix = int(px + (tx - px)*i/5)
                    iy = int(py + (ty - py)*i/5)

                    draw_glow_line(canvas, px, py, ix, iy,
                                   state['color'], state['size'], state['glow'])

            state['prev'] = (tx, ty)

        else:
            state['prev'] = None

    else:
        state['prev'] = None

    frame = overlay_canvas(frame, canvas)

    cv2.putText(frame,
        f"Color:{state['color_name']} Size:{state['size']} Glow:{state['glow']} FPS:{fps}",
        (10,30), cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

    cv2.imshow("✦ AIR DRAW", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    elif key == ord('c'):
        canvas[:] = 0
        trails.clear()
        state['prev'] = None

    elif key == ord('g'):
        state['glow'] = not state['glow']

    elif key == ord('+') or key == ord('='):
        state['size'] = min(state['size'] + 1, 18)  # ✅ FIXED

    elif key == ord('-'):
        state['size'] = max(state['size'] - 1, 2)   # ✅ FIXED

    elif key in [ord(str(i)) for i in range(1,7)]:
        num = chr(key)
        name, col = COLORS[num]
        state['color'] = col
        state['color_name'] = name

cap.release()
cv2.destroyAllWindows()
hands_detector.close()