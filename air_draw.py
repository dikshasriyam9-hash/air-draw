# ============================================================
#  AIR DRAW — Python Version
#  Uses: OpenCV (camera + drawing) + MediaPipe (hand tracking)
#
#  GESTURES:
#  ☝  Index finger only   → DRAW
#  ✌  Index + Middle      → PAUSE (lift pen)
#  🤙 Pinky only          → SMALL ERASE
#  🖐  All fingers up      → BIG ERASE
#
#  KEYBOARD SHORTCUTS:
#  1-6  → change color
#  +/-  → brush bigger/smaller
#  G    → toggle glow
#  C    → clear canvas
#  S    → save image
#  Q    → quit
# ============================================================

import cv2
import mediapipe as mp
import numpy as np
import time
import os

# ── MediaPipe setup ───────────────────────────────────────────────────────────
mp_hands    = mp.solutions.hands
mp_draw     = mp.solutions.drawing_utils

hands_detector = mp_hands.Hands(
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.72,
    min_tracking_confidence=0.65,
)

# ── Camera ────────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Get actual frame size
WIDTH  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
HEIGHT = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"📷 Camera started: {WIDTH}x{HEIGHT}")

# ── Canvas (where we draw) ────────────────────────────────────────────────────
# Transparent BGRA canvas so we can overlay on video
canvas = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)

# ── Colors (BGR format for OpenCV) ───────────────────────────────────────────
COLORS = {
    '1': ('Pink',   (180, 105, 255)),   # #ff69b4 in BGR
    '2': ('White',  (255, 255, 255)),
    '3': ('Cyan',   (255, 255,   0)),   # #00ffff
    '4': ('Green',  (  0, 255, 170)),   # #aaff00
    '5': ('Orange', (  0, 153, 255)),   # #ff9900
    '6': ('Purple', (255, 136, 204)),   # #cc88ff
}

# ── App State ─────────────────────────────────────────────────────────────────
state = {
    'color':      (180, 105, 255),   # current BGR color (pink default)
    'color_name': 'Pink',
    'size':       5,                 # brush size
    'glow':       True,              # glow effect on/off
    'erase_mode': False,             # erase button toggled?
    'prev':       None,              # last fingertip position
    'gesture':    'none',            # current gesture name
    'status':     'Show your hand!', # status text
}

# ── Sparkle trail particles ───────────────────────────────────────────────────
trails = []  # list of {x, y, age, color, size}

# ── FPS tracking ──────────────────────────────────────────────────────────────
prev_time = time.time()

# ─────────────────────────────────────────────────────────────────────────────
#  HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def finger_up(landmarks, tip_idx, pip_idx):
    """Returns True if a finger is pointing UP (tip above knuckle)."""
    return landmarks[tip_idx].y < landmarks[pip_idx].y


def get_gesture(landmarks):
    """Detects which gesture the hand is making."""
    index = finger_up(landmarks, 8,  6)
    mid   = finger_up(landmarks, 12, 10)
    ring  = finger_up(landmarks, 16, 14)
    pinky = finger_up(landmarks, 20, 18)

    if index and mid and ring and pinky:
        return 'erase-big'           # 🖐 all fingers up
    if pinky and not index and not mid and not ring:
        return 'erase-small'         # 🤙 pinky only
    if index and not mid:
        return 'draw'                # ☝ index only
    if index and mid and not ring:
        return 'pause'               # ✌ two fingers
    return 'idle'


def lm_to_px(landmark, w, h):
    """Convert MediaPipe landmark (0.0-1.0) to pixel coordinates."""
    return int(landmark.x * w), int(landmark.y * h)


def draw_glow_line(canvas, x1, y1, x2, y2, color, size, glow):
    """
    Draw a glowing neon line on the canvas.
    Layers: outer halo → mid glow → tight glow → white core
    """
    b, g, r = color

    if glow:
        # Layer 1 — wide soft outer halo (very transparent)
        cv2.line(canvas, (x1,y1), (x2,y2),
                 (b, g, r, 10), size * 7, cv2.LINE_AA)

        # Layer 2 — mid glow
        cv2.line(canvas, (x1,y1), (x2,y2),
                 (b, g, r, 40), size * 4, cv2.LINE_AA)

        # Layer 3 — tight inner glow
        cv2.line(canvas, (x1,y1), (x2,y2),
                 (b, g, r, 100), size * 2, cv2.LINE_AA)

    # Core bright white line
    cv2.line(canvas, (x1,y1), (x2,y2),
             (255, 255, 255, 230), max(1, size // 2), cv2.LINE_AA)


def erase_at(canvas, x, y, radius):
    """Erase a circular area by making it transparent."""
    cv2.circle(canvas, (x, y), radius, (0, 0, 0, 0), -1)


def draw_cursor(frame, x, y, cursor_type, radius, color):
    """Draw the finger cursor on the video frame."""
    if cursor_type == 'draw':
        # Glowing ring
        b, g, r = color
        cv2.circle(frame, (x, y), 15, (b, g, r), 2, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 15, (b, g, r), 2, cv2.LINE_AA)
        # White dot in centre
        cv2.circle(frame, (x, y), 4, (255, 255, 255), -1, cv2.LINE_AA)

    elif cursor_type == 'erase':
        # Red dashed circle (we simulate dashes with arcs)
        cv2.circle(frame, (x, y), radius, (60, 60, 255), 2, cv2.LINE_AA)
        # Crosshair
        cv2.line(frame, (x-12, y), (x+12, y), (60, 60, 255), 1, cv2.LINE_AA)
        cv2.line(frame, (x, y-12), (x, y+12), (60, 60, 255), 1, cv2.LINE_AA)

    else:
        # Idle ghost ring
        cv2.circle(frame, (x, y), 10, (80, 80, 80), 1, cv2.LINE_AA)


def draw_hud(frame, state, fps):
    """Draw the HUD — status bar, color info, controls hint."""
    h, w = frame.shape[:2]

    # ── Top hint bar ──
    hint = "1-6:Color  +/-:Size  G:Glow  C:Clear  S:Save  Q:Quit"
    cv2.rectangle(frame, (0, 0), (w, 36), (20, 20, 20), -1)
    cv2.putText(frame, hint, (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1, cv2.LINE_AA)

    # ── Bottom status bar ──
    cv2.rectangle(frame, (0, h-40), (w, h), (20, 20, 20), -1)

    # Status dot color
    dot_color = {
        'draw':        (0, 220, 220),
        'erase-small': (60, 60, 255),
        'erase-big':   (60, 60, 255),
        'pause':       (0, 200, 0),
        'idle':        (0, 200, 0),
        'none':        (60, 60, 60),
    }.get(state['gesture'], (60, 60, 60))

    cv2.circle(frame, (18, h-20), 7, dot_color, -1, cv2.LINE_AA)

    status_text = f"{state['status']}   |   Color: {state['color_name']}   |   Size: {state['size']}   |   Glow: {'ON' if state['glow'] else 'OFF'}   |   FPS: {fps}"
    cv2.putText(frame, status_text, (34, h-14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

    # ── Color swatches (right side) ──
    swatch_x = w - 30
    for i, (key, (name, bgr)) in enumerate(COLORS.items()):
        sy = 60 + i * 36
        b, g, r = bgr
        cv2.circle(frame, (swatch_x, sy), 11, (b, g, r), -1, cv2.LINE_AA)
        # White ring on active color
        if name == state['color_name']:
            cv2.circle(frame, (swatch_x, sy), 13, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, key, (swatch_x-4, sy+4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200,200,200), 1)


def overlay_canvas(frame, canvas):
    """Blend the transparent drawing canvas onto the video frame."""
    # Split BGRA canvas
    b, g, r, a = cv2.split(canvas)
    alpha = a.astype(float) / 255.0

    # Blend each channel
    for c_idx, channel in enumerate([b, g, r]):
        frame[:, :, c_idx] = (
            frame[:, :, c_idx] * (1 - alpha) + channel * alpha
        ).astype(np.uint8)

    return frame


def draw_sparkles(frame, trails):
    """Draw sparkle particle trails on the frame."""
    for t in trails:
        alpha = 1.0 - t['age'] / 28.0
        if alpha <= 0:
            continue
        import random
        px = int(t['x'] + (random.random() - 0.5) * t['size'] * 2)
        py = int(t['y'] + (random.random() - 0.5) * t['size'] * 2)
        r  = max(1, int(1 + random.random() * 2))
        b, g_c, rc = t['color']
        intensity  = int(alpha * 180)
        cv2.circle(frame, (px, py), r, (b, g_c, rc), -1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────────────────────────────────────
print("\n✦ AIR DRAW started!")
print("─────────────────────")
print("☝  Index finger  → Draw")
print("✌  Two fingers   → Pause")
print("🤙 Pinky up      → Small erase")
print("🖐  Open palm     → Big erase")
print("─────────────────────")
print("Keyboard: 1-6 color | +/- size | G glow | C clear | S save | Q quit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Camera not found!")
        break

    # Flip frame horizontally (mirror — feels natural like a selfie)
    frame = cv2.flip(frame, 1)

    # ── FPS ──
    curr_time = time.time()
    fps = int(1 / max(curr_time - prev_time, 0.001))
    prev_time = curr_time

    # ── Hand detection ──
    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands_detector.process(rgb)

    if result.multi_hand_landmarks:
        lms     = result.multi_hand_landmarks[0].landmark
        gesture = get_gesture(lms)
        state['gesture'] = gesture

        # Pick which fingertip to follow
        tip_idx = 8   # index by default
        if gesture == 'erase-small': tip_idx = 20  # pinky
        if gesture == 'erase-big':   tip_idx = 9   # mid palm

        tx, ty = lm_to_px(lms[tip_idx], WIDTH, HEIGHT)

        erasing  = state['erase_mode'] or gesture in ('erase-small', 'erase-big')
        big_erase = gesture == 'erase-big'
        erase_radius = 65 if big_erase else state['size'] * 4 + 10

        # ── ERASE ──
        if erasing:
            state['status'] = '🖐 Big Erase' if big_erase else '🧹 Erasing…'
            erase_at(canvas, tx, ty, erase_radius)
            state['prev'] = None
            draw_cursor(frame, tx, ty, 'erase', erase_radius, state['color'])
            # Red sparkles
            import random
            for _ in range(3):
                angle = random.uniform(0, 6.28)
                r_dist = erase_radius * random.uniform(0.4, 1.0)
                trails.append({
                    'x': tx + np.cos(angle) * r_dist,
                    'y': ty + np.sin(angle) * r_dist,
                    'age': 0, 'color': (60, 60, 255), 'size': 2
                })

        # ── DRAW ──
        elif gesture == 'draw':
            state['status'] = '✏️ Drawing…'
            if state['prev']:
                px, py = state['prev']
                draw_glow_line(canvas, px, py, tx, ty,
                               state['color'], state['size'], state['glow'])
                trails.append({'x': tx, 'y': ty, 'age': 0,
                               'color': state['color'], 'size': state['size']})
            state['prev'] = (tx, ty)
            draw_cursor(frame, tx, ty, 'draw', None, state['color'])

        # ── PAUSE ──
        else:
            state['status'] = '✌ Pen lifted' if gesture == 'pause' else 'Hand detected'
            state['prev'] = None
            draw_cursor(frame, tx, ty, 'idle', None, state['color'])

        # Draw hand skeleton (optional — comment out if you don't want it)
        mp_draw.draw_landmarks(
            frame,
            result.multi_hand_landmarks[0],
            mp_hands.HAND_CONNECTIONS,
            mp_draw.DrawingSpec(color=(80,80,80), thickness=1, circle_radius=2),
            mp_draw.DrawingSpec(color=(50,50,50), thickness=1),
        )

    else:
        # No hand detected
        state['gesture'] = 'none'
        state['status']  = 'Show your hand!'
        state['prev']    = None

    # ── Update sparkle trails ──
    trails = [t for t in trails if t['age'] < 28]
    for t in trails:
        t['age'] += 1
    draw_sparkles(frame, trails)

    # ── Overlay drawing canvas onto video frame ──
    frame = overlay_canvas(frame, canvas)

    # ── Draw HUD ──
    draw_hud(frame, state, fps)

    # ── Show the frame ──
    cv2.imshow('✦ AIR DRAW', frame)

    # ── Keyboard controls ──
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        print("👋 Bye!")
        break

    elif key == ord('c'):
        canvas[:] = 0
        trails.clear()
        state['prev'] = None
        print("🗑 Canvas cleared!")

    elif key == ord('s'):
        filename = f'airdraw_{int(time.time())}.png'
        # Merge canvas onto frame for saving
        save_frame = frame.copy()
        cv2.imwrite(filename, save_frame)
        print(f"💾 Saved: {filename}")

    elif key == ord('g'):
        state['glow'] = not state['glow']
        print(f"✨ Glow: {'ON' if state['glow'] else 'OFF'}")

    elif key == ord('+') or key == ord('='):
        state['size'] = min(state['size'] + 1, 20)
        print(f"📏 Size: {state['size']}")

    elif key == ord('-'):
        state['size'] = max(state['size'] - 1, 1)
        print(f"📏 Size: {state['size']}")

    elif key in [ord(str(i)) for i in range(1, 7)]:
        num = chr(key)
        name, color = COLORS[num]
        state['color']      = color
        state['color_name'] = name
        state['erase_mode'] = False
        print(f"🎨 Color: {name}")

    elif key == ord('e'):
        state['erase_mode'] = not state['erase_mode']
        print(f"🧹 Erase mode: {'ON' if state['erase_mode'] else 'OFF'}")

# ── Cleanup ───────────────────────────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
hands_detector.close()
