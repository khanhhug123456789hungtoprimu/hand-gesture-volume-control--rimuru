# Code is coded by KhanhHung - Don't share without allowed

import os
import time
import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = "hand_landmarker.task"
WINDOW_NAME = "Dieu Chinh Am Luong"

WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9

R_MIN = 0.25
R_MAX = 0.85
ALPHA = 0.25  

X_HOLD_THRESHOLD = 6
MUTE_COOLDOWN_FRAMES = 30
LOCK_HOLD_THRESHOLD = 6
UNLOCK_HOLD_THRESHOLD = 6
GESTURE_COOLDOWN_FRAMES = 20
TIP_CLOSE_PIX = 150


def download_model_if_needed():
    if os.path.exists(MODEL_PATH):
        return
    import urllib.request
    print("Tải cấu hình:", MODEL_PATH)
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Done.")


def _unwrap_com_device(dev):
    if hasattr(dev, "Activate"):
        return dev
    for name in ["_device", "_dev", "device", "_com_object", "com_object", "_endpoint"]:
        inner = getattr(dev, name, None)
        if inner is not None and hasattr(inner, "Activate"):
            return inner
    for name in dir(dev):
        if name.startswith("__"):
            continue
        try:
            inner = getattr(dev, name)
        except Exception:
            continue
        if hasattr(inner, "Activate"):
            return inner
    raise AttributeError("Không thể tìm COM với Activate() bên trong AudioDevice.")


def setup_system_volume():
    dev = AudioUtilities.GetSpeakers()
    com_dev = _unwrap_com_device(dev)
    interface = com_dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    volume = cast(interface, POINTER(IAudioEndpointVolume))
    vol_min, vol_max, _ = volume.GetVolumeRange()
    return volume, vol_min, vol_max


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def segments_intersect(p1, p2, q1, q2) -> bool:
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_segment(a, b, c):
        return (min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and
                min(a[1], b[1]) <= c[1] <= max(a[1], b[1]))

    o1 = orient(p1, p2, q1)
    o2 = orient(p1, p2, q2)
    o3 = orient(q1, q2, p1)
    o4 = orient(q1, q2, p2)

    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True

    if o1 == 0 and on_segment(p1, p2, q1): return True
    if o2 == 0 and on_segment(p1, p2, q2): return True
    if o3 == 0 and on_segment(q1, q2, p1): return True
    if o4 == 0 and on_segment(q1, q2, p2): return True

    return False


def _dist2d(a, b) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def is_fist(hand, w, h) -> bool:
    wrist = hand[WRIST]
    W = (wrist.x * w, wrist.y * h)
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]

    folded = 0
    for tip_i, pip_i in zip(tips, pips):
        T = (hand[tip_i].x * w, hand[tip_i].y * h)
        P = (hand[pip_i].x * w, hand[pip_i].y * h)
        if _dist2d(T, W) < _dist2d(P, W):
            folded += 1
    return folded >= 4


def is_two_fingers_index_middle(hand, w, h) -> bool:
    wrist = hand[WRIST]
    W = (wrist.x * w, wrist.y * h)

    idx_tip = (hand[8].x * w, hand[8].y * h)
    idx_pip = (hand[6].x * w, hand[6].y * h)
    mid_tip = (hand[12].x * w, hand[12].y * h)
    mid_pip = (hand[10].x * w, hand[10].y * h)
    ring_tip = (hand[16].x * w, hand[16].y * h)
    ring_pip = (hand[14].x * w, hand[14].y * h)
    pink_tip = (hand[20].x * w, hand[20].y * h)
    pink_pip = (hand[18].x * w, hand[18].y * h)

    index_extended = _dist2d(idx_tip, W) > _dist2d(idx_pip, W)
    middle_extended = _dist2d(mid_tip, W) > _dist2d(mid_pip, W)
    ring_folded = _dist2d(ring_tip, W) < _dist2d(ring_pip, W)
    pinky_folded = _dist2d(pink_tip, W) < _dist2d(pink_pip, W)

    return index_extended and middle_extended and ring_folded and pinky_folded


def main():
    volume, vol_min, vol_max = setup_system_volume()
    download_model_if_needed()

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Không thể mở cam của bạn")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    smooth_percent = None
    try:
        mute_state = bool(volume.GetMute())
    except Exception:
        mute_state = False

    x_hold_frames = 0
    mute_cooldown = 0
    vol_locked = False
    lock_hold = 0
    unlock_hold = 0
    gesture_cooldown = 0

    last_time = time.time()
    fps = 0.0

    print("...")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        now = time.time()
        dt = now - last_time
        last_time = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)

        hands = result.hand_landmarks or []
        n_hands = len(hands)

        crossed_X = False
        ratio = None

        if n_hands >= 2:
            hand_a, hand_b = hands[0], hands[1]

            A1 = (int(hand_a[INDEX_MCP].x * w), int(hand_a[INDEX_MCP].y * h))
            A2 = (int(hand_a[INDEX_TIP].x * w), int(hand_a[INDEX_TIP].y * h))
            B1 = (int(hand_b[INDEX_MCP].x * w), int(hand_b[INDEX_MCP].y * h))
            B2 = (int(hand_b[INDEX_TIP].x * w), int(hand_b[INDEX_TIP].y * h))

            tip_dist = float(np.hypot(A2[0] - B2[0], A2[1] - B2[1]))
            if tip_dist < TIP_CLOSE_PIX and segments_intersect(A1, A2, B1, B2):
                crossed_X = True

            cv2.line(frame, A1, A2, (255, 255, 255), 2)
            cv2.line(frame, B1, B2, (255, 255, 255), 2)
            cv2.circle(frame, A2, 7, (255, 255, 255), cv2.FILLED)
            cv2.circle(frame, B2, 7, (255, 255, 255), cv2.FILLED)

        if mute_cooldown > 0:
            mute_cooldown -= 1

        if crossed_X and mute_cooldown == 0:
            x_hold_frames += 1
        else:
            x_hold_frames = 0

        if x_hold_frames >= X_HOLD_THRESHOLD:
            mute_state = not mute_state
            volume.SetMute(int(mute_state), None)
            mute_cooldown = MUTE_COOLDOWN_FRAMES
            x_hold_frames = 0

        if gesture_cooldown > 0:
            gesture_cooldown -= 1

        if n_hands == 1 and gesture_cooldown == 0:
            hand0 = hands[0]
            fist = is_fist(hand0, w, h)
            two_fingers = is_two_fingers_index_middle(hand0, w, h)

            if (not vol_locked) and fist:
                lock_hold += 1
            else:
                lock_hold = 0

            if vol_locked and two_fingers:
                unlock_hold += 1
            else:
                unlock_hold = 0

            if lock_hold >= LOCK_HOLD_THRESHOLD:
                vol_locked = True
                gesture_cooldown = GESTURE_COOLDOWN_FRAMES
                lock_hold, unlock_hold = 0, 0

            if unlock_hold >= UNLOCK_HOLD_THRESHOLD:
                vol_locked = False
                gesture_cooldown = GESTURE_COOLDOWN_FRAMES
                lock_hold, unlock_hold = 0, 0

        if n_hands == 1 and (not vol_locked):
            hand = hands[0]

            x1, y1 = int(hand[THUMB_TIP].x * w), int(hand[THUMB_TIP].y * h)
            x2, y2 = int(hand[INDEX_TIP].x * w), int(hand[INDEX_TIP].y * h)
            wx, wy = int(hand[WRIST].x * w), int(hand[WRIST].y * h)
            ix, iy = int(hand[INDEX_MCP].x * w), int(hand[INDEX_MCP].y * h)
            mx, my = int(hand[MIDDLE_MCP].x * w), int(hand[MIDDLE_MCP].y * h)

            cv2.circle(frame, (x1, y1), 7, (255, 255, 255), cv2.FILLED)
            cv2.circle(frame, (x2, y2), 7, (255, 255, 255), cv2.FILLED)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

            d = float(np.hypot(x2 - x1, y2 - y1))
            s1 = float(np.hypot(ix - wx, iy - wy))
            s2 = float(np.hypot(mx - wx, my - wy))
            s = max(s1, s2, 1.0)

            ratio = d / s
            raw_percent = float(np.interp(ratio, [R_MIN, R_MAX], [0, 100]))
            raw_percent = clamp(raw_percent, 0.0, 100.0)

            if smooth_percent is None:
                smooth_percent = raw_percent
            else:
                smooth_percent = (1 - ALPHA) * smooth_percent + ALPHA * raw_percent
            smooth_percent = clamp(smooth_percent, 0.0, 100.0)

            if not mute_state:
                vol_db = float(np.interp(smooth_percent, [0, 100], [vol_min, vol_max]))
                volume.SetMasterVolumeLevel(vol_db, None)

            bar_top, bar_bottom = 100, 350
            bar_x1, bar_x2 = 50, 85
            bar_y = int(np.interp(smooth_percent, [0, 100], [bar_bottom, bar_top]))
            cv2.rectangle(frame, (bar_x1, bar_top), (bar_x2, bar_bottom), (200, 200, 200), 2)
            cv2.rectangle(frame, (bar_x1, bar_y), (bar_x2, bar_bottom), (200, 200, 200), cv2.FILLED)

            cv2.putText(frame, f"Amluong: {int(smooth_percent)}%", (40, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        elif n_hands == 0 or vol_locked:
            smooth_percent = None

        cv2.putText(frame, f"Mute: {'bat' if mute_state else 'tat'}", (220, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.putText(frame, f"Volume lock: {'bat' if vol_locked else 'tat'}", (40, 190),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        if n_hands == 1:
            cv2.putText(frame, "Nam tay: KHOA  |  2 ngon (tro+giua): MO KHOA", (40, 220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if n_hands >= 2:
            cv2.putText(frame, "2 tay: chi nhan X de MUTE (khong khoa volume)", (40, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        if crossed_X:
            cv2.putText(frame, "da nhan dien X", (40, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        if ratio is not None:
            cv2.putText(frame, f"Ty le: {ratio:.2f}  (R_MIN={R_MIN:.2f}, R_MAX={R_MAX:.2f})",
                        (40, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.putText(frame, f"FPS: {fps:.1f}", (10, h - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.putText(frame, "Nhan phim q hoac giau X de thoat", (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow(WINDOW_NAME, frame)
        if (cv2.waitKey(1) & 0xFF == ord("q")) or (cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

# Code is coded by KhanhHung - Don't share without allowed