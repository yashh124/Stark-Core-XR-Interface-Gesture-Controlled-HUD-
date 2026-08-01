"""Stark-style 3D core interface controlled with both hands.

Left hand  -> moves the hex shell and scales it (open/close your hand).
Right hand -> pinch to grab the core, drag it out, open your hand to grow it.
Face       -> targeting reticles are drawn over both eyes.

Keys
    f  toggle face reticles      r  reset      ESC / q  quit

Run:  py -3.11 app.py
"""

import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cvkit import FPS, bootstrap, draw_hud, open_camera  # noqa: E402

bootstrap()

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402

WINDOW = "STARK INTERFACE"

SMOOTH = 0.2
XR_DEPTH = 600.0
# Points nearer than this to the camera plane are pushed away, otherwise the
# perspective divide blows up (XR_DEPTH + z -> 0) and produces coordinates far
# outside int32, which makes cv2.line raise.
MIN_DEPTH = 60.0

LEFT_EYE = [33, 133, 159, 145]
RIGHT_EYE = [263, 362, 386, 374]


# ---------------------------------------------------------------- 3D maths ---
def project(points, center, w, h):
    """Perspective-project and clamp to a sane pixel range."""
    cx, cy = float(center[0]), float(center[1])
    out = []
    limit_x, limit_y = 4 * w, 4 * h
    for x, y, z in points:
        denom = max(XR_DEPTH + z, MIN_DEPTH)
        s = XR_DEPTH / denom
        px = int(np.clip(x * s + cx, -limit_x, limit_x))
        py = int(np.clip(y * s + cy, -limit_y, limit_y))
        out.append((px, py))
    return out


def rot_x(P, a):
    c, s = math.cos(a), math.sin(a)
    return P @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]).T


def rot_y(P, a):
    c, s = math.cos(a), math.sin(a)
    return P @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T


def hex_frame(radius, depth):
    pts = []
    for z in (-depth, depth):
        for i in range(6):
            a = 2 * math.pi * i / 6
            pts.append([radius * math.cos(a), radius * math.sin(a), z])
    return np.array(pts, dtype=float)


HEX_EDGES = []
for i in range(6):
    HEX_EDGES += [(i, (i + 1) % 6), (i + 6, ((i + 1) % 6) + 6), (i, i + 6)]


def diamond(size):
    return np.array(
        [[0, 0, -size], [size, 0, 0], [-size, 0, 0],
         [0, size, 0], [0, -size, 0], [0, 0, size]], dtype=float
    )


DIAMOND_EDGES = [(0, 1), (0, 2), (0, 3), (0, 4), (5, 1), (5, 2), (5, 3), (5, 4)]


# ------------------------------------------------------------------ render ---
def draw_glow_edges(img, layer, pts, edges, color, thickness=2, glow_strength=1.5):
    layer[:] = 0
    for a, b in edges:
        cv2.line(layer, pts[a], pts[b], color, thickness + 2, cv2.LINE_AA)

    h, w = layer.shape[:2]
    small = cv2.resize(layer, (w // 4, h // 4), interpolation=cv2.INTER_LINEAR)
    small = cv2.GaussianBlur(small, (0, 0), 4)
    glow = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    cv2.addWeighted(img, 1.0, glow, glow_strength, 0, img)
    for a, b in edges:
        cv2.line(img, pts[a], pts[b], (255, 255, 255), 1, cv2.LINE_AA)


def draw_hud_eye(img, landmarks, idxs, color, w, h):
    pts = np.array([(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in idxs])
    center = pts.mean(axis=0).astype(int)
    radius = int(np.clip(np.linalg.norm(pts[0] - center) * 2.5, 8, max(w, h)))

    cv2.circle(img, tuple(center), radius, color, 1, cv2.LINE_AA)
    cv2.circle(img, tuple(center), radius + 5, color, 1, cv2.LINE_AA)
    angle = int((time.time() * 100) % 360)
    cv2.ellipse(img, tuple(center), (radius + 10, radius + 10), 0,
                angle, angle + 60, color, 2, cv2.LINE_AA)


def main():
    cap, width, height = open_camera(1280, 720)

    mp_hands = mp.solutions.hands
    mp_face = mp.solutions.face_mesh

    hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7,
                           min_tracking_confidence=0.7)
    try:
        face_mesh = mp_face.FaceMesh(max_num_faces=1, min_detection_confidence=0.5,
                                     min_tracking_confidence=0.5)
    except Exception as exc:  # model download / init failure
        print(f"[hand] face mesh disabled: {exc}")
        face_mesh = None

    fps = FPS()

    shell_pos = np.array([width / 2, height / 2], dtype=float)
    shell_scale = 1.0
    core_offset = np.zeros(2, dtype=float)
    core_active = 0.0
    core_scale = 1.0
    grabbing = False
    rotation = 0.0
    show_face = True
    prev_time = time.time()

    glow_layer = np.zeros((height, width, 3), dtype=np.uint8)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, width, height)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[hand] dropped frame, retrying...")
                continue

            frame = cv2.flip(frame, 1)
            # Use the REAL frame size every frame. The original hardcoded
            # 1280x720, so on a 640x480 camera every object was drawn off-screen.
            h, w = frame.shape[:2]
            if glow_layer.shape[:2] != (h, w):
                glow_layer = np.zeros((h, w, 3), dtype=np.uint8)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False

            hand_res = hands.process(rgb)
            face_res = face_mesh.process(rgb) if (face_mesh and show_face) else None

            now = time.time()
            dt = now - prev_time
            prev_time = now
            rotation += dt * 0.8

            if face_res and face_res.multi_face_landmarks:
                face = face_res.multi_face_landmarks[0].landmark
                draw_hud_eye(frame, face, LEFT_EYE, (255, 255, 0), w, h)
                draw_hud_eye(frame, face, RIGHT_EYE, (255, 255, 0), w, h)

            target_shell_pos = np.array([w / 2, h / 2], dtype=float)
            target_shell_scale = 1.0
            target_core_offset = np.zeros(2, dtype=float)
            target_core_active = 0.0
            target_core_scale = 1.0

            if hand_res.multi_hand_landmarks and hand_res.multi_handedness:
                for idx, hand_lms in enumerate(hand_res.multi_hand_landmarks):
                    label = hand_res.multi_handedness[idx].classification[0].label
                    lm = hand_lms.landmark
                    wrist, mid_tip = lm[0], lm[12]
                    ext = math.hypot(wrist.x - mid_tip.x, wrist.y - mid_tip.y)

                    if label == "Left":
                        target_shell_pos = np.array([lm[9].x * w, lm[9].y * h])
                        target_shell_scale = float(np.clip(ext * 5.0, 0.4, 4.0))
                        cv2.putText(frame, "MASTER SCALE",
                                    (int(wrist.x * w), int(wrist.y * h) - 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
                                    cv2.LINE_AA)

                    elif label == "Right":
                        thumb, index = lm[4], lm[8]
                        pinch = math.hypot(thumb.x - index.x, thumb.y - index.y)

                        if pinch < 0.05:
                            grabbing = True
                        elif pinch > 0.12:
                            grabbing = False

                        if grabbing:
                            target_core_active = 1.0
                            target_core_offset = (
                                np.array([thumb.x * w, thumb.y * h]) - shell_pos
                            )
                            target_core_scale = float(np.clip(ext * 5.5, 0.4, 4.5))
                            cv2.putText(frame, "CORE GRABBED",
                                        (int(wrist.x * w), int(wrist.y * h) - 20),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255),
                                        2, cv2.LINE_AA)

            shell_pos += (target_shell_pos - shell_pos) * SMOOTH
            shell_scale += (target_shell_scale - shell_scale) * SMOOTH
            core_active += (target_core_active - core_active) * SMOOTH
            core_scale += (target_core_scale - core_scale) * SMOOTH
            if core_active > 0.1:
                core_offset += (target_core_offset - core_offset) * SMOOTH
            else:
                core_offset *= 0.8

            hex_pts = hex_frame(150 * shell_scale, 60 * shell_scale)
            hex_pts = rot_y(rot_x(hex_pts, rotation * 0.5), rotation)
            draw_glow_edges(frame, glow_layer, project(hex_pts, shell_pos, w, h),
                            HEX_EDGES, (0, 255, 255))

            dia_pts = diamond(60 * shell_scale * core_scale)
            dia_pts = rot_y(rot_x(dia_pts, rotation * 1.5), rotation * 0.8)
            core_pos = shell_pos + core_offset * core_active
            draw_glow_edges(frame, glow_layer, project(dia_pts, core_pos, w, h),
                            DIAMOND_EDGES, (255, 100, 0),
                            glow_strength=0.5 + core_active * 1.5)

            extracted = core_active > 0.5
            cv2.putText(frame, "STARK TECH CORE MONITOR", (30, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)

            hand_count = (len(hand_res.multi_hand_landmarks)
                          if hand_res.multi_hand_landmarks else 0)
            fps.tick()
            draw_hud(
                frame,
                [
                    f"STATUS: {'CORE EXTRACTED' if extracted else 'CORE STABLE'}",
                    f"HANDS: {hand_count}   SCALE: {shell_scale:.2f}   FPS: {fps:.0f}",
                    "f face reticles   r reset   ESC/q quit",
                ],
                origin=(30, 86),
                color=(0, 0, 255) if extracted else (0, 255, 0),
            )

            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("f"):
                show_face = not show_face
            elif key == ord("r"):
                shell_pos = np.array([w / 2, h / 2], dtype=float)
                shell_scale = core_scale = 1.0
                core_offset[:] = 0
                core_active = 0.0
                grabbing = False

            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        hands.close()
        if face_mesh:
            face_mesh.close()


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"\n{exc}\n")
        sys.exit(1)
    except KeyboardInterrupt:
        pass
