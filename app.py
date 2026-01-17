import cv2
import mediapipe as mp
import numpy as np
import math
import time

# ================= CAMERA SETUP =================
def find_camera():
    for index in [0, 1, 2]:
        print(f"Testing Camera Index {index} with CAP_DSHOW...")
        c = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if c.isOpened():
            ret, _ = c.read()
            if ret:
                print(f"Success! Using Camera Index {index} with CAP_DSHOW")
                return c
            c.release()
        
        print(f"Testing Camera Index {index} without CAP_DSHOW...")
        c = cv2.VideoCapture(index)
        if c.isOpened():
            ret, _ = c.read()
            if ret:
                print(f"Success! Using Camera Index {index} (Default)")
                return c
            c.release()
    return None

cap = find_camera()
if cap is None:
    print("CRITICAL ERROR: No working camera found. Please check connections or permissions.")
    input("Press Enter to exit...")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)
W, H = 1280, 720
CENTER_SCREEN = np.array([W // 2, H // 2])

# ================= MEDIAPIPE INITIALIZATION =================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_face = mp.solutions.face_mesh
face_mesh = None
try:
    face_mesh = mp_face.FaceMesh(max_num_faces=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    print("Face Mesh initialized successfully.")
except Exception as e:
    print(f"Warning: Face Mesh failed to initialize: {e}. Face tracking will be disabled.")
mp_draw = mp.solutions.drawing_utils

# ================= SYSTEM STATE & PARAMS =================
SMOOTH = 0.2
XR_DEPTH = 600

# Shell state (Yellow)
shell_pos_s = np.array([0.0, 0.0, 0.0]) # Screen space position
shell_scale_s = 1.0

# Core state (Blue Diamond)
core_offset_s = np.array([0.0, 0.0, 0.0], dtype=float) # Offset from shell center
core_active_s = 0.0 # Extraction factor
core_scale_s = 1.0 # Expansion factor
is_grabbing_core = False # Sticky grab state

rotation = 0.0
prev_time = time.time()

# ================= 3D PROJECTION & TRANSFORMS =================
def project(P, center):
    pts = []
    for x, y, z in P:
        s = XR_DEPTH / (XR_DEPTH + z)
        pts.append((int(x * s + center[0]), int(y * s + center[1])))
    return pts

def rot_x(P, a):
    R = np.array([[1,0,0], [0,math.cos(a),-math.sin(a)], [0,math.sin(a), math.cos(a)]])
    return P @ R.T

def rot_y(P, a):
    R = np.array([[math.cos(a),0,math.sin(a)], [0,1,0], [-math.sin(a),0,math.cos(a)]])
    return P @ R.T

# ================= SHAPE GENERATORS =================
def get_hex_frame(radius, depth):
    pts = []
    for z in [-depth, depth]:
        for i in range(6):
            a = 2 * math.pi * i / 6
            pts.append([radius * math.cos(a), radius * math.sin(a), z])
    return np.array(pts)

hex_edges = []
for i in range(6):
    hex_edges += [(i, (i+1)%6), (i+6, ((i+1)%6)+6), (i, i+6)]

def get_diamond(size):
    return np.array([
        [0,0,-size], [size,0,0], [-size,0,0],
        [0,size,0], [0,-size,0], [0,0,size]
    ])

diamond_edges = [(0,1),(0,2),(0,3),(0,4), (5,1),(5,2),(5,3),(5,4)]

# ================= VISUAL EFFECTS =================
def draw_glow_edges(img, pts, edges, color, thickness=2, glow_strength=1.5):
    # OpenCV's line function handles clipping automatically.
    # We remove the boundary check to ensure visuals are visible even if partially off-screen.

    layer = np.zeros_like(img)
    for a, b in edges:
        cv2.line(layer, pts[a], pts[b], color, thickness + 2, cv2.LINE_AA)
    
    glow = cv2.GaussianBlur(layer, (21, 21), 0)
    cv2.addWeighted(img, 1.0, glow, glow_strength, 0, img)
    
    for a, b in edges:
        cv2.line(img, pts[a], pts[b], (255, 255, 255), 1, cv2.LINE_AA)

def draw_hud_eye(img, landmarks, idxs, color):
    pts = []
    for i in idxs:
        p = landmarks[i]
        pts.append((int(p.x * W), int(p.y * H)))
    
    if not pts: return
    
    # Calculate center and radius
    pts_arr = np.array(pts)
    center = np.mean(pts_arr, axis=0).astype(int)
    radius = int(np.linalg.norm(pts_arr[0] - center) * 2.5)
    
    cv2.circle(img, tuple(center), radius, color, 1, cv2.LINE_AA)
    cv2.circle(img, tuple(center), radius + 5, color, 1, cv2.LINE_AA)
    
    # Scan lines
    angle = int((time.time() * 100) % 360)
    cv2.ellipse(img, tuple(center), (radius+10, radius+10), 0, angle, angle+60, color, 2)

# ================= MAIN LOOP =================
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame. Camera might be busy or disconnected.")
            time.sleep(1)
            continue
        frame = cv2.flip(frame, 1)
        
        # Process AI
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        hand_res = None
        face_res = None
        
        try:
            hand_res = hands.process(rgb)
            if face_mesh:
                face_res = face_mesh.process(rgb)
        except Exception as e:
            print(f"AI Error: {e}")
            continue
        
        # Timing
        now = time.time()
        dt = now - prev_time
        prev_time = now
        rotation += dt * 0.8

        # HUD Tracking (Face)
        if face_res and face_res.multi_face_landmarks:
            face = face_res.multi_face_landmarks[0].landmark
            draw_hud_eye(frame, face, [33, 133, 159, 145], (255, 255, 0)) # Cyan-Yellow eye
            draw_hud_eye(frame, face, [263, 362, 386, 374], (255, 255, 0))

        # Hand Logic
        target_shell_scale = 1.0
        target_shell_pos = np.array([CENTER_SCREEN[0], CENTER_SCREEN[1], 0.0], dtype=float)
        target_core_offset = np.array([0.0, 0.0, 0.0], dtype=float)
        target_core_active = 0.0
        target_core_scale = 1.0

        if hand_res and hand_res.multi_hand_landmarks and hand_res.multi_handedness:
            for idx, hand_lms in enumerate(hand_res.multi_hand_landmarks):
                label = hand_res.multi_handedness[idx].classification[0].label # Left/Right
                
                # Position
                wrist = hand_lms.landmark[0]
                mid_mcp = hand_lms.landmark[9]
                h_pos = np.array([mid_mcp.x * W, mid_mcp.y * H, 0.0])
                
                # Left Hand -> Shell Control (Master Scale)
                if label == "Left":
                    target_shell_pos = h_pos
                    tip = hand_lms.landmark[12]
                    # Expansion ratio (neutral ~0.15 normalized distance)
                    ext_dist = math.hypot(wrist.x - tip.x, wrist.y - tip.y)
                    target_shell_scale = np.clip(ext_dist * 5.0, 0.4, 4.0)
                    cv2.putText(frame, "MASTER SCALE ACTIVE", (int(wrist.x*W), int(wrist.y*H)-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                
                # Right Hand -> Core Extraction & Independent Scaling
                if label == "Right":
                    t = hand_lms.landmark[4]
                    i = hand_lms.landmark[8]
                    tip = hand_lms.landmark[12]
                    
                    # Pinch distance for grab/release
                    pinch_dist = math.hypot(t.x - i.x, t.y - i.y)
                    # Expansion ratio
                    ext_dist = math.hypot(wrist.x - tip.x, wrist.y - tip.y)
                    
                    # Sticky Grab Logic
                    if pinch_dist < 0.05:
                        is_grabbing_core = True
                    elif pinch_dist > 0.12: # Wide release
                        is_grabbing_core = False
                    
                    if is_grabbing_core:
                        target_core_active = 1.0
                        target_core_offset = np.array([t.x * W, t.y * H, 0.0]) - shell_pos_s
                        target_core_scale = np.clip(ext_dist * 5.5, 0.4, 4.5)
                        cv2.putText(frame, "CORE GRABBED", (int(wrist.x*W), int(wrist.y*H)-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
                    else:
                        target_core_scale = 1.0 # Reset scale when not grabbing

        # Smoothing states
        shell_pos_s += (target_shell_pos - shell_pos_s) * SMOOTH
        shell_scale_s += (target_shell_scale - shell_scale_s) * SMOOTH
        core_active_s += (target_core_active - core_active_s) * SMOOTH
        core_scale_s += (target_core_scale - core_scale_s) * SMOOTH
        
        if core_active_s > 0.1:
            core_offset_s += (target_core_offset - core_offset_s) * SMOOTH
        else:
            core_offset_s *= 0.8

        # ---- RENDER OBJECTS ----
        hex_pts = get_hex_frame(150 * shell_scale_s, 60 * shell_scale_s)
        hex_pts = rot_y(rot_x(hex_pts, rotation * 0.5), rotation)
        hex_2d = project(hex_pts, shell_pos_s[:2])
        draw_glow_edges(frame, hex_2d, hex_edges, (0, 255, 255))

        # Core is always drawn (starts inside shell)
        dia_pts = get_diamond(60 * shell_scale_s * core_scale_s)
        dia_pts = rot_y(rot_x(dia_pts, rotation * 1.5), rotation * 0.8)
        core_final_pos = shell_pos_s[:2] + core_offset_s[:2] * core_active_s
        dia_2d = project(dia_pts, core_final_pos)
        draw_glow_edges(frame, dia_2d, diamond_edges, (255, 100, 0), glow_strength=0.5 + core_active_s * 1.5)

        # HUD Text
        cv2.putText(frame, "STARK TECH CORE MONITOR", (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        status = "CORE EXTRACTED" if core_active_s > 0.5 else "CORE STABLE"
        cv2.putText(frame, f"STATUS: {status}", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if core_active_s > 0.5 else (0, 255, 0), 2)
        
        # Debug Info
        hand_count = len(hand_res.multi_hand_landmarks) if hand_res and hand_res.multi_hand_landmarks else 0
        cv2.putText(frame, f"HANDS DETECTED: {hand_count}", (40, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow("STARK INTERFACE", frame)
        if cv2.waitKey(1) & 0xFF == 27: break
finally:
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    if face_mesh: face_mesh.close()
