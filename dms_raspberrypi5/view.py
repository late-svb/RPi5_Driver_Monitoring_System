import os
import time
from collections import deque
from types import SimpleNamespace
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from test_face import open_camera, MODEL, LEFT_EYE, RIGHT_EYE, ear, mar
from music_gesture import MusicPlayer, MusicPanel, draw_action_flash   # [MUSIC]
from music_web import start_web, WEB_PORT                               # [MUSIC] audio plays in the PC browser

# ===== face (drowsiness) =====
CALIB_SEC = 3.0
EAR_RATIO = 0.6
EAR_TH_MIN, EAR_TH_MAX = 0.12, 0.22
EAR_RELEASE = 1.1         # a closed eye counts as open again above threshold * 1.1
ONE_EYE_MIN_SEC = 0.3     # one-eye closure must last this long (ignores blink timing skew)
MAR_TH = 0.40
NOD_DEG = 15.0
EYE_SEC, YAWN_SEC, NOD_SEC = 1.5, 1.5, 1.0
SMOOTH_N = 3
SWAP_EYES = False         # set True if closing your LEFT eye shows RIGHT

# ===== hand / phone / thumb / ear (custom YOLO, exported to ONNX in Colab) =====
DET_ONNX = ["hand_phone_yolo.onnx", "hand_yolo.onnx"]   # first file found is used
DET_CLASSES = ["hand", "phone", "thumb_left", "thumb_right", "v_sign",
               "thumb_up", "thumb_down", "ear"]   # Colab CLASSES order (older models use the first N)
DET_IMGSZ = 320           # must match the export imgsz
CONF_TH = {"hand": 0.35, "phone": 0.40, "thumb_left": 0.45, "thumb_right": 0.45, "v_sign": 0.45,
           "thumb_up": 0.45, "thumb_down": 0.45, "ear": 0.35}
NMS_TH = 0.45
DET_EVERY = 2             # run the detector every N frames (raise if FPS is low)
HANDS_OFF_SEC = 2.0       # no hand on the wheel this long -> warning
PHONE_SEC = 1.0           # phone seen this long -> phone warning
PHONE_HOLD_SEC = 1.0      # keep the warning this long after the phone disappears
THUMB_SEC = 0.5           # thumb direction held this long -> prev / next track
THUMB_GRACE = 0.3         # [MUSIC] a thumb missing for less than this still counts as held (detector flicker)
THUMB_COOLDOWN = 1.0      # [MUSIC] minimum time between two track changes
THUMB_SWAP = False        # [MUSIC] set True if thumb_right goes to the PREVIOUS track
V_SEC = 0.5               # [MUSIC] V sign held this long -> play / pause
V_COOLDOWN = 1.5          # [MUSIC] minimum time between two play / pause toggles
V_RIGHT_ONLY = False      # [MUSIC] True: only a V on the right half of the screen (your right hand) counts
VOL_STEP = 0.1            # [MUSIC] thumb up / down -> volume +10 / -10 %
VOL_SEC = V_SEC           # [MUSIC] same rules as play / pause: hold time
VOL_COOLDOWN = V_COOLDOWN  # [MUSIC] same rules as play / pause: time between two steps
VOL_RIGHT_ONLY = V_RIGHT_ONLY

# ===== looking away (ear count): front = 2 ears, head turned = 1 ear =====
LOOK_SEC = 2.0            # only one ear visible this long -> "EYES ON ROAD" warning
LOOK_SMOOTH = 6           # majority vote over the last N frames (ear count flickers 2 <-> 1)
EAR_FACE_MARGIN = 0.6     # an ear must be within face box +- face width * this (drops hands / phones)

# ===== virtual wheel: must be identical to capture_hand.py (it is part of the training images) =====
WHEEL_CX, WHEEL_CY, WHEEL_R = 0.50, 0.78, 0.28
WHEEL_ALPHA = 0.85
WHEEL_COLOR = (0, 220, 0)
ON_WHEEL_RATIO = 1.5      # hand center within R * 1.5 of the wheel center = hand on wheel

RED, YELLOW, GREEN, BLUE, WHITE = (0, 0, 255), (0, 255, 255), (0, 200, 0), (255, 128, 0), (255, 255, 255)
ORANGE = (0, 165, 255)
PURPLE, PINK = (255, 0, 160), (200, 80, 255)   # thumb_left, thumb_right boxes
TEAL = (200, 200, 0)                            # v_sign box
LIME, MAGENTA = (0, 230, 160), (180, 60, 255)   # thumb_up, thumb_down boxes
GOLD = (0, 215, 255)                            # ear box


class Timer:
    def __init__(self):
        self.since = None

    def update(self, cond, now):
        if cond:
            if self.since is None:
                self.since = now
            return now - self.since
        self.since = None
        return 0.0


class EyeState:
    """Smoothed EAR of one eye + open/closed state with hysteresis."""

    def __init__(self):
        self.buf = deque(maxlen=SMOOTH_N)
        self.closed = False
        self.value = None

    def update(self, raw, th):
        self.buf.append(raw)
        self.value = float(np.mean(self.buf))
        limit = th * EAR_RELEASE if self.closed else th
        self.closed = self.value < limit
        return self.value

    def clear(self):
        self.buf.clear()
        self.closed = False
        self.value = None


class LookAway:
    """Ear count -> looking away. 1 ear in most of the last LOOK_SMOOTH frames = head turned.
    0 ears (detector miss / face hidden) does not count as turned."""

    def __init__(self):
        self.hist = deque(maxlen=LOOK_SMOOTH)
        self.timer = Timer()
        self.cond = False
        self.held = 0.0
        self.n = 0

    def update(self, n_ears, now):
        self.n = n_ears
        self.hist.append(n_ears)
        ones = sum(1 for c in self.hist if c == 1)
        self.cond = ones * 2 > len(self.hist)
        self.held = self.timer.update(self.cond, now)
        return self.cond, self.held

    def clear(self):
        self.hist.clear()
        self.timer.since = None
        self.cond, self.held, self.n = False, 0.0, 0


class Detector:
    """YOLO (ultralytics) ONNX model run with OpenCV DNN - no ultralytics needed on the Pi.
    Works with 1/2/4/5/7/8-class models (hand, phone, thumb_left, thumb_right, v_sign, thumb_up, thumb_down, ear)."""

    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(path)
        self.classes = None               # set from the model output on the first frame
        self.max_conf = {}                # best score per class in the last frame (debug)

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        s = DET_IMGSZ / max(h, w)
        nw, nh = int(round(w * s)), int(round(h * s))
        top, left = (DET_IMGSZ - nh) // 2, (DET_IMGSZ - nw) // 2
        canvas = np.full((DET_IMGSZ, DET_IMGSZ, 3), 114, np.uint8)        # letterbox
        canvas[top:top + nh, left:left + nw] = cv2.resize(bgr, (nw, nh))
        self.net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True))
        raw = self.net.forward()
        raw = raw.reshape(raw.shape[-2], raw.shape[-1])
        out = raw.T if raw.shape[0] < raw.shape[1] else raw               # (N, 4 + nc)
        nc = out.shape[1] - 4
        if self.classes is None:
            self.classes = DET_CLASSES[:nc]
            print("detector classes:", self.classes)

        scores = out[:, 4:]
        cls_ids = scores.argmax(axis=1)
        conf = scores.max(axis=1)
        self.max_conf = {c: float(scores[:, i].max()) for i, c in enumerate(self.classes)}

        dets = []
        for ci, cname in enumerate(self.classes):
            th = CONF_TH.get(cname, 0.4)
            sel = np.where((cls_ids == ci) & (conf >= th))[0]
            if len(sel) == 0:
                continue
            boxes = []
            for cx, cy, bw, bh in out[sel, :4]:
                boxes.append([int((cx - bw / 2 - left) / s), int((cy - bh / 2 - top) / s),
                              int(bw / s), int(bh / s)])
            keep = cv2.dnn.NMSBoxes(boxes, conf[sel].tolist(), th, NMS_TH)
            for k in np.array(keep, dtype=int).flatten():
                x, y, bw, bh = boxes[k]
                dets.append({"cls": cname, "box": (x, y, bw, bh), "conf": float(conf[sel][k]),
                             "center": np.array([x + bw / 2.0, y + bh / 2.0])})
        return dets


BOX_Y0, BOX_STEP = 62, 42   # right-side status boxes: first y, spacing (only active ones are drawn)


def draw_phone_lamp(img, active, now, y1):
    """Phone warning lamp (top right)."""
    w = img.shape[1]
    x1, x2, y2 = w - 150, w - 10, y1 + 34
    lit = active and (now % 0.6) < 0.3
    cv2.rectangle(img, (x1, y1), (x2, y2), (40, 40, 40), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), RED if active else (90, 90, 90), 2)
    cv2.circle(img, (x1 + 18, (y1 + y2) // 2), 10, RED if lit else (70, 70, 70), -1)
    cv2.putText(img, "PHONE", (x1 + 36, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                RED if active else (150, 150, 150), 2)


def draw_thumb_status(img, direction, held, now, y1):
    """Thumb direction box (top right): < LEFT  /  RIGHT >."""
    w = img.shape[1]
    x1, x2, y2 = w - 150, w - 10, y1 + 34
    active = direction is not None
    done = active and held >= THUMB_SEC
    edge = (YELLOW if done else ORANGE) if active else (90, 90, 90)
    cv2.rectangle(img, (x1, y1), (x2, y2), (40, 40, 40), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), edge, 2)
    if direction == "thumb_left":
        text = ("NEXT > %.1f" if THUMB_SWAP else "< PREV %.1f") % held
    elif direction == "thumb_right":
        text = ("< PREV %.1f" if THUMB_SWAP else "NEXT > %.1f") % held
    else:
        text = "THUMB -"
    cv2.putText(img, text, (x1 + 8, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                edge if active else (150, 150, 150), 2)


def draw_v_status(img, active, held, state, y1):
    """V-sign box (top right): shows what the V will do."""
    w = img.shape[1]
    x1, x2, y2 = w - 150, w - 10, y1 + 34
    done = active and held >= V_SEC
    edge = (YELLOW if done else TEAL) if active else (90, 90, 90)
    cv2.rectangle(img, (x1, y1), (x2, y2), (40, 40, 40), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), edge, 2)
    action = "PAUSE" if state == "play" else "PLAY"
    text = ("V %s %.1f" % (action, held)) if active else "V -"
    cv2.putText(img, text, (x1 + 8, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                edge if active else (150, 150, 150), 2)


def draw_play_flash(img, state, age, dur=0.9):
    """Big PLAY / PAUSE text right after a V-sign toggle."""
    if state is None or age > dur:
        return
    h, w = img.shape[:2]
    text = "|| PAUSE" if state != "play" else "> PLAY"
    tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 4)[0][0]
    org = ((w - tw) // 2, int(h * 0.32))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 9)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.4, TEAL, 4)


def draw_vol_status(img, direction, held, volume, y1):
    """Volume box (top right): VOL + / VOL - and the current level."""
    w = img.shape[1]
    x1, x2, y2 = w - 150, w - 10, y1 + 34
    active = direction is not None
    done = active and held >= VOL_SEC
    edge = (YELLOW if done else LIME) if active else (90, 90, 90)
    cv2.rectangle(img, (x1, y1), (x2, y2), (40, 40, 40), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), edge, 2)
    if direction == "thumb_up":
        text = "VOL + %.1f" % held
    elif direction == "thumb_down":
        text = "VOL - %.1f" % held
    else:
        text = "VOL %d%%" % round(volume * 100)
    cv2.putText(img, text, (x1 + 8, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                edge if active else (150, 150, 150), 2)


def draw_vol_flash(img, volume, age, dur=0.9):
    """Big VOL nn% text right after a volume step."""
    if volume is None or age > dur:
        return
    h, w = img.shape[:2]
    text = "VOL %d%%" % round(volume * 100)
    tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 4)[0][0]
    org = ((w - tw) // 2, int(h * 0.32))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 9)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.4, LIME, 4)


def draw_look_status(img, look, side, y1):
    """Looking-away box (top right)."""
    w = img.shape[1]
    x1, x2, y2 = w - 150, w - 10, y1 + 34
    done = look.cond and look.held >= LOOK_SEC
    edge = (RED if done else ORANGE) if look.cond else (GREEN if look.n >= 2 else (90, 90, 90))
    cv2.rectangle(img, (x1, y1), (x2, y2), (40, 40, 40), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), edge, 2)
    if look.cond:
        text = "%s %.1f" % ({"left": "< LOOK", "right": "LOOK >"}.get(side, "LOOK"), look.held)
    else:
        text = "EARS %d" % look.n
    cv2.putText(img, text, (x1 + 8, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, edge, 2)


def draw_wheel(img, color):
    h, w = img.shape[:2]
    cx, cy, r = int(w * WHEEL_CX), int(h * WHEEL_CY), int(h * WHEEL_R)
    layer = img.copy()
    cv2.circle(layer, (cx, cy), r, color, 10)
    cv2.circle(layer, (cx, cy), int(r * 0.16), color, -1)
    for deg in (180, 0, 90):                       # left, right, bottom spokes
        a = np.radians(deg)
        cv2.line(layer, (cx, cy), (int(cx + r * np.cos(a)), int(cy + r * np.sin(a))), color, 7)
    cv2.addWeighted(layer, WHEEL_ALPHA, img, 1 - WHEEL_ALPHA, 0, img)


def on_wheel(center, w, h):
    c = np.array([w * WHEEL_CX, h * WHEEL_CY])
    return np.linalg.norm(center - c) <= h * WHEEL_R * ON_WHEEL_RATIO


def near_face(center, fbox):
    """True if an ear center is around the face box (display coords). No face -> accept."""
    if fbox is None:
        return True
    x1, y1, x2, y2 = fbox
    fw, fh = x2 - x1, y2 - y1
    return (x1 - fw * EAR_FACE_MARGIN <= center[0] <= x2 + fw * EAR_FACE_MARGIN
            and y1 - fh * 0.3 <= center[1] <= y2 + fh * 0.2)


def head_pitch(matrix):
    R = np.array(matrix)[:3, :3]
    R = R / np.linalg.norm(R, axis=0)
    return float(np.degrees(np.arctan2(R[2, 1], R[2, 2])))


def angle_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def put(img, text, y, color, scale=0.7, x=10):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    l_idx, r_idx = (RIGHT_EYE, LEFT_EYE) if SWAP_EYES else (LEFT_EYE, RIGHT_EYE)

    read, cam_type = open_camera()
    print("camera:", cam_type)
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_facial_transformation_matrixes=True,
    )
    model = vision.FaceLandmarker.create_from_options(opts)

    det = None
    det_path = next((p for p in DET_ONNX if os.path.exists(p)), None)
    if det_path:
        det = Detector(det_path)
        print("detector model:", det_path)
    else:
        print("detector model not found (%s) -> face only" % ", ".join(DET_ONNX))

    # [MUSIC] music state + playlist panel; the PC browser plays the sound (Pi 5 has no speaker)
    player = MusicPlayer()
    url = start_web(player, WEB_PORT)
    print("music web player: open %s on the PC browser and click the sound button" % url)
    panel = MusicPanel()
    gstate = SimpleNamespace(enabled=False, box=None, conf=0.0, dir=None, armed=True, progress=0.0)
    flash_dir, flash_t = None, 0.0
    last_fire = -1e9
    thumb_seen_t = -1e9
    ui = {"cam_w": 10 ** 9}

    def on_mouse(event, x, y, flags, param):       # click a song in the playlist to play it
        if event == cv2.EVENT_LBUTTONDOWN and x >= ui["cam_w"]:
            i = panel.hit(y)
            if i is not None:
                player.play(i)

    cv2.namedWindow("drowsy", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("drowsy", on_mouse)
    eye_l, eye_r = EyeState(), EyeState()
    both_t, left_t, right_t = Timer(), Timer(), Timer()
    yawn_t, nod_t, hands_off_t, phone_t = Timer(), Timer(), Timer(), Timer()
    phone_last = -1e9
    thumb_t = Timer()
    thumb_dir = None           # direction currently held
    thumb_fired = False        # True after the held direction was counted once
    thumb_count = {"thumb_left": 0, "thumb_right": 0}
    v_t = Timer()              # [MUSIC] V sign -> play / pause
    v_fired, v_last_fire, v_seen_t = False, -1e9, -1e9
    v_flash_state, v_flash_t = None, 0.0
    vol_t = Timer()            # [MUSIC] thumb up / down -> volume
    vol_dir, vol_fired, vol_last_fire, vol_seen_t = None, False, -1e9, -1e9
    vol_flash, vol_flash_t = None, 0.0
    look = LookAway()          # [EAR] one ear visible -> looking away
    look_side = None
    calib = {"l": [], "r": [], "pitch": []}
    calib_start, base = None, None
    dets = []
    frame_no = 0
    t0 = time.time()
    last_ts = -1

    while True:
        rgb = read()
        if rgb is None:
            continue
        now = time.time()
        ts = int((now - t0) * 1000)
        if ts <= last_ts:
            ts = last_ts + 1
        last_ts = ts
        h, w = rgb.shape[:2]

        # ---------- face model (raw camera image) ----------
        res = model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

        # ---------- display / hand-model image: mirrored + wheel (same as training) ----------
        disp = cv2.flip(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 1)
        draw_wheel(disp, WHEEL_COLOR)
        if det is not None and frame_no % DET_EVERY == 0:
            dets = det.detect(disp)              # run before any other overlay is drawn
        frame_no += 1

        def mx(x):                               # raw x -> mirrored display x
            return w - 1 - x

        face = bool(res.face_landmarks)
        m = pitch = dp = None
        fbox = None                              # [EAR] face box + nose x in display coords
        nose_x = None
        if face:
            lm = res.face_landmarks[0]
            th_l = base["th_l"] if base else 0.0
            th_r = base["th_r"] if base else 0.0
            eye_l.update(ear(lm, l_idx, w, h), th_l)
            eye_r.update(ear(lm, r_idx, w, h), th_r)
            m = float(mar(lm, w, h))
            if res.facial_transformation_matrixes:
                pitch = head_pitch(res.facial_transformation_matrixes[0])
            fx = [mx(p.x * w) for p in lm]
            fy = [p.y * h for p in lm]
            fbox = (min(fx), min(fy), max(fx), max(fy))
            nose_x = mx(lm[1].x * w)
        else:
            eye_l.clear()
            eye_r.clear()

        # ---------- hands on wheel / phone / thumb / ears ----------
        hands_off = False
        phone_warn = False
        phone_seen = False
        look_warn = False
        n_on = 0
        thumb_held = 0.0
        v_on, v_held = False, 0.0
        vol_held = 0.0
        if det is not None:
            ears = []
            thumbs = [d for d in dets if d["cls"] in ("thumb_left", "thumb_right")]
            best = max(thumbs, key=lambda d: d["conf"]) if thumbs else None
            best_thumb = best["cls"] if best else None
            if best_thumb:
                thumb_seen_t = now
            elif thumb_dir and now - thumb_seen_t < THUMB_GRACE:
                best_thumb = thumb_dir                # short dropout -> keep holding
            for d in dets:
                x, y, bw, bh = d["box"]
                if d["cls"] == "ear":
                    if not near_face(d["center"], fbox):
                        continue                      # not next to the face -> ignore
                    ears.append(d)
                    cv2.rectangle(disp, (x, y), (x + bw, y + bh), GOLD, 2)
                    put(disp, "EAR %.2f" % d["conf"], max(y - 6, 16), GOLD, 0.45, max(0, x - 4))
                    continue
                if d["cls"] == "phone":
                    phone_seen = True
                    col, label = RED, "PHONE"
                elif d["cls"] == "thumb_left":
                    col, label = PURPLE, "THUMB L"
                elif d["cls"] == "thumb_right":
                    col, label = PINK, "THUMB R"
                elif d["cls"] == "v_sign":
                    col, label = TEAL, "V SIGN"
                elif d["cls"] == "thumb_up":
                    col, label = LIME, "THUMB UP"
                elif d["cls"] == "thumb_down":
                    col, label = MAGENTA, "THUMB DOWN"
                else:
                    inside = on_wheel(d["center"], w, h)
                    n_on += inside
                    col, label = (GREEN, "ON WHEEL") if inside else (ORANGE, "OFF WHEEL")
                cv2.rectangle(disp, (x, y), (x + bw, y + bh), col, 3)
                text = "%s %.2f" % (label, d["conf"])
                tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0][0]
                put(disp, text, max(y - 8, 18), col, 0.55, max(0, min(x, w - tw - 4)))
            off_held = hands_off_t.update(n_on == 0, now)
            hands_off = n_on == 0 and off_held >= HANDS_OFF_SEC
            if phone_t.update(phone_seen, now) >= PHONE_SEC:
                phone_last = now
            phone_warn = now - phone_last <= PHONE_HOLD_SEC

            # [EAR] front = 2 ears, head turned = 1 ear (held LOOK_SEC -> warning)
            if "ear" in det.classes:
                look.update(min(len(ears), 2), now)
                look_warn = look.cond and look.held >= LOOK_SEC
                if len(ears) == 1 and nose_x is not None:
                    # mirrored view: visible ear left of the nose -> face turned to the right
                    look_side = "right" if ears[0]["center"][0] < nose_x else "left"
                elif not look.cond:
                    look_side = None

            # thumb direction: fire once per hold -> previous / next track
            if best_thumb != thumb_dir:              # direction changed -> restart the hold
                thumb_dir, thumb_fired = best_thumb, False
                thumb_t.since = None
            thumb_held = thumb_t.update(best_thumb is not None, now)
            if (thumb_dir and not thumb_fired and thumb_held >= THUMB_SEC
                    and now - last_fire >= THUMB_COOLDOWN):
                thumb_fired = True
                last_fire = now
                thumb_count[thumb_dir] += 1
                go_next = (thumb_dir == "thumb_right") != THUMB_SWAP
                if go_next:
                    player.next()
                    flash_dir, flash_t = "right", now
                else:
                    player.prev()
                    flash_dir, flash_t = "left", now
                print("THUMB %s  (count L %d / R %d)" % (
                    "-> next" if go_next else "-> prev",
                    thumb_count["thumb_left"], thumb_count["thumb_right"]))

            # [MUSIC] V sign: fire once per hold -> play / pause
            vs = [d for d in dets if d["cls"] == "v_sign"
                  and (not V_RIGHT_ONLY or d["center"][0] > w / 2)]
            if vs:
                v_seen_t = now
            v_on = bool(vs) or now - v_seen_t < THUMB_GRACE      # short dropout -> keep holding
            v_held = v_t.update(v_on, now)
            if not v_on:
                v_fired = False
            if vs and not v_fired and v_held >= V_SEC and now - v_last_fire >= V_COOLDOWN:
                v_fired, v_last_fire = True, now
                player.toggle()
                v_flash_state, v_flash_t = player.state, now
                print("V SIGN -> %s" % player.state)

            # [MUSIC] thumb up / down: same rules as the V sign -> volume +/- VOL_STEP
            vt = [d for d in dets if d["cls"] in ("thumb_up", "thumb_down")
                  and (not VOL_RIGHT_ONLY or d["center"][0] > w / 2)]
            cur = max(vt, key=lambda d: d["conf"])["cls"] if vt else None
            if cur:
                vol_seen_t = now
            elif vol_dir and now - vol_seen_t < THUMB_GRACE:
                cur = vol_dir                         # short dropout -> keep holding
            if cur != vol_dir:                        # direction changed / released -> new hold
                vol_dir, vol_fired = cur, False
                vol_t.since = None
            vol_held = vol_t.update(cur is not None, now)
            if vt and not vol_fired and vol_held >= VOL_SEC and now - vol_last_fire >= VOL_COOLDOWN:
                vol_fired, vol_last_fire = True, now
                player.change_volume(VOL_STEP if vol_dir == "thumb_up" else -VOL_STEP)
                vol_flash, vol_flash_t = player.volume, now
                print("THUMB %s -> volume %d%%" % ("UP" if vol_dir == "thumb_up" else "DOWN",
                                                  round(player.volume * 100)))

            # [MUSIC] state for the playlist panel
            gstate.enabled = bool(det.classes) and "thumb_left" in det.classes
            gstate.dir = None if thumb_dir is None else (
                "right" if (thumb_dir == "thumb_right") != THUMB_SWAP else "left")
            gstate.armed = not thumb_fired
            gstate.progress = min(thumb_held / THUMB_SEC, 1.0) if thumb_dir else 0.0
            gstate.box = best["box"] if best else None
            gstate.conf = best["conf"] if best else 0.0
        draw_action_flash(disp, flash_dir, now - flash_t)
        draw_play_flash(disp, v_flash_state, now - v_flash_t)
        draw_vol_flash(disp, vol_flash, now - vol_flash_t)

        # ---------- drowsiness ----------
        drowsy = False
        if base is None:
            if face:
                if calib_start is None:
                    calib_start = now
                calib["l"].append(eye_l.value)
                calib["r"].append(eye_r.value)
                if pitch is not None:
                    calib["pitch"].append(pitch)
                if now - calib_start >= CALIB_SEC:
                    b_l = float(np.median(calib["l"]))
                    b_r = float(np.median(calib["r"]))
                    base = {
                        "th_l": float(np.clip(b_l * EAR_RATIO, EAR_TH_MIN, EAR_TH_MAX)),
                        "th_r": float(np.clip(b_r * EAR_RATIO, EAR_TH_MIN, EAR_TH_MAX)),
                        "pitch": float(np.median(calib["pitch"])) if calib["pitch"] else None,
                    }
                    print("baseline EAR  L %.3f -> th %.3f | R %.3f -> th %.3f" % (
                        b_l, base["th_l"], b_r, base["th_r"]))
            remain = CALIB_SEC - (now - calib_start) if calib_start else CALIB_SEC
            put(disp, "CALIBRATING %.1fs" % max(remain, 0), 30, BLUE)
            put(disp, "look ahead, eyes open", 60, BLUE, 0.6)
        else:
            if face and pitch is not None and base["pitch"] is not None:
                dp = angle_diff(pitch, base["pitch"])

            l_closed = face and eye_l.closed
            r_closed = face and eye_r.closed
            both = l_closed and r_closed
            left_only = l_closed and not r_closed
            right_only = r_closed and not l_closed
            both_held = both_t.update(both, now)
            left_held = left_t.update(left_only, now)
            right_held = right_t.update(right_only, now)

            yawn_cond = face and m > MAR_TH
            yawn_held = yawn_t.update(yawn_cond, now)
            if face:
                nod_cond = dp is not None and dp > NOD_DEG
            else:
                nod_cond = nod_t.since is not None
            nod_held = nod_t.update(nod_cond, now)

            if both and both_held >= EYE_SEC:
                put(disp, "BOTH EYES CLOSED %.1fs -> DROWSY" % both_held, 30, RED)
                drowsy = True
            elif both:
                put(disp, "BOTH EYES CLOSED %.1fs" % both_held, 30, YELLOW)
            elif left_only and left_held >= ONE_EYE_MIN_SEC:
                put(disp, "LEFT EYE CLOSED %.1fs" % left_held, 30, ORANGE)
            elif right_only and right_held >= ONE_EYE_MIN_SEC:
                put(disp, "RIGHT EYE CLOSED %.1fs" % right_held, 30, ORANGE)
            else:
                put(disp, "eyes open", 30, GREEN)

            y = 60
            for on_text, off_text, held, cond, sec in [
                ("YAWN", "mouth closed", yawn_held, yawn_cond, YAWN_SEC),
                ("HEAD DOWN", "head up", nod_held, nod_cond, NOD_SEC),
            ]:
                if cond and held >= sec:
                    put(disp, "%s %.1fs -> DROWSY" % (on_text, held), y, RED)
                    drowsy = True
                elif cond:
                    put(disp, "%s %.1fs" % (on_text, held), y, YELLOW)
                else:
                    put(disp, off_text, y, GREEN)
                y += 30
            if not face:
                put(disp, "NO FACE", y, YELLOW)

        # hand status line (top right)
        if det is None:
            put(disp, "NO HAND MODEL", 30, YELLOW, 0.55, w - 175)
        else:
            col = RED if hands_off else (GREEN if n_on == 2 else YELLOW)
            put(disp, "HANDS ON WHEEL %d" % n_on, 30, col, 0.55, w - 200)
            by = BOX_Y0                               # only active functions get a box
            if phone_seen or phone_warn:
                draw_phone_lamp(disp, phone_warn, now, by)
                by += BOX_STEP
            if thumb_dir is not None:
                draw_thumb_status(disp, thumb_dir, thumb_held, now, by)
                by += BOX_STEP
            if v_on:
                draw_v_status(disp, v_on, v_held, player.state, by)
                by += BOX_STEP
            if vol_dir is not None:
                draw_vol_status(disp, vol_dir, vol_held, player.volume, by)
                by += BOX_STEP
            if look.cond:
                draw_look_status(disp, look, look_side, by)
                by += BOX_STEP

        # ---------- warnings ----------
        warnings = []
        if drowsy:
            warnings.append(("DROWSY!", 2.0))
        if hands_off:
            warnings.append(("HANDS OFF WHEEL!", 1.2))
        if phone_warn:
            warnings.append(("PHONE IN USE!", 1.2))
        if look_warn:
            warnings.append(("EYES ON ROAD!", 1.2))
        player.set_alerts(drowsy, hands_off, phone_warn)   # [MUSIC] beep + banner in the browser
        if warnings:
            cv2.rectangle(disp, (0, 0), (w - 1, h - 1), RED, 12)
            y = h // 2 - 25 * (len(warnings) - 1)
            for text, sc in warnings:
                tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, sc, 3)[0][0]
                put(disp, text, y, RED, scale=sc, x=(w - tw) // 2)
                y += 55

        # [MUSIC] camera view + playlist panel side by side
        ui["cam_w"] = w
        cv2.imshow("drowsy", np.hstack([disp, panel.render(player, gstate, h)]))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            base, calib_start = None, None
            calib = {"l": [], "r": [], "pitch": []}
            eye_l.clear()
            eye_r.clear()
            look.clear()
            print("recalibrating...")
        # [MUSIC] keyboard controls
        elif key == ord(" "):
            player.toggle()
            v_flash_state, v_flash_t = player.state, now
        elif key == ord("n"):
            player.next()
            flash_dir, flash_t = "right", now
        elif key == ord("p"):
            player.prev()
            flash_dir, flash_t = "left", now
        elif key in (ord("+"), ord("=")):
            player.change_volume(+VOL_STEP)
            vol_flash, vol_flash_t = player.volume, now
        elif key == ord("-"):
            player.change_volume(-VOL_STEP)
            vol_flash, vol_flash_t = player.volume, now
        elif key == ord("a"):
            player.add_dialog()
        elif key == ord("r"):
            player.rescan()

    model.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()