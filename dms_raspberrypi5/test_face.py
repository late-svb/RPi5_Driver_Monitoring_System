import time
import glob
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL = "face_landmarker.task"
W, H = 640, 480
USE_PICAMERA = False  # USB webcam: False / CSI ribbon camera: True
CAMERA_PATH = None    # None = auto scan, or set e.g. "/dev/video1"

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [78, 308, 13, 14]


def find_usb_camera():
    import cv2
    if CAMERA_PATH:
        paths = [CAMERA_PATH]
    else:
        paths = sorted(glob.glob("/dev/video*"), key=lambda p: int(p.replace("/dev/video", "")))
    print("candidates:", paths)

    for path in paths:
        cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frame = cap.read()
        if ok and frame is not None and frame.ndim == 3 and frame.shape[2] == 3:
            print("using:", path, "| frame:", frame.shape)
            return cap
        cap.release()
    return None


def open_camera():
    if USE_PICAMERA:
        from picamera2 import Picamera2
        cam = Picamera2()
        cfg = cam.create_preview_configuration(main={"size": (W, H), "format": "RGB888"})
        cam.configure(cfg)
        cam.start()
        time.sleep(1)

        def read():
            frame = cam.capture_array()
            return np.ascontiguousarray(frame[:, :, ::-1])

        return read, "picamera2"

    import cv2
    cap = find_usb_camera()
    if cap is None:
        raise RuntimeError("no usable USB camera found")

    def read():
        ok, frame = cap.read()
        if not ok:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    return read, "opencv"


def pt(lm, i, w, h):
    return np.array([lm[i].x * w, lm[i].y * h])


def ear(lm, idx, w, h):
    p1, p2, p3, p4, p5, p6 = [pt(lm, i, w, h) for i in idx]
    v = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    hz = 2.0 * np.linalg.norm(p1 - p4)
    return v / hz if hz > 0 else 0.0


def mar(lm, w, h):
    left, right, top, bottom = [pt(lm, i, w, h) for i in MOUTH]
    hz = np.linalg.norm(left - right)
    return np.linalg.norm(top - bottom) / hz if hz > 0 else 0.0


def main():
    read, cam_type = open_camera()
    print("camera:", cam_type)

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)

    t0 = time.time()
    last_ts = -1
    frames = 0
    last_print = t0

    try:
        while True:
            rgb = read()
            if rgb is None:
                continue

            ts = int((time.time() - t0) * 1000)
            if ts <= last_ts:
                ts = last_ts + 1
            last_ts = ts

            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(image, ts)
            frames += 1

            now = time.time()
            if now - last_print >= 0.5:
                fps = frames / (now - last_print)
                frames = 0
                last_print = now
                if res.face_landmarks:
                    lm = res.face_landmarks[0]
                    h, w = rgb.shape[:2]
                    e = (ear(lm, LEFT_EYE, w, h) + ear(lm, RIGHT_EYE, w, h)) / 2
                    m = mar(lm, w, h)
                    print(f"FPS {fps:5.1f} | EAR {e:.3f} | MAR {m:.3f}")
                else:
                    print(f"FPS {fps:5.1f} | no face")
    except KeyboardInterrupt:
        print("stopped")
    finally:
        landmarker.close()


if __name__ == "__main__":
    main()