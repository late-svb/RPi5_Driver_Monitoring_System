# Hand gesture image capture for custom YOLO training (based on the rps capture code)
# Screen shows only the camera + a virtual wheel. The wheel is also saved in the image
# (same color for every class). Class / save / burst status is printed in the terminal.
# keys: 1 grip  2 left  3 right  4 palm  0 background  -> select class
#       s = save one,  b = burst on/off (auto save),  q = quit
import os
import glob
import math
import time
import cv2
from test_face import open_camera     # auto scan /dev/video* (avoids video0 / video1 issue)

# save path: ~/rps_capture/<class>_0001.jpg  (all classes in one folder)
SAVE_ROOT = os.path.expanduser("~/rps_capture")
CLASS_KEYS = {
    ord("1"): "grip",        # hands holding the wheel
    ord("2"): "left",        # point left  -> left turn signal
    ord("3"): "right",       # point right -> right turn signal
    ord("4"): "palm",        # open palm   -> wiper
    ord("0"): "background",  # no hand (no labels)
}
BURST_INTERVAL = 0.3         # seconds between auto saves in burst mode
SAVE_MIRRORED = True         # save the mirrored view (same as wheel_demo.py input)

# virtual wheel position (fractions of the frame) - keep equal to hand_common.py
WHEEL_CX, WHEEL_CY, WHEEL_R = 0.50, 0.78, 0.28
WHEEL_ALPHA = 0.85           # wheel opacity (1.0 = solid)

WHEEL_COLOR = (0, 220, 0)    # one fixed color for all classes (must match wheel_demo.py)


def next_number(cls_dir, prefix):
    nums = []
    for f in glob.glob(os.path.join(cls_dir, prefix + "*.jpg")):
        try:
            nums.append(int(os.path.basename(f)[len(prefix):-4]))
        except ValueError:
            pass
    return max(nums, default=0) + 1


def draw_wheel(img, color):
    h, w = img.shape[:2]
    cx, cy, r = int(w * WHEEL_CX), int(h * WHEEL_CY), int(h * WHEEL_R)
    layer = img.copy()
    cv2.circle(layer, (cx, cy), r, color, 10)
    cv2.circle(layer, (cx, cy), int(r * 0.16), color, -1)
    for deg in (180, 0, 90):                       # left, right, bottom spokes
        a = math.radians(deg)
        cv2.line(layer, (cx, cy), (int(cx + r * math.cos(a)), int(cy + r * math.sin(a))), color, 7)
    cv2.addWeighted(layer, WHEEL_ALPHA, img, 1 - WHEEL_ALPHA, 0, img)


def main():
    os.makedirs(SAVE_ROOT, exist_ok=True)
    counts = {name: next_number(SAVE_ROOT, name + "_") for name in CLASS_KEYS.values()}
    print("save dir:", SAVE_ROOT)
    print("next numbers:", counts)

    read, src = open_camera()
    print("camera:", src)

    current = "grip"
    burst = False
    last_save = 0.0
    cv2.namedWindow("cam", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("cam", 640, 480)

    try:
        while True:
            rgb = read()
            if rgb is None:
                continue
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if SAVE_MIRRORED:
                frame = cv2.flip(frame, 1)
            now = time.time()

            # draw the wheel on the frame itself -> shown and saved identically
            draw_wheel(frame, WHEEL_COLOR)
            cv2.imshow("cam", frame)

            key = cv2.waitKey(10) & 0xFF
            if key == ord("q"):
                break
            if key in CLASS_KEYS:
                current = CLASS_KEYS[key]
                print("class ->", current, "| next %s_%04d" % (current, counts[current]))
            if key == ord("b"):
                burst = not burst
                print("burst:", burst)

            if key == ord("s") or (burst and now - last_save >= BURST_INTERVAL):
                path = os.path.join(SAVE_ROOT, "%s_%04d.jpg" % (current, counts[current]))
                if cv2.imwrite(path, frame):
                    print("saved:", path)
                    counts[current] += 1
                    last_save = now
                else:
                    print("save failed:", path)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()