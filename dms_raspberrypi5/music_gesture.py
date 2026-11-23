"""
Thumb-gesture music control + music state + playlist panel

  The Raspberry Pi 5 has no speaker, so the mp3 files are played by the PC browser:
    view.py        -> MusicPlayer (state only: track / play-pause / volume / alerts)
    music_web.py   -> web page at http://<pi-ip>:5000, plays the mp3 with <audio>
  YOLO model classes: hand, phone, thumb_left, thumb_right
    thumb_right -> next track, thumb_left -> previous track   (hold logic is in view.py)

  pip install flask mutagen pillow
  sudo apt install fonts-nanum           (Korean song titles)
  put mp3 files in music/  (or press A while running)
"""
import os
import time
import shutil
import threading

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

try:
    from mutagen.mp3 import MP3          # optional: song length before the browser reports it
except ImportError:
    MP3 = None

# ===== settings =====
MUSIC_DIR = "music"
PANEL_W = 280             # width of the playlist panel to the right of the camera view
START_VOLUME = 0.6
BROWSER_TIMEOUT = 2.0     # no request from the browser this long -> shown as disconnected

FONT_REGULAR = [
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",            # Raspberry Pi (fonts-nanum)
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/malgun.ttf",                                 # Windows
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",                  # macOS
]
FONT_BOLD = [
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "C:/Windows/Fonts/malgunbd.ttf",
]


def draw_action_flash(img, direction, age, dur=0.9):
    """Big arrow on the camera view right after next/prev."""
    if direction is None or age > dur:
        return
    h, w = img.shape[:2]
    cx, cy = w // 2, int(h * 0.30)
    s = 1 if direction == "right" else -1
    col = (255, 200, 0)
    cv2.arrowedLine(img, (cx - s * 70, cy), (cx + s * 70, cy), (0, 0, 0), 16, tipLength=0.45)
    cv2.arrowedLine(img, (cx - s * 70, cy), (cx + s * 70, cy), col, 10, tipLength=0.45)
    text = "NEXT TRACK" if direction == "right" else "PREVIOUS TRACK"
    tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0]
    cv2.putText(img, text, ((w - tw) // 2, cy + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
    cv2.putText(img, text, ((w - tw) // 2, cy + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)


# ======================================================================
# player state (audio itself is played by the browser, see music_web.py)
# ======================================================================
class MusicPlayer:
    def __init__(self, folder=MUSIC_DIR):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.lock = threading.RLock()      # used by view.py (main loop) and the web server threads
        self.tracks, self.idx, self.state = [], 0, "stop"     # state: play / pause / stop
        self.volume = START_VOLUME
        self.seq = 0                       # +1 on every track (re)start -> browser reloads the song
        self._len = {}
        self.msg, self.msg_t = "", 0.0
        self.alerts = {"drowsy": False, "hands_off": False, "phone": False}
        self.web_url = None
        # reported by the browser
        self.last_seen = 0.0
        self.unlocked = False              # True after the user clicked the sound button
        self.rep_seq, self.rep_pos, self.rep_dur, self.rep_t = -1, 0.0, None, 0.0
        self.rescan()

    # ----- playlist -----
    def rescan(self):
        with self.lock:
            cur = self.current()
            self.tracks = sorted(os.path.join(self.folder, f) for f in os.listdir(self.folder)
                                 if f.lower().endswith(".mp3"))
            self.idx = self.tracks.index(cur) if cur in self.tracks else 0
            self.notify("%d곡 불러옴" % len(self.tracks))
        print("playlist: %d tracks in %s/" % (len(self.tracks), self.folder))

    def add_dialog(self):
        """File dialog -> copy selected mp3 files into the music folder."""
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            files = filedialog.askopenfilenames(title="MP3 추가", filetypes=[("MP3", "*.mp3")])
            root.destroy()
        except Exception as e:
            print("file dialog failed (%s) -> copy mp3 files into %s/ and press R" % (e, self.folder))
            self.notify("대화상자 실패: 폴더에 직접 복사")
            return 0
        n = 0
        for f in files:
            dst = os.path.join(self.folder, os.path.basename(f))
            if os.path.abspath(f) != os.path.abspath(dst):
                shutil.copy2(f, dst)
                n += 1
        self.rescan()
        self.notify("%d곡 추가됨" % n)
        return n

    def current(self):
        return self.tracks[self.idx] if self.tracks else None

    def track_path(self, i):
        with self.lock:
            return self.tracks[i] if 0 <= i < len(self.tracks) else None

    @staticmethod
    def name(path):
        return os.path.splitext(os.path.basename(path))[0]

    # ----- playback commands -----
    def play(self, idx=None):
        with self.lock:
            if not self.tracks:
                self.notify("곡 없음")
                return
            if idx is not None:
                self.idx = idx % len(self.tracks)
            self.state = "play"
            self.seq += 1
            self.rep_pos, self.rep_dur, self.rep_t = 0.0, None, time.time()

    def toggle(self):
        with self.lock:
            if self.state == "play":
                self.state = "pause"
            elif self.state == "pause":
                self.state = "play"
                self.rep_t = time.time()
            else:
                self.play()

    def next(self):
        self.play(self.idx + 1)

    def prev(self):
        self.play(self.idx - 1)

    def set_volume(self, v):
        with self.lock:
            self.volume = float(np.clip(v, 0.0, 1.0))

    def change_volume(self, delta):
        self.set_volume(self.volume + delta)

    def set_alerts(self, drowsy, hands_off, phone):
        """Warnings from view.py -> beep + banner in the browser."""
        with self.lock:
            self.alerts = {"drowsy": bool(drowsy), "hands_off": bool(hands_off), "phone": bool(phone)}

    def notify(self, msg):
        self.msg, self.msg_t = msg, time.time()

    # ----- browser side (called by music_web.py) -----
    def status(self):
        with self.lock:
            self.last_seen = time.time()
            cur = self.current()
            return {"seq": self.seq, "idx": self.idx, "state": self.state, "volume": self.volume,
                    "title": self.name(cur) if cur else None,
                    "tracks": [self.name(t) for t in self.tracks],
                    "alerts": dict(self.alerts)}

    def report(self, seq, pos, dur, unlocked):
        with self.lock:
            self.last_seen = time.time()
            self.unlocked = bool(unlocked)
            if seq == self.seq:
                self.rep_seq, self.rep_pos, self.rep_t = seq, float(pos or 0.0), time.time()
                if dur:
                    self.rep_dur = float(dur)

    def ended(self, seq):
        with self.lock:
            if seq == self.seq and self.state == "play":     # seq check: advance only once per song
                self.next()

    def connected(self):
        return time.time() - self.last_seen < BROWSER_TIMEOUT

    # ----- for the panel -----
    def elapsed(self):
        with self.lock:
            if self.state == "stop" or self.rep_seq != self.seq:
                return 0.0
            pos = self.rep_pos
            if self.state == "play" and self.unlocked and self.connected():
                pos += time.time() - self.rep_t
            ln = self.length()
            return min(pos, ln) if ln else pos

    def length(self):
        with self.lock:
            if self.rep_seq == self.seq and self.rep_dur:
                return self.rep_dur
            path = self.current()
        if path is None or MP3 is None:
            return None
        if path not in self._len:
            try:
                self._len[path] = MP3(path).info.length
            except Exception:
                self._len[path] = None
        return self._len[path]


# ======================================================================
# panel UI (drawn with PIL so Korean song titles render)
# ======================================================================
BG, CARD = (24, 26, 32), (40, 43, 52)
WHITE_C, GRAY_C, DIM_C = (240, 240, 240), (150, 152, 160), (205, 205, 210)
ACC, PLAY_C, PAUSE_C = (80, 200, 255), (70, 210, 120), (240, 200, 60)
SEL_C = (40, 70, 90)
BAD_C = (230, 90, 90)


def _load_font(size, bold=False):
    for path in (FONT_BOLD if bold else []) + FONT_REGULAR:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _mmss(s):
    if s is None:
        return "--:--"
    s = int(s)
    return "%d:%02d" % (s // 60, s % 60)


class MusicPanel:
    def __init__(self):
        if not any(os.path.exists(p) for p in FONT_REGULAR):
            print("Korean font not found -> sudo apt install fonts-nanum")
        self.f_title = _load_font(20, True)
        self.f_song = _load_font(17, True)
        self.f_txt = _load_font(14)
        self.f_small = _load_font(12)
        self.rows = []              # (y1, y2, track index) for mouse clicks

    def hit(self, y):
        for y1, y2, i in self.rows:
            if y1 <= y < y2:
                return i
        return None

    @staticmethod
    def _text(d, xy, text, font, fill, anchor="la"):
        try:
            d.text(xy, text, font=font, fill=fill, anchor=anchor)
        except ValueError:                       # bitmap fallback font: no anchor support
            d.text(xy, text, font=font, fill=fill)

    @staticmethod
    def _fit(d, text, font, max_w):
        if d.textlength(text, font=font) <= max_w:
            return text
        while text and d.textlength(text + "…", font=font) > max_w:
            text = text[:-1]
        return text + "…"

    @staticmethod
    def _icon(d, state, x, cy, col):
        if state == "play":
            d.polygon([(x, cy - 6), (x, cy + 6), (x + 10, cy)], fill=col)
        elif state == "pause":
            d.rectangle((x, cy - 6, x + 3, cy + 6), fill=col)
            d.rectangle((x + 7, cy - 6, x + 10, cy + 6), fill=col)
        else:
            d.rectangle((x, cy - 5, x + 10, cy + 5), fill=col)

    def _bar(self, d, x1, y, x2, frac, col, hgt=6):
        d.rounded_rectangle((x1, y, x2, y + hgt), hgt // 2, fill=(70, 72, 82))
        if frac > 0:
            d.rounded_rectangle((x1, y, x1 + max(int((x2 - x1) * min(frac, 1.0)), hgt), y + hgt),
                                hgt // 2, fill=col)

    def render(self, player, gesture, h):
        W = PANEL_W
        img = Image.new("RGB", (W, h), BG)
        d = ImageDraw.Draw(img)
        x0, x1 = 12, W - 12
        t = self._text

        # header: title + address to open on the PC
        t(d, (x0, 10), "MUSIC", self.f_title, WHITE_C)
        if player.web_url:
            t(d, (x1, 15), player.web_url.replace("http://", ""), self.f_small,
              PLAY_C if player.connected() else GRAY_C, "ra")

        # now playing card
        y = 42
        d.rounded_rectangle((x0 - 4, y, x1 + 4, y + 92), 8, fill=CARD)
        label, col = {"play": ("재생 중", PLAY_C), "pause": ("일시정지", PAUSE_C),
                      "stop": ("정지", GRAY_C)}[player.state]
        if not player.connected():
            label, col = "PC 브라우저 미연결", BAD_C
        elif not player.unlocked:
            label, col = "브라우저에서 '소리 켜기' 클릭", PAUSE_C
        self._icon(d, player.state, x0 + 4, y + 15, col)
        t(d, (x0 + 22, y + 15), label, self.f_small, col, "lm")
        cur = player.current()
        song = player.name(cur) if cur else "곡 없음"
        t(d, (x0 + 4, y + 28), self._fit(d, song, self.f_song, x1 - x0 - 8), self.f_song, WHITE_C)
        el, ln = player.elapsed(), player.length()
        self._bar(d, x0 + 4, y + 60, x1 - 4, (el / ln) if ln else 0.0, ACC)
        t(d, (x0 + 4, y + 70), _mmss(el), self.f_small, GRAY_C)
        t(d, (x1 - 4, y + 70), _mmss(ln), self.f_small, GRAY_C, "ra")

        # volume
        y = 144
        t(d, (x0, y + 4), "볼륨", self.f_small, GRAY_C, "lm")
        self._bar(d, x0 + 36, y + 1, x1 - 40, player.volume, ACC)
        t(d, (x1, y + 4), "%d%%" % round(player.volume * 100), self.f_small, GRAY_C, "rm")

        # playlist
        y = 166
        t(d, (x0, y), "재생목록 (%d)" % len(player.tracks), self.f_txt, WHITE_C)
        if player.msg and time.time() - player.msg_t < 2.5:
            t(d, (x1, y + 2), player.msg, self.f_small, ACC, "ra")
        y += 24
        list_bottom = h - 120
        row_h = 22
        self.rows = []
        n = len(player.tracks)
        if n == 0:
            t(d, (x0, y + 4), "music 폴더에 mp3를 넣고 R", self.f_small, GRAY_C)
            t(d, (x0, y + 22), "또는 A 키로 파일 추가", self.f_small, GRAY_C)
        else:
            n_vis = max(1, (list_bottom - y) // row_h)
            start = min(max(player.idx - n_vis // 2, 0), max(n - n_vis, 0))
            for k in range(start, min(start + n_vis, n)):
                ry = y + (k - start) * row_h
                is_cur = k == player.idx
                if is_cur:
                    d.rounded_rectangle((x0 - 4, ry, x1 + 4, ry + row_h - 2), 5, fill=SEL_C)
                cy = ry + row_h // 2 - 1
                t(d, (x0 + 20, cy), str(k + 1), self.f_small, ACC if is_cur else GRAY_C, "rm")
                name = self._fit(d, player.name(player.tracks[k]), self.f_txt, x1 - x0 - 30)
                t(d, (x0 + 28, cy), name, self.f_txt, WHITE_C if is_cur else DIM_C, "lm")
                self.rows.append((ry, ry + row_h, k))
            if n > n_vis:
                t(d, (x1, list_bottom + 2), "%d-%d / %d" % (start + 1, min(start + n_vis, n), n),
                  self.f_small, GRAY_C, "ra")

        # gesture card
        gy = h - 104
        d.rounded_rectangle((x0 - 4, gy, x1 + 4, gy + 58), 8, fill=CARD)
        t(d, (x0 + 2, gy + 6), "엄지 제스처 (좌: 이전 / 우: 다음)", self.f_small, GRAY_C)
        if gesture is None or not gesture.enabled:
            t(d, (x0 + 2, gy + 26), "모델에 thumb 클래스 없음", self.f_txt, BAD_C)
        else:
            if gesture.box is not None:
                t(d, (x1, gy + 6), "conf %.2f" % gesture.conf, self.f_small, GRAY_C, "ra")
            if gesture.dir == "right":
                g_label, g_col = "▶  다음 곡", ACC
            elif gesture.dir == "left":
                g_label, g_col = "◀  이전 곡", ACC
            else:
                g_label, g_col = "대기 중", DIM_C
            t(d, (x0 + 2, gy + 22), g_label, self.f_txt, g_col)
            frac = gesture.progress if gesture.armed else (1.0 if gesture.dir else 0.0)
            self._bar(d, x0 + 2, gy + 44, x1 - 2, frac, PLAY_C if not gesture.armed else ACC, 5)

        # key help
        t(d, (x0, h - 38), "SPACE 재생/일시정지   N/P 다음/이전", self.f_small, GRAY_C)
        t(d, (x0, h - 20), "+/- 볼륨   A 파일 추가   R 새로고침", self.f_small, GRAY_C)

        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
