"""
Web audio for the music player.
The Raspberry Pi 5 has no speaker, so the PC browser plays the mp3 files:
  open http://<pi-ip>:5000 on the PC (same network) and click the sound button once.
The page follows MusicPlayer (track / play-pause / volume) every 0.2 s and also
beeps + shows a banner while view.py reports a warning (drowsy / hands off / phone).
"""
import os
import socket
import logging
import threading
from flask import Flask, jsonify, request, send_file, abort

WEB_PORT = 5000


def local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))       # no packet is sent, only picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def create_app(player):
    app = Flask(__name__)

    @app.route("/")
    def index():
        return PAGE

    @app.route("/status")
    def status():
        return jsonify(player.status())

    @app.route("/music/<int:i>")
    def music(i):
        path = player.track_path(i)
        if path is None:
            abort(404)
        return send_file(os.path.abspath(path), mimetype="audio/mpeg", conditional=True)

    @app.route("/report", methods=["POST"])
    def report():
        d = request.get_json(silent=True) or {}
        player.report(d.get("seq"), d.get("pos"), d.get("dur"), d.get("unlocked"))
        if d.get("ended"):
            player.ended(d.get("seq"))
        return "ok"

    @app.route("/cmd/<name>", methods=["POST"])
    def cmd(name):
        d = request.get_json(silent=True) or {}
        try:
            if name == "toggle":
                player.toggle()
            elif name == "next":
                player.next()
            elif name == "prev":
                player.prev()
            elif name == "play":
                player.play(int(d["idx"]))
            elif name == "volume":
                player.set_volume(float(d["v"]))
            else:
                abort(400)
        except (KeyError, TypeError, ValueError):
            abort(400)
        return "ok"

    return app


def start_web(player, port=WEB_PORT):
    """Start the web server in a background thread. Returns the address to open on the PC."""
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    app = create_app(player)

    def run():
        try:
            app.run(host="0.0.0.0", port=port, threaded=True, use_reloader=False)
        except OSError as e:
            print("web server failed on port %d (%s) -> is demo.py / preview.py still running?" % (port, e))

    threading.Thread(target=run, daemon=True).start()
    url = "http://%s:%d" % (local_ip(), port)
    player.web_url = url
    return url


PAGE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>운전 중 음악</title>
<style>
:root{--bg:#141c24;--panel:#1d2833;--line:#2c3a48;--fg:#e8edf1;--dim:#8a97a5;--amber:#f2a93b;--red:#ff4f3f}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
  font-family:"Malgun Gothic","Apple SD Gothic Neo","Noto Sans KR","NanumGothic",sans-serif}
.wrap{max-width:560px;margin:0 auto;padding:24px 20px 40px}
button{font:inherit;color:inherit;cursor:pointer}
button:focus-visible,input:focus-visible,li:focus-visible{outline:2px solid var(--amber);outline-offset:2px}

#gate{position:fixed;inset:0;z-index:10;background:rgba(10,14,18,.92);
  display:flex;flex-direction:column;align-items:center;justify-content:center;gap:14px;text-align:center;padding:20px}
#gate button{font-size:22px;font-weight:bold;padding:18px 40px;border:0;border-radius:40px;background:var(--amber);color:#1b1307}
#gate p{margin:0;color:var(--dim);font-size:14px;line-height:1.6}

#alert{display:none;margin-bottom:18px;padding:16px;border-radius:10px;background:var(--red);
  color:#fff;font-size:24px;font-weight:bold;text-align:center}
#alert.on{display:block;animation:blink .6s steps(2) infinite}
@keyframes blink{50%{background:#8e1d14}}
@media (prefers-reduced-motion:reduce){#alert.on{animation:none}}

.now{padding:4px 0 22px;border-bottom:1px solid var(--line)}
#state{font-size:14px;color:var(--amber)}
#title{margin:8px 0 18px;font-size:30px;font-weight:bold;line-height:1.25;word-break:keep-all;overflow-wrap:anywhere}
.gauge{position:relative;height:10px;border-radius:5px;background:var(--line);overflow:hidden}
#prog{position:absolute;inset:0 auto 0 0;width:0;background:var(--amber)}
.time{display:flex;justify-content:space-between;margin-top:6px;font-size:13px;color:var(--dim);font-variant-numeric:tabular-nums}
.ctl{display:flex;justify-content:center;align-items:center;gap:18px;margin-top:18px}
.ctl button{width:56px;height:56px;border:1px solid var(--line);border-radius:50%;background:var(--panel);font-size:18px}
.ctl #pp{width:72px;height:72px;border:0;background:var(--amber);color:#1b1307;font-size:26px}
.vol{display:flex;align-items:center;gap:12px;margin-top:20px;font-size:14px;color:var(--dim)}
.vol input{flex:1;accent-color:var(--amber)}
.vol b{min-width:42px;text-align:right;color:var(--fg);font-weight:normal;font-variant-numeric:tabular-nums}

h2{margin:24px 0 8px;font-size:16px;font-weight:bold}
ol{list-style:none;margin:0;padding:0}
li{display:flex;gap:12px;padding:10px 8px;border-radius:8px;cursor:pointer;color:var(--dim)}
li:hover{background:var(--panel)}
li.cur{color:var(--fg);background:var(--panel);box-shadow:inset 3px 0 0 var(--amber)}
li span{min-width:24px;text-align:right;font-variant-numeric:tabular-nums}
.empty{color:var(--dim);font-size:14px;line-height:1.6}
#conn{margin-top:28px;font-size:13px;color:var(--dim);text-align:center}
#conn.bad{color:var(--red)}
</style></head><body>

<div id="gate">
  <button id="gatebtn" onclick="unlock()">소리 켜기</button>
  <p>브라우저는 클릭 전에는 소리를 낼 수 없습니다.<br>한 번 누르면 이 PC 스피커로 음악과 경고음이 나옵니다.</p>
</div>

<div class="wrap">
  <div id="alert" role="alert"></div>
  <section class="now">
    <div id="state">연결 중</div>
    <div id="title">-</div>
    <div class="gauge"><div id="prog"></div></div>
    <div class="time"><span id="cur">0:00</span><span id="dur">0:00</span></div>
    <div class="ctl">
      <button onclick="cmd('prev')" aria-label="이전 곡">&#9198;</button>
      <button id="pp" onclick="cmd('toggle')" aria-label="재생/일시정지">&#9654;</button>
      <button onclick="cmd('next')" aria-label="다음 곡">&#9197;</button>
    </div>
    <label class="vol">볼륨 <input id="vol" type="range" min="0" max="100" oninput="setVol(this.value)"><b id="volv">-</b></label>
  </section>
  <h2 id="lh">재생목록</h2>
  <ol id="list"></ol>
  <div id="conn">Pi에 연결 중</div>
</div>
<audio id="au" preload="auto"></audio>

<script>
const $ = id => document.getElementById(id);
const au = $('au');
let unlocked = false, curSeq = -1, endedSeq = -1, ctx = null, lastBeep = 0, volTouch = 0, listKey = null;
const STATE = {play: '재생 중', pause: '일시정지', stop: '정지'};
const ALERT = {drowsy: '졸음 경고 - 휴식하세요', hands_off: '핸들을 잡으세요', phone: '휴대폰을 내려놓으세요'};
const mmss = s => (isFinite(s) && s > 0) ? Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0') : '0:00';

function post(url, body){
  return fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'},
                     body: JSON.stringify(body || {})}).catch(() => {});
}
function cmd(name, body){ post('/cmd/' + name, body); }
function setVol(v){ volTouch = Date.now(); $('volv').textContent = v + '%'; cmd('volume', {v: v / 100}); }
function unlock(){
  unlocked = true;
  ctx = new (window.AudioContext || window.webkitAudioContext)();
  $('gate').style.display = 'none';
}
function beep(){
  if(!ctx) return;
  const o = ctx.createOscillator(), g = ctx.createGain();
  o.frequency.value = 880; g.gain.value = 0.3;
  o.connect(g); g.connect(ctx.destination);
  o.start(); o.stop(ctx.currentTime + 0.25);
}
function report(extra){
  if(curSeq < 0) return;
  post('/report', Object.assign({seq: curSeq, pos: au.currentTime || 0,
       dur: isFinite(au.duration) ? au.duration : null, unlocked: unlocked}, extra || {}));
}
au.addEventListener('ended', () => { endedSeq = curSeq; report({ended: true}); });

function renderList(s){
  const key = s.tracks.join('\n');
  if(key !== listKey){
    listKey = key;
    const ol = $('list'); ol.innerHTML = '';
    if(!s.tracks.length){
      const p = document.createElement('li'); p.className = 'empty';
      p.textContent = 'Pi의 music 폴더에 mp3를 넣고 view.py 창에서 R을 누르세요.';
      ol.appendChild(p);
    }
    s.tracks.forEach((name, i) => {
      const li = document.createElement('li'); li.tabIndex = 0;
      const n = document.createElement('span'); n.textContent = i + 1;
      const t = document.createElement('div'); t.textContent = name;
      li.append(n, t);
      li.onclick = () => cmd('play', {idx: i});
      li.onkeydown = e => { if(e.key === 'Enter') cmd('play', {idx: i}); };
      ol.appendChild(li);
    });
    $('lh').textContent = '재생목록 ' + s.tracks.length + '곡';
  }
  [...$('list').children].forEach((li, i) => li.classList.toggle('cur', i === s.idx && s.tracks.length > 0));
}

async function poll(){
  try{
    const s = await (await fetch('/status')).json();
    $('conn').textContent = 'Pi 연결됨'; $('conn').className = '';

    if(s.seq !== curSeq){                       // new song requested on the Pi
      curSeq = s.seq;
      if(s.title !== null){ au.src = '/music/' + s.idx + '?v=' + s.seq; au.load(); }
    }
    const alerts = Object.keys(ALERT).filter(k => s.alerts && s.alerts[k]);
    au.volume = s.volume * (alerts.length ? 0.3 : 1);        // music quieter during a warning
    const want = s.state === 'play' && s.title !== null && endedSeq !== curSeq;
    if(unlocked && want && au.paused) au.play().catch(() => {});
    if(!want && !au.paused) au.pause();

    $('state').textContent = STATE[s.state] || s.state;
    $('title').textContent = s.title || '곡 없음';
    $('pp').innerHTML = s.state === 'play' ? '&#10074;&#10074;' : '&#9654;';
    if(Date.now() - volTouch > 1000){
      $('vol').value = Math.round(s.volume * 100);
      $('volv').textContent = Math.round(s.volume * 100) + '%';
    }
    renderList(s);

    const box = $('alert');
    box.textContent = alerts.map(k => ALERT[k]).join(' / ');
    box.classList.toggle('on', alerts.length > 0);
    if(alerts.length && Date.now() - lastBeep > 700){ beep(); lastBeep = Date.now(); }
  }catch(e){
    $('conn').textContent = 'Pi에 연결할 수 없습니다. view.py가 실행 중인지, 같은 네트워크인지 확인하세요.';
    $('conn').className = 'bad';
  }
  setTimeout(poll, 200);
}

setInterval(() => {
  const d = au.duration;
  $('prog').style.width = (isFinite(d) && d > 0 ? au.currentTime / d * 100 : 0) + '%';
  $('cur').textContent = mmss(au.currentTime);
  $('dur').textContent = mmss(d);
}, 250);
setInterval(report, 500);
poll();
</script>
</body></html>"""
