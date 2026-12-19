#!/usr/bin/env python3
"""Order page for the Go2 delivery demo: pick a room in the browser, the robot brings the order.

    source go2_nav/env.sh
    python3 go2_app/server.py                      # then open http://127.0.0.1:8090

Needs the twin (--scene hub), go2_ctrl on a walking policy and nav.launch.py with maps/hub_3d.db: the
server only starts go2_nav/delivery.py for each order and shows what it reports (stage of the order and the
robot's true pose). One order at a time. Listens on 127.0.0.1 only.

    GET  /api/state            what the page shows: order, stage, robot pose, the path walked so far
    POST /api/order {"room"}   place an order (409 while another one is on its way)
    GET  /api/state?replay=T   the same state as it was at wall time T, from the log (--log): used by
                               tools/render_ui.py to draw the page for a recorded run
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--port", type=int, default=8090)
parser.add_argument("--places", default=os.path.join(PROJECT, "assets", "hub", "places.json"))
parser.add_argument("--status", default="/tmp/go2_order_status.json", help="File delivery.py keeps up to date.")
parser.add_argument("--log", default="", help="Append every state change to this file (JSON lines), for replay.")
parser.add_argument("--wait", type=float, default=5.0, help="Pause for loading and handing over [s].")
parser.add_argument("--no_orders", action="store_true", help="Replay only: never start delivery.py.")
args = parser.parse_args()

with open(args.places) as f:
    PLACES = json.load(f)["places"]
HOME = PLACES["home"]
ROOMS = [name for name in PLACES if name.startswith("room_")]

lock = threading.Lock()
state = {"room": "", "stage": "idle", "parcel": False, "t0": 0.0, "x": HOME["x"], "y": HOME["y"],
         "yaw": 0.0, "trace": [], "history": []}
proc = None


def log(entry):
    if args.log:
        with open(args.log, "a") as f:
            f.write(json.dumps(entry) + "\n")


def watch():
    """Follow the status file of the running delivery."""
    global proc
    seen = 0.0
    while True:
        time.sleep(0.1)
        with lock:
            running = proc is not None and proc.poll() is None
            if proc is not None and not running:  # delivery.py ended
                ok = proc.returncode == 0
                if state["stage"] not in ("done", "failed"):
                    state["stage"] = "done" if ok else "failed"
                state["history"].append({"room": state["room"], "ok": ok, "s": round(time.time() - state["t0"])})
                state["elapsed"] = time.time() - state["t0"]
                proc = None
                log(dict(t=time.time(), event="end", ok=ok, **{k: state[k] for k in ("room", "stage", "x", "y", "yaw", "parcel", "t0")}))
            if not running:
                continue
            try:
                with open(args.status) as f:
                    s = json.load(f)
            except (OSError, ValueError):
                continue
            if s["t"] <= seen:
                continue
            seen = s["t"]
            for k in ("stage", "parcel", "x", "y", "yaw"):
                state[k] = s[k]
            if not state["trace"] or abs(state["trace"][-1][0] - s["x"]) + abs(state["trace"][-1][1] - s["y"]) > 0.05:
                state["trace"].append([s["x"], s["y"]])
            log(dict(s, room=state["room"], t0=state["t0"]))


def snapshot():
    with lock:
        out = {k: state[k] for k in ("room", "stage", "parcel", "x", "y", "yaw", "trace", "history")}
        busy = proc is not None
        out["busy"] = busy
        out["elapsed"] = round(time.time() - state["t0"], 1) if busy else round(state.get("elapsed", 0.0), 1)
    return out


def replay(t):
    """State at wall time t, rebuilt from the log."""
    out = {"room": "", "stage": "idle", "parcel": False, "x": HOME["x"], "y": HOME["y"], "yaw": 0.0, "trace": [],
           "history": [], "busy": False, "elapsed": 0.0}
    with open(args.log) as f:
        for line in f:
            e = json.loads(line)
            if e["t"] > t:
                break
            if e.get("event") == "order":
                out.update(room=e["room"], stage="to_shop", busy=True, trace=[], t0=e["t"])
                continue
            for k in ("stage", "parcel", "x", "y", "yaw"):
                out[k] = e[k]
            out["trace"].append([e["x"], e["y"]])
            if e.get("event") == "end":
                out["busy"] = False
                out["history"].append({"room": e["room"], "ok": e["ok"], "s": round(e["t"] - e["t0"])})
                out["elapsed"] = round(e["t"] - e["t0"], 1)
    if out["busy"]:
        out["elapsed"] = round(t - out["t0"], 1)
    return out


def order(room):
    global proc
    if room not in ROOMS:
        return 400, {"error": f"unknown room {room!r}"}
    with lock:
        if proc is not None or args.no_orders:
            return 409, {"error": "the robot is busy"}
        if os.path.exists(args.status):
            os.remove(args.status)
        state.update(room=room, stage="to_shop", parcel=False, t0=time.time(), trace=[])
        proc = subprocess.Popen(
            [sys.executable, os.path.join(PROJECT, "go2_nav", "delivery.py"), room, "--status", args.status,
             "--wait", str(args.wait)],
            stdout=open("/tmp/go2_order_delivery.log", "a"), stderr=subprocess.STDOUT)  # fmt: skip
        log(dict(t=state["t0"], event="order", room=room))
    return 200, {"ok": True, "room": room}


TYPES = {".html": "text/html; charset=utf-8", ".png": "image/png", ".jpg": "image/jpeg", ".js": "text/javascript",
         ".css": "text/css"}


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/state":
            t = parse_qs(url.query).get("replay")
            return self.reply(200, replay(float(t[0])) if t and args.log else snapshot())
        if url.path == "/api/places":
            return self.reply(200, PLACES)
        name = "index.html" if url.path == "/" else os.path.basename(url.path)
        path = os.path.join(HERE, "static", name)
        if not os.path.isfile(path):
            return self.reply(404, {"error": "not found"})
        with open(path, "rb") as f:
            self.reply(200, f.read(), TYPES.get(os.path.splitext(name)[1], "application/octet-stream"))

    def do_POST(self):
        if urlparse(self.path).path != "/api/order":
            return self.reply(404, {"error": "not found"})
        try:
            room = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)))).get("room", "")
        except ValueError:
            return self.reply(400, {"error": "bad request"})
        self.reply(*order(room))

    def log_message(self, *a):
        pass


threading.Thread(target=watch, daemon=True).start()
print(f"order page: http://127.0.0.1:{args.port}", flush=True)
ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
