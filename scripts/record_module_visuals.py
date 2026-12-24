"""Deterministically render the 4 pure-visual PACE-F1 module animation videos
(1920x1080 Full HD, 24 fps, H.264 yuv420p) + poster frames from site/module_visuals/index.html.

Outputs to both paper/figures/ and site/demo/media/:
  - mod1_simulator.mp4   (16.0 s) + mod1_simulator_poster.png
  - mod2_mcp_wall.mp4    (12.0 s) + mod2_mcp_wall_poster.png
  - mod3_multi_agent.mp4 (14.0 s) + mod3_multi_agent_poster.png
  - mod4_governance.mp4  (14.0 s) + mod4_governance_poster.png

Usage:
    python scripts/record_module_visuals.py --preview   # save 1 mid-action PNG per module
    python scripts/record_module_visuals.py             # render all 4 1080p MP4s + posters
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import websocket

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = PROJECT_ROOT / "site" / "module_visuals" / "index.html"
OUT_DIR = PROJECT_ROOT / "assets"
DEMO_MEDIA = PROJECT_ROOT / "site" / "demo" / "media"

CSS_W, CSS_H = 1280, 720
SCALE_FACTOR = 1.5  # Native 1920x1080 Full HD

MODULES = [
    ("simulator",   "mod1_simulator",   16.0, 13.5),
    ("mcp_wall",    "mod2_mcp_wall",    12.0,  9.8),
    ("multi_agent", "mod3_multi_agent", 14.0, 12.8),
    ("governance",  "mod4_governance",  14.0, 12.6),
]

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def find_browser() -> Path:
    for p in CHROME_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("No Chromium/Edge executable found.")


def find_ffmpeg() -> Path:
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    uv_cache = Path.home() / "AppData" / "Local" / "uv" / "cache"
    if uv_cache.exists():
        for p in uv_cache.rglob("ffmpeg*.exe"):
            return p
    raise FileNotFoundError("ffmpeg binary not found.")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class CDPClient:
    def __init__(self, ws_url: str) -> None:
        self.ws = websocket.create_connection(ws_url, timeout=30)
        self._id = 0

    def send(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        req_id = self._id
        self.ws.send(json.dumps({"id": req_id, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP error {method}: {msg['error']}")
                return msg.get("result", {})

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:
            pass


def launch_browser(port: int, user_data: Path) -> subprocess.Popen:
    exe = find_browser()
    url = HTML_PATH.resolve().as_uri() + "?capture=1"
    cmd = [
        str(exe),
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu",
        "--disable-dev-shm-usage",
        "--disable-background-timer-throttling",
        "--hide-scrollbars",
        f"--force-device-scale-factor={SCALE_FACTOR}",
        f"--window-size={CSS_W},{CSS_H}",
        f"--remote-debugging-port={port}",
        f"--user-data-dir={user_data}",
        url,
    ]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wait_for_ws(port: int, timeout: float = 20.0) -> str:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                tabs = json.loads(r.read().decode("utf-8"))
                for t in tabs:
                    if t.get("type") == "page" and "webSocketDebuggerUrl" in t:
                        return t["webSocketDebuggerUrl"]
        except Exception:
            time.sleep(0.2)
    raise TimeoutError("Timed out waiting for headless browser DevTools endpoint.")


def capture_frame(cdp: CDPClient, mod: str, t_sec: float) -> bytes:
    cdp.send(
        "Runtime.evaluate",
        {"expression": f"window.renderModuleAt('{mod}', {t_sec:.4f}); true;", "returnByValue": True},
    )
    cdp.send(
        "Runtime.evaluate",
        {
            "expression": "new Promise(r => requestAnimationFrame(() => r(true)))",
            "awaitPromise": True,
        },
    )
    res = cdp.send(
        "Page.captureScreenshot",
        {
            "format": "png",
            "fromSurface": True,
            "clip": {"x": 0, "y": 0, "width": CSS_W, "height": CSS_H, "scale": 1.0},
        },
    )
    return base64.b64decode(res["data"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="Only save 1 highlight PNG per module")
    parser.add_argument("--fps", type=int, default=20, help="FPS (default 20 fps for ultra-smooth 1080p motion)")
    args = parser.parse_args()

    ffmpeg_exe = find_ffmpeg()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_MEDIA.mkdir(parents=True, exist_ok=True)

    port = free_port()
    tmp_dir = Path(tempfile.mkdtemp(prefix="pace_modvis_"))
    proc = launch_browser(port, tmp_dir / "profile")
    cdp: CDPClient | None = None

    try:
        cdp = CDPClient(wait_for_ws(port))
        cdp.send("Page.enable")
        cdp.send("Runtime.enable")
        cdp.send(
            "Emulation.setDeviceMetricsOverride",
            {"width": CSS_W, "height": CSS_H, "deviceScaleFactor": SCALE_FACTOR, "mobile": False},
        )
        for _ in range(40):
            r = cdp.send("Runtime.evaluate", {"expression": "typeof window.renderModuleAt === 'function'", "returnByValue": True})
            if r.get("result", {}).get("value") is True:
                break
            time.sleep(0.1)

        if args.preview:
            for mod, stem, _dur, poster_t in MODULES:
                png = capture_frame(cdp, mod, poster_t)
                p_out = OUT_DIR / f"{stem}_poster.png"
                p_out.write_bytes(png)
                shutil.copy2(p_out, DEMO_MEDIA / p_out.name)
                print(f"Saved preview poster -> {p_out.name} ({len(png)/1024:.1f} KB)")
            return

        fps = args.fps
        for mod, stem, dur, poster_t in MODULES:
            t0 = time.time()
            fdir = tmp_dir / stem
            fdir.mkdir(parents=True, exist_ok=True)
            n_frames = int(round(dur * fps))
            times = np.linspace(0.0, dur, n_frames, endpoint=False)
            poster_idx = int(round(poster_t * fps))

            for idx, ts in enumerate(times):
                png = capture_frame(cdp, mod, float(ts))
                (fdir / f"frame_{idx:05d}.png").write_bytes(png)
                if idx == poster_idx:
                    p_out = OUT_DIR / f"{stem}_poster.png"
                    p_out.write_bytes(png)
                    shutil.copy2(p_out, DEMO_MEDIA / p_out.name)

            mp4_path = OUT_DIR / f"{stem}.mp4"
            subprocess.run(
                [
                    str(ffmpeg_exe), "-y",
                    "-framerate", str(fps),
                    "-i", str(fdir / "frame_%05d.png"),
                    "-c:v", "libx264",
                    "-profile:v", "high",
                    "-level", "4.1",
                    "-crf", "16",
                    "-preset", "medium",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    str(mp4_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            shutil.copy2(mp4_path, DEMO_MEDIA / mp4_path.name)
            print(
                f"Encoded {stem}.mp4 ({dur:.0f}s @ {fps}fps -> {mp4_path.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s",
                flush=True,
            )

    finally:
        if cdp is not None:
            cdp.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
