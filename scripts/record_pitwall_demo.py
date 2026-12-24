"""Deterministically capture the interactive F1 Pit-Wall Simulator (site/pitwall_demo/index.html)
at native 1920x1080 Full HD (1.5x retina scale), verify bit-exact pixel stability in the
Copilot chatbox across steady frames, and encode:
  1. paper/figures/pitwall_demo.mp4       (1920x1080, H.264 yuv420p, CRF 15, crisp PowerPoint video)
  2. paper/figures/pitwall_demo_poster.png (exact 1920x1080 Frame 0 for seamless PPTX poster frame)
  3. paper/figures/pitwall_demo_still.png  (1920x1080 Chapter 2 highlight still)
  4. paper/figures/pitwall_demo.gif        (1600x900 high-res ffmpeg palette GIF for web/fallback)

Usage:
    python scripts/record_pitwall_demo.py --test-stability   # fast 15-frame stability check
    python scripts/record_pitwall_demo.py                    # full 90s 1080p MP4 + high-res GIF
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
import websocket

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = PROJECT_ROOT / "site" / "pitwall_demo" / "index.html"
OUT_DIR = PROJECT_ROOT / "assets"
DEMO_MEDIA = PROJECT_ROOT / "site" / "demo" / "media"

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

CSS_W, CSS_H = 1280, 720
SCALE_FACTOR = 1.5  # Native 1920x1080 Full HD retina render!
OUT_W, OUT_H = int(CSS_W * SCALE_FACTOR), int(CSS_H * SCALE_FACTOR)
DURATION_S = 117.0  # + 3.0s final hold = exact 120.0s (2:00)

# Exact timestamps when chat messages appear in site/pitwall_demo/index.html
MSG_TIMESTAMPS = [0.0, 4.5, 10.0, 40.0, 46.0, 67.5, 73.0, 95.0, 101.0]


def find_browser() -> Path:
    for p in CHROME_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("No Chromium/Edge executable found.")


def find_ffmpeg() -> Path:
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    # Check local uv / imageio-ffmpeg cache
    uv_cache = Path.home() / "AppData" / "Local" / "uv" / "cache"
    if uv_cache.exists():
        for p in uv_cache.rglob("ffmpeg*.exe"):
            return p
    raise FileNotFoundError("ffmpeg binary not found on PATH or in local uv cache.")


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


def capture_png_bytes(cdp: CDPClient, t_sec: float) -> bytes:
    cdp.send(
        "Runtime.evaluate",
        {"expression": f"window.renderDemoAt({t_sec:.4f}); true;", "returnByValue": True},
    )
    cdp.send(
        "Runtime.evaluate",
        {
            "expression": "new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))",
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


def chat_feed_crop(arr: np.ndarray) -> np.ndarray:
    """Copilot chatFeed interior ROI at 1920x1080 (excludes status strip & input box)."""
    # At 1280x720 CSS: right column starts at x = 12 + 356 + 10 + 424 + 10 = 812px; width ~456px
    # Header ends at y = 46 + 10 + 30 = 86px; status strip starts around y = 626px
    # Multiply by 1.5 for 1920x1080 pixels (with generous inner margin)
    return arr[140:920, 1230:1895, :]


def msg_state_id(t: float) -> int:
    return sum(1 for ts in MSG_TIMESTAMPS if t >= ts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-stability", action="store_true", help="Run quick stability check across steady & typing frames")
    parser.add_argument("--fps", type=int, default=12, help="Video FPS (default 12 fps -> 1081 frames + 3s hold)")
    args = parser.parse_args()

    ffmpeg_exe = find_ffmpeg()
    port = free_port()
    tmp_dir = Path(tempfile.mkdtemp(prefix="pace_cdp_1080_"))
    frames_dir = tmp_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    proc = launch_browser(port, tmp_dir / "profile")
    cdp: CDPClient | None = None

    try:
        ws_url = wait_for_ws(port)
        cdp = CDPClient(ws_url)
        cdp.send("Page.enable")
        cdp.send("Runtime.enable")
        cdp.send(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": CSS_W,
                "height": CSS_H,
                "deviceScaleFactor": SCALE_FACTOR,
                "mobile": False,
            },
        )
        for _ in range(50):
            r = cdp.send("Runtime.evaluate", {"expression": "typeof window.renderDemoAt === 'function'", "returnByValue": True})
            if r.get("result", {}).get("value") is True:
                break
            time.sleep(0.15)
        else:
            raise RuntimeError("Pit-Wall page did not initialize window.renderDemoAt.")

        if args.test_stability:
            # Test consecutive frames during idle AND during active typing (where the old code jittered!)
            test_pairs = [
                (4.2, 4.5, "typing_ch1"),
                (10.0, 10.5, "steady_ch1"),
                (32.3, 32.8, "typing_ch2"),
                (40.0, 40.5, "steady_ch2"),
                (59.0, 59.5, "typing_ch3"),
                (80.0, 80.5, "steady_ch4"),
            ]
            all_ok = True
            for t1, t2, label in test_pairs:
                im1 = np.asarray(Image.open(io.BytesIO(capture_png_bytes(cdp, t1))).convert("RGB"))
                im2 = np.asarray(Image.open(io.BytesIO(capture_png_bytes(cdp, t2))).convert("RGB"))
                assert im1.shape == (OUT_H, OUT_W, 3), f"Unexpected size {im1.shape}"
                diff = np.abs(chat_feed_crop(im1).astype(np.int16) - chat_feed_crop(im2).astype(np.int16))
                max_d = int(diff.max())
                mean_d = float(diff.mean())
                print(f"[{label:10s}] t={t1:.1f}->{t2:.1f}s  size={im1.shape[1]}x{im1.shape[0]}  chatFeed max_diff={max_d} mean_diff={mean_d:.6f}")
                if max_d > 0:
                    all_ok = False
            print("STABILITY CHECK:", "100% BIT-EXACT PASS!" if all_ok else "DRIFT DETECTED!")
            if not all_ok:
                raise SystemExit(2)
            return

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        DEMO_MEDIA.mkdir(parents=True, exist_ok=True)

        fps = args.fps
        n_steps = int(round(DURATION_S * fps))
        times = np.linspace(0.0, DURATION_S, n_steps + 1)
        hold_frames = fps * 3  # 3.0s clean hold at end

        prev_chat: np.ndarray | None = None
        prev_state: int | None = None
        steady_checked = 0
        steady_drifts = 0
        t0 = time.time()

        still_idx = int(round(49.0 * fps))
        last_png_bytes = b""

        for idx, t in enumerate(times):
            png_bytes = capture_png_bytes(cdp, float(t))
            last_png_bytes = png_bytes
            frame_path = frames_dir / f"frame_{idx:05d}.png"
            frame_path.write_bytes(png_bytes)

            if idx == 0:
                poster_path = OUT_DIR / "pitwall_demo_poster.png"
                poster_path.write_bytes(png_bytes)
                shutil.copy2(poster_path, DEMO_MEDIA / poster_path.name)
            if idx == still_idx:
                still_path = OUT_DIR / "pitwall_demo_still.png"
                still_path.write_bytes(png_bytes)
                shutil.copy2(still_path, DEMO_MEDIA / still_path.name)

            # Verify bit-exact chatFeed stability on every steady frame transition
            arr = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"))
            cur_chat = chat_feed_crop(arr)
            cur_state = msg_state_id(float(t))
            if prev_chat is not None and cur_state == prev_state:
                steady_checked += 1
                if int(np.abs(cur_chat.astype(np.int16) - prev_chat.astype(np.int16)).max()) > 0:
                    steady_drifts += 1
            prev_chat = cur_chat
            prev_state = cur_state

            if idx % (fps * 10) == 0 or idx == len(times) - 1:
                print(
                    f"Captured {idx + 1}/{len(times)} frames (1920x1080, t={t:.1f}s) "
                    f"in {time.time() - t0:.1f}s | steady chat diffs: {steady_drifts}/{steady_checked}",
                    flush=True,
                )

        # Write 3-second final hold frames
        for k in range(1, hold_frames + 1):
            (frames_dir / f"frame_{len(times) - 1 + k:05d}.png").write_bytes(last_png_bytes)

        print(f"CHATBOX STABILITY AUDIT: {steady_drifts} drifted frames out of {steady_checked} steady frames.", flush=True)
        if steady_drifts > 0:
            raise RuntimeError(f"Detected {steady_drifts} chatbox pixel-shift frames!")

        # 1) Encode Full HD 1920x1080 H.264 MP4 (PowerPoint universal profile)
        mp4_path = OUT_DIR / "pitwall_demo.mp4"
        mp4_cmd = [
            str(ffmpeg_exe), "-y",
            "-framerate", str(fps),
            "-i", str(frames_dir / "frame_%05d.png"),
            "-c:v", "libx264",
            "-profile:v", "high",
            "-level", "4.1",
            "-crf", "15",
            "-preset", "medium",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(mp4_path),
        ]
        subprocess.run(mp4_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        shutil.copy2(mp4_path, DEMO_MEDIA / mp4_path.name)
        print(f"Encoded 1080p MP4 -> {mp4_path} ({mp4_path.stat().st_size / 1e6:.2f} MB)", flush=True)

        # 2) Encode crisp high-res 1600x900 6fps GIF via ffmpeg 2-pass palettegen (for web/GitHub fallback)
        gif_path = OUT_DIR / "pitwall_demo.gif"
        pal_path = tmp_dir / "palette.png"
        vf_scale = "fps=6,scale=1600:900:flags=lanczos"
        subprocess.run(
            [str(ffmpeg_exe), "-y", "-framerate", str(fps), "-i", str(frames_dir / "frame_%05d.png"),
             "-vf", f"{vf_scale},palettegen=max_colors=256:stats_mode=diff", str(pal_path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        subprocess.run(
            [str(ffmpeg_exe), "-y", "-framerate", str(fps), "-i", str(frames_dir / "frame_%05d.png"),
             "-i", str(pal_path),
             "-lavfi", f"{vf_scale}[x];[x][1:v]paletteuse=dither=none:diff_mode=rectangle",
             "-loop", "0", str(gif_path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        shutil.copy2(gif_path, DEMO_MEDIA / gif_path.name)
        print(f"Encoded 1600x900 GIF -> {gif_path} ({gif_path.stat().st_size / 1e6:.2f} MB)", flush=True)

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
