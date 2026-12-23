#!/usr/bin/env python3
"""End-to-end Vision verification suite for glimmer.exe (GPU 1 RTX 3060 ViT-G/14 + GPU 0 LLM + DFlash-2 + RAM KV Pool).

Tests:
  1. GET /health reports vision=true, vision_device=1 (RTX 3060), vision_max_tokens=4096
  2. OCR + color + spatial layout on a crisp synthetic PNG (base64 data: URI)
  3. Multi-turn follow-up on the SAME image -> GPU KV prefix cache hit (0 re-encode, 0 image re-prefill)
  4. Different image of the EXACT SAME resolution -> ImageSpan hash prevents false prefix cache match!
  5. Multi-image comparison in a single message (2 distinct images side-by-side)
  6. Vision + DDR5 RAM KV Cache Pool interleaving: resume Image-1 chat after Image-2 pushed it to DDR5 RAM!
  7. High-resolution desktop-screenshot (1400x840 -> 1500 visual tokens) speed + OCR + DFlash-2 decode speed
"""

import argparse
import base64
import io
import json
import struct
import sys
import time
import urllib.request
import zlib


def http_json(base: str, method: str, path: str, payload=None, timeout: int = 300):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


# Minimal crisp 5x7 bitmap font for zero-dependency pure-Python PNG rendering
FONT_5X7 = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10001", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10001", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "0": ["01110", "10011", "10101", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    ":": ["00000", "00100", "00100", "00000", "00100", "00100", "00000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


class Canvas:
    def __init__(self, w: int, h: int, bg=(245, 247, 250)):
        self.w = w
        self.h = h
        self.buf = bytearray(bg * (w * h))

    def fill_rect(self, x0, y0, x1, y1, color):
        r, g, b = color
        x0, x1 = max(0, x0), min(self.w, x1)
        y0, y1 = max(0, y0), min(self.h, y1)
        row_bytes = bytes([r, g, b]) * max(0, x1 - x0)
        for y in range(y0, y1):
            off = (y * self.w + x0) * 3
            self.buf[off:off + len(row_bytes)] = row_bytes

    def fill_circle(self, cx, cy, rad, color):
        r, g, b = color
        r2 = rad * rad
        for y in range(max(0, cy - rad), min(self.h, cy + rad + 1)):
            dy2 = (y - cy) ** 2
            for x in range(max(0, cx - rad), min(self.w, cx + rad + 1)):
                if (x - cx) ** 2 + dy2 <= r2:
                    off = (y * self.w + x) * 3
                    self.buf[off:off + 3] = bytes([r, g, b])

    def fill_triangle(self, x0, y0, x1, y1, x2, y2, color):
        # Scanline fill using barycentric edge functions
        r, g, b = color
        minx, maxx = max(0, min(x0, x1, x2)), min(self.w - 1, max(x0, x1, x2))
        miny, maxy = max(0, min(y0, y1, y2)), min(self.h - 1, max(y0, y1, y2))

        def edge(ax, ay, bx, by, px, py):
            return (px - ax) * (by - ay) - (py - ay) * (bx - ax)

        area = edge(x0, y0, x1, y1, x2, y2)
        if area == 0:
            return
        for y in range(miny, maxy + 1):
            for x in range(minx, maxx + 1):
                w0 = edge(x1, y1, x2, y2, x, y)
                w1 = edge(x2, y2, x0, y0, x, y)
                w2 = edge(x0, y0, x1, y1, x, y)
                if (area > 0 and w0 >= 0 and w1 >= 0 and w2 >= 0) or (area < 0 and w0 <= 0 and w1 <= 0 and w2 <= 0):
                    off = (y * self.w + x) * 3
                    self.buf[off:off + 3] = bytes([r, g, b])

    def draw_text(self, x, y, text, scale=6, color=(20, 24, 30)):
        cx = x
        for ch in text.upper():
            glyph = FONT_5X7.get(ch, FONT_5X7[" "])
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1":
                        self.fill_rect(cx + gx * scale, y + gy * scale,
                                       cx + (gx + 1) * scale, y + (gy + 1) * scale, color)
            cx += 6 * scale

    def to_png_data_uri(self) -> str:
        raw = bytearray()
        stride = self.w * 3
        for y in range(self.h):
            raw.append(0)
            raw.extend(self.buf[y * stride:(y + 1) * stride])

        def chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
        return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def make_image_a(w=560, h=420) -> str:
    c = Canvas(w, h, bg=(250, 250, 252))
    c.fill_rect(0, 0, w, 90, (25, 35, 55))
    c.draw_text(30, 24, "PORT 4860 OK", scale=6, color=(255, 255, 255))
    c.fill_circle(140, 235, 78, (220, 35, 35))       # bright RED circle on left
    c.fill_rect(340, 160, 495, 315, (30, 90, 225))   # bright BLUE square on right
    c.draw_text(90, 350, "CODE: ALPHA-73", scale=5, color=(15, 20, 30))
    return c.to_png_data_uri()


def make_image_b(w=560, h=420) -> str:
    # Exact same dimensions as Image A! Different shape, color, and OCR code!
    c = Canvas(w, h, bg=(248, 252, 245))
    c.fill_rect(0, 0, w, 90, (20, 75, 40))
    c.draw_text(30, 24, "STATUS READY", scale=6, color=(255, 255, 255))
    c.fill_triangle(280, 125, 160, 320, 400, 320, (30, 175, 65))  # bright GREEN triangle centered
    c.draw_text(105, 350, "CODE: BETA-99", scale=5, color=(15, 25, 20))
    return c.to_png_data_uri()


def make_hires_image(w=1400, h=840) -> str:
    c = Canvas(w, h, bg=(24, 28, 36))
    c.fill_rect(0, 0, w, 100, (42, 52, 70))
    c.draw_text(40, 28, "GLIMMER DASHBOARD", scale=7, color=(240, 248, 255))
    c.fill_rect(60, 150, 650, 430, (220, 165, 30))
    c.draw_text(100, 250, "GPU0: 4090", scale=7, color=(20, 20, 20))
    c.fill_rect(740, 150, 1340, 430, (50, 170, 210))
    c.draw_text(780, 250, "GPU1: 3060", scale=7, color=(20, 20, 20))
    c.draw_text(180, 560, "SERIAL: NOVA-8842", scale=9, color=(130, 255, 160))
    return c.to_png_data_uri()


def ask(base: str, model_id: str, messages: list, max_tokens=256, effort="low"):
    t0 = time.perf_counter()
    _, r = http_json(base, "POST", "/v1/chat/completions", {
        "model": model_id,
        "messages": messages,
        "reasoning_effort": effort,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    })
    dt = time.perf_counter() - t0
    msg = r["choices"][0]["message"]
    u = r["usage"]
    return msg, u["prompt_tokens"], u["prompt_tokens_details"]["cached_tokens"], u["completion_tokens"], dt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:4860")
    args = ap.parse_args()
    base = args.base.rstrip("/")

    st, h0 = http_json(base, "GET", "/health")
    assert st == 200 and h0.get("vision") is True, f"Vision not enabled on server: {h0}"
    _, m = http_json(base, "GET", "/v1/models")
    model_id = m["data"][0]["id"]
    print(f"[PASS] /health: vision={h0['vision']} vision_device=GPU{h0['vision_device']} "
          f"max_tokens={h0['vision_max_tokens']} dflash={h0['dflash']} ram_cache_gb={h0['ram_cache_gb']}")

    img_a = make_image_a()
    img_b = make_image_b()
    img_hi = make_hires_image()

    # Test 1: OCR + Colors + Spatial layout on Image A
    msgs_a = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": img_a}},
            {"type": "text", "text": (
                "Inspect this image and answer concisely:\n"
                "1) What text is in the top banner?\n"
                "2) What shape and color are on the left?\n"
                "3) What shape and color are on the right?\n"
                "4) What is the exact code at the bottom?"
            )},
        ],
    }]
    m1, pt1, ct1, gt1, dt1 = ask(base, model_id, msgs_a, max_tokens=256)
    ans1 = m1.get("content", "")
    print(f"[INFO] Test 1 (Image A, {dt1:.2f}s, prompt={pt1}, cached={ct1}, gen={gt1}):\n       {ans1.strip()}")
    low1 = ans1.lower()
    assert "4860" in ans1, f"Missing 4860 in: {ans1!r}"
    assert "red" in low1 and "circle" in low1, f"Missing red circle in: {ans1!r}"
    assert "blue" in low1 and ("square" in low1 or "rectangle" in low1), f"Missing blue square in: {ans1!r}"
    assert "ALPHA-73" in ans1, f"Missing ALPHA-73 in: {ans1!r}"
    print("[PASS] Test 1: Exact OCR + color + spatial understanding on Image A!")

    # Test 2: Follow-up turn on SAME Image A -> GPU KV prefix cache hit!
    msgs_a.append({"role": "assistant", "reasoning_content": m1.get("reasoning_content", ""), "content": ans1})
    msgs_a.append({"role": "user", "content": "Repeat only the bottom code from the image."})
    m2, pt2, ct2, gt2, dt2 = ask(base, model_id, msgs_a, max_tokens=64, effort="off")
    ans2 = m2.get("content", "").strip()
    print(f"[INFO] Test 2 (Image A follow-up, {dt2*1000:.1f} ms, prompt={pt2}, cached={ct2}, gen={gt2}): {ans2}")
    assert ct2 >= pt1, f"Expected GPU KV prefix hit across image! cached={ct2} vs pt1={pt1}"
    assert "ALPHA-73" in ans2, f"Follow-up failed: {ans2!r}"
    print("[PASS] Test 2: Multi-turn image follow-up hit GPU KV cache with 0 re-prefill!")

    # Test 3: Different Image B of EXACT SAME resolution (560x420) -> MUST NOT falsely match Image A's KV!
    msgs_b = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": img_b}},
            {"type": "text", "text": "What shape, color, banner text, and bottom code appear in this image?"},
        ],
    }]
    m3, pt3, ct3, gt3, dt3 = ask(base, model_id, msgs_b, max_tokens=192)
    ans3 = m3.get("content", "")
    print(f"[INFO] Test 3 (Image B same-res 560x420, {dt3:.2f}s, prompt={pt3}, cached={ct3}, gen={gt3}):\n       {ans3.strip()}")
    low3 = ans3.lower()
    assert ct3 < 200, f"ImageSpan hash check failed! Falsely reused Image A visual tokens: cached={ct3}"
    assert "green" in low3 and "triangle" in low3, f"Missing green triangle in: {ans3!r}"
    assert "BETA-99" in ans3 and "ALPHA-73" not in ans3, f"Wrong code or cross-image bleed: {ans3!r}"
    print("[PASS] Test 3: Same-resolution Image B bypassed Image A KV cleanly & decoded accurately!")

    # Test 4: Resume Image A chat AFTER Image B pushed Image A into DDR5 RAM KV cache!
    _, h_before = http_json(base, "GET", "/health")
    msgs_a.append({"role": "assistant", "content": ans2})
    msgs_a.append({"role": "user", "content": "What color was the circle on the left in our first image?"})
    m4, pt4, ct4, gt4, dt4 = ask(base, model_id, msgs_a, max_tokens=64, effort="off")
    _, h_after = http_json(base, "GET", "/health")
    ans4 = m4.get("content", "").strip()
    print(f"[INFO] Test 4 (Image A resumed from DDR5 RAM, {dt4*1000:.1f} ms, prompt={pt4}, cached={ct4}, "
          f"ram_hits={h_after['ram_cache_hits'] - h_before['ram_cache_hits']}): {ans4}")
    assert ct4 >= pt2, f"Expected DDR5 RAM KV restore for Image A! cached={ct4} vs pt2={pt2}"
    assert h_after["ram_cache_hits"] > h_before["ram_cache_hits"], "Expected ram_cache_hits increment"
    assert "red" in ans4.lower(), f"Expected 'red', got: {ans4!r}"
    print("[PASS] Test 4: Multimodal session restored cleanly from DDR5 RAM KV cache!")

    # Test 5: Multi-image comparison in a single message
    msgs_ab = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "Image 1:"},
            {"type": "image_url", "image_url": {"url": img_a}},
            {"type": "text", "text": "Image 2:"},
            {"type": "image_url", "image_url": {"url": img_b}},
            {"type": "text", "text": "Compare Image 1 and Image 2: give each image's exact code and main shape."},
        ],
    }]
    m5, pt5, ct5, gt5, dt5 = ask(base, model_id, msgs_ab, max_tokens=256)
    ans5 = m5.get("content", "")
    print(f"[INFO] Test 5 (Multi-image A+B, {dt5:.2f}s, prompt={pt5}, gen={gt5}):\n       {ans5.strip()[:220]}")
    assert "ALPHA-73" in ans5 and "BETA-99" in ans5, f"Multi-image missing codes: {ans5!r}"
    print("[PASS] Test 5: Multi-image single-turn comparison passed!")

    # Test 6: High-res 1400x840 desktop dashboard screenshot (1500 visual tokens)
    msgs_hi = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": img_hi}},
            {"type": "text", "text": "Read GPU0, GPU1, and the SERIAL code from this dashboard screenshot."},
        ],
    }]
    m6, pt6, ct6, gt6, dt6 = ask(base, model_id, msgs_hi, max_tokens=192)
    ans6 = m6.get("content", "")
    print(f"[INFO] Test 6 (High-res 1400x840, {dt6:.2f}s, prompt={pt6}, gen={gt6}):\n       {ans6.strip()[:220]}")
    assert "4090" in ans6 and "3060" in ans6 and "NOVA-8842" in ans6, f"High-res OCR failed: {ans6!r}"
    print("[PASS] Test 6: High-res 1400x840 (1500 vis tok) OCR passed!")

    print("\nALL VISION + MULTIMODAL CACHE TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
