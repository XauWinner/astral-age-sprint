#!/usr/bin/env python3
"""Astral Age Sprint entrypoint (stdlib only).

Copies the pre-rendered 8-still sheet keyframes.jpg to /output/entry.png
and prints that path. The video itself (video.mp4) is made beforehand by
make_video.py on the author's own machine; the sandbox has no video tools,
no network, only the standard library and 60 seconds, so this program does
one small, guarded job: validate the sheet, copy it, print its path.

Guard matrix (every failure exits non-zero with a clear message, and the
entry is never handed a corrupt or over-cap image):
  - keyframes.jpg must exist and be non-empty
  - size must be at most 1,048,576 bytes (the gate cap)
  - bytes must start with the JPEG SOI marker FF D8
  - a SOF0/SOF2 segment must parse and give dimensions within 1024x1024
  - an SOS marker must follow with at least 1 KiB of scan data before the
    EOI marker (rejects a header-only file with no pixels)
  - bytes must end with the JPEG EOI marker FF D9 (rejects truncation)
"""
import os
import shutil
import struct
import sys

MAX_BYTES = 1048576
MAX_DIM = 1024


def fail(msg):
    print(f"guard: {msg}", file=sys.stderr)
    raise SystemExit(1)


def jpeg_dimensions(data):
    """Parse JPEG markers; return (width, height) from the first SOF0/2.

    A header-only file (SOI + SOF + EOI, no pixels) must NOT pass: after
    the SOF the scan must contain an SOS marker followed by at least 1 KiB
    of scan data before the EOI marker.
    """
    if len(data) < 4 or data[0:2] != b"\xff\xd8":
        fail("keyframes.jpg is not a JPEG (missing SOI marker)")
    pos = 2
    dims = None
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            fail("keyframes.jpg is corrupt (bad marker prefix)")
        marker = data[pos + 1]
        if marker == 0xD9:  # EOI
            break
        if pos + 4 > len(data):
            fail("keyframes.jpg is truncated (marker without length)")
        seg_len = struct.unpack(">H", data[pos + 2:pos + 4])[0]
        if seg_len < 2 or pos + 2 + seg_len > len(data):
            fail("keyframes.jpg is truncated (segment overruns file)")
        if marker in (0xC0, 0xC1, 0xC2):  # SOF0, SOF1, SOF2
            if seg_len < 7:
                fail("keyframes.jpg is corrupt (short SOF segment)")
            height = struct.unpack(">H", data[pos + 5:pos + 7])[0]
            width = struct.unpack(">H", data[pos + 7:pos + 9])[0]
            dims = (width, height)
        elif marker == 0xDA:  # SOS: scan data follows up to the EOI
            if dims is None:
                fail("keyframes.jpg has scan data but no SOF segment")
            scan = len(data) - (pos + 2 + seg_len)
            if scan < 1024:
                fail("keyframes.jpg has no image data (empty scan)")
            return dims
        pos += 2 + seg_len
    if dims is None:
        fail("keyframes.jpg has no SOF segment (not a readable JPEG)")
    fail("keyframes.jpg has no SOS segment (no image data)")


def validate_sheet(path):
    if not os.path.isfile(path):
        fail(f"keyframes.jpg missing at {path}")
    size = os.path.getsize(path)
    if size == 0:
        fail("keyframes.jpg is empty")
    if size > MAX_BYTES:
        fail(f"keyframes.jpg is {size} bytes, over the {MAX_BYTES} cap")
    with open(path, "rb") as fh:
        data = fh.read()
    if data[-2:] != b"\xff\xd9":
        fail("keyframes.jpg is truncated (missing EOI marker)")
    width, height = jpeg_dimensions(data)
    if width == 0 or height == 0:
        fail("keyframes.jpg has zero width or height")
    if width > MAX_DIM or height > MAX_DIM:
        fail(f"keyframes.jpg is {width}x{height}, over the {MAX_DIM}x{MAX_DIM} cap")
    return size, width, height


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    sheet = os.path.join(here, "keyframes.jpg")
    size, width, height = validate_sheet(sheet)
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(sheet, out)
    if os.path.getsize(out) != size:
        fail("copy to entry.png is incomplete")
    print(out)


if __name__ == "__main__":
    main()
