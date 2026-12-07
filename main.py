"""main.py — Astral Age Sprint entrypoint (Python 3.13, standard library only).

Copies keyframes.jpg (the sheet of 8 stills from video.mp4) to
/output/entry.png and prints that path. The gate takes /output/entry.png as a
JPEG (or PNG) of at most 1024 by 1024 pixels and 1,048,576 bytes; the guard
below enforces those caps BEFORE writing anything, and exits 1 on violation.
"""
import os
import shutil
import sys

MAX_BYTES = 1_048_576
MAX_DIM = 1024


def jpeg_size(path):
    """Return (width, height) of a JPEG by parsing its SOF marker (stdlib).

    The parse is fully bounded and must reach the EOI marker:
    - every segment length is validated before any skip, so a bogus length
      can never seek backwards or loop forever on a truncated header;
    - the walk never reads past the end of the file;
    - the file must end with FFD9 (EOI) — a JPEG cut off mid-scan is
      rejected instead of passing on its intact SOF alone.
    """
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG file")
    if data[-2:] != b"\xff\xd9":
        raise ValueError("truncated JPEG: no EOI marker")
    n = len(data)
    pos = 2
    while pos < n:
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            raise ValueError("no SOF marker found")
        marker = data[pos]
        pos += 1
        if marker in (0xC0, 0xC1, 0xC2):
            # SOF layout after the marker: length(2) precision(1) height(2) width(2)
            if pos + 7 > n:
                raise ValueError("truncated SOF segment")
            h = int.from_bytes(data[pos + 3:pos + 5], "big")
            w = int.from_bytes(data[pos + 5:pos + 7], "big")
            return w, h
        if marker in (0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0x01):
            continue
        if marker == 0xD9:
            raise ValueError("no SOF marker found")
        if pos + 2 > n:
            raise ValueError("truncated JPEG segment")
        ln = int.from_bytes(data[pos:pos + 2], "big")
        if ln < 2:
            raise ValueError("invalid JPEG segment length")
        pos += ln
        if pos > n:
            raise ValueError("truncated JPEG segment")
    raise ValueError("no SOF marker found")


def png_size(path):
    """Return (width, height) of a PNG from its IHDR chunk (stdlib)."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    if len(data) < 24 or data[-12:-8] != b"\x00\x00\x00\x00" or data[-8:-4] != b"IEND":
        raise ValueError("truncated PNG: no IEND chunk")
    w = int.from_bytes(data[16:20], "big")
    h = int.from_bytes(data[20:24], "big")
    return w, h


def image_size(path):
    """Return (width, height) for a JPEG or PNG file (stdlib only)."""
    with open(path, "rb") as f:
        magic = f.read(8)
    if magic[:8] == b"\x89PNG\r\n\x1a\n":
        return png_size(path)
    return jpeg_size(path)


def guard(src):
    if not os.path.isfile(src):
        print(f"gate: {src} does not exist", file=sys.stderr)
        sys.exit(1)
    size = os.path.getsize(src)
    if size > MAX_BYTES:
        print(f"gate: keyframes.jpg is {size} bytes, must be at most {MAX_BYTES}", file=sys.stderr)
        sys.exit(1)
    try:
        w, h = image_size(src)
    except ValueError as e:
        print(f"gate: keyframes.jpg is not a complete image: {e}", file=sys.stderr)
        sys.exit(1)
    if w > MAX_DIM or h > MAX_DIM:
        print(f"gate: keyframes.jpg is {w}x{h}, must be at most {MAX_DIM}x{MAX_DIM}", file=sys.stderr)
        sys.exit(1)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "keyframes.jpg")
    guard(src)
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(src, out)
    print(out)


if __name__ == "__main__":
    main()
