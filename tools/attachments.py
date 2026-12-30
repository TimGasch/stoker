"""Local attachments for the Stoker terminal. No file paths are resolved by the HTTP server."""
import base64
import io
import json
import math
import subprocess
import tempfile
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

CONVERT = {".bmp": "BMP", ".tif": "TIFF", ".tiff": "TIFF", ".gif": "GIF"}
IMAGES = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp", **CONVERT}
LIMIT = 16 * 1024 * 1024


def image_part(data, mime):
    if not data or len(data) > LIMIT:
        raise ValueError("the encoded image must fit in 16 MiB")
    url = f"data:image/{mime};base64," + base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


def png_part(image):
    if image.width * image.height > 32_000_000:
        raise ValueError("image exceeds 32 megapixels")
    if getattr(image, "n_frames", 1) != 1:
        raise ValueError("select one frame or page before attaching this image")
    buf = io.BytesIO()
    image.convert("RGBA").save(buf, "PNG", compress_level=1)
    return image_part(buf.getvalue(), "png")


def clipboard_image():
    try:
        from PIL import Image, ImageGrab
    except ImportError as exc:
        raise ValueError("clipboard images require pip install Pillow") from exc
    image = ImageGrab.grabclipboard()
    if not isinstance(image, Image.Image):
        raise ValueError("copy a screenshot or image first")
    with image:
        return png_part(image)


VIDEOS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

def video_parts(filename):
    """Build timestamped Qwen4 temporal pairs for the Stoker chat API."""
    path = Path(filename).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() not in VIDEOS:
        raise ValueError("expected a local MP4, MOV, MKV, WebM, AVI or M4V video")
    source = ["-v", "error", "-protocol_whitelist", "file", "-format_whitelist",
              "mov,matroska,webm,avi", "-i", str(path)]
    try:
        raw = subprocess.check_output(["ffprobe", *source, "-select_streams", "V:0",
            "-show_entries", "stream=duration,width,height:format=duration", "-of", "json"],
            stderr=subprocess.DEVNULL, timeout=15)
        info = json.loads(raw)
        if not info.get("streams"):
            raise ValueError("video has no picture stream")
        stream = info["streams"][0]
        duration = float(stream.get("duration") or info.get("format", {}).get("duration") or 0)
        if not math.isfinite(duration) or duration <= 0 or stream.get("width", 0)*stream.get("height", 0) > 33554432:
            raise ValueError("video needs a known duration and at most 32 megapixels per frame")
        count = min(32, max(2, 2 * math.ceil(duration)))
        step = duration / count
        with tempfile.TemporaryDirectory() as temp:
            vf = f"fps={count}/{duration:.9f}:start_time=0:round=near:eof_action=pass," \
                 "scale=512:512:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1"
            subprocess.run(["ffmpeg", "-nostdin", *source, "-map", "0:V:0", "-an", "-sn",
                "-vf", vf, "-frames:v", str(count), "-q:v", "3", str(Path(temp)/"%03d.jpg")],
                check=True, stderr=subprocess.DEVNULL, timeout=120)
            frames = [image_part(f.read_bytes(), "jpeg")["image_url"]["url"]
                      for f in sorted(Path(temp).glob("*.jpg"))]
    except FileNotFoundError as exc:
        raise ValueError("video needs ffmpeg and ffprobe on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("video decoding timed out. Try a shorter clip") from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError("cannot decode video with FFmpeg") from exc
    if not frames:
        raise ValueError("no video frames decoded")
    parts = []
    for i in range(0, len(frames), 2):
        at = min(duration, (i + 1) * step)
        parts.append({"type": "text", "text": f"<{at:.2f} seconds>"})
        parts.append({"type": "video_pair", "frames": [frames[i], frames[min(i+1, len(frames)-1)]]})
    return parts


def read_file(filename):
    path = Path(filename).expanduser()
    if not path.is_file():
        raise ValueError(f"not a regular file: {path}")
    if path.suffix.lower() in VIDEOS:
        return {"type": "video", "parts": video_parts(path)}
    with path.open("rb") as f:
        data = f.read(LIMIT + 1)
    if not data or len(data) > LIMIT:
        raise ValueError("attachments must be nonempty and at most 16 MiB each")
    ext = path.suffix.lower()
    if ext in CONVERT:
        try:
            from PIL import Image
        except ImportError as exc:
            raise ValueError("BMP, TIFF and GIF require pip install Pillow") from exc
        try:
            with Image.open(io.BytesIO(data), formats=[CONVERT[ext]]) as image:
                return png_part(image)
        except (Image.DecompressionBombError, OSError, SyntaxError) as exc:
            raise ValueError("cannot decode image") from exc
    if ext in IMAGES:
        mime = IMAGES[ext]
        valid = {"png": data.startswith(b"\x89PNG\r\n\x1a\n"), "jpeg": data.startswith(b"\xff\xd8\xff"),
                 "webp": data.startswith(b"RIFF") and data[8:12] == b"WEBP"}
        if not valid[mime]:
            raise ValueError(f"invalid {mime} header")
        return image_part(data, mime)
    if ext == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as doc:
                with doc.open("word/document.xml") as source:
                    xml = source.read(LIMIT + 1)
            if len(xml) > LIMIT or b"<!DOCTYPE" in xml:
                raise ValueError("oversized or unsupported DOCX")
            tag = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
            text = "\n".join("".join(t.text or "" for t in p.iter(tag+"t"))
                             for p in ET.fromstring(xml).iter(tag+"p"))
        except (KeyError, zipfile.BadZipFile, ET.ParseError, RuntimeError) as exc:
            raise ValueError("cannot read DOCX") from exc
    elif ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("PDF text extraction requires pip install pypdf") from exc
        try:
            text = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
        except Exception as exc:
            raise ValueError("cannot extract text from PDF") from exc
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("unsupported binary file or non-UTF-8 text") from exc
        if any(ord(c) < 32 and c not in "\r\n\t\f" for c in text):
            raise ValueError("unsupported binary file")
    if not text.strip() or len(text) > 1024 * 1024:
        raise ValueError("expected extractable text up to 1 million characters")
    return {"type": "text", "text": "File " + json.dumps(path.name, ensure_ascii=False) + "\n" + text}


def check(parts, vision):
    if any(p["type"] in ("image_url", "video") for p in parts) and not vision:
        raise ValueError("images require a vision model. Start with --mmproj FILE or --mmproj auto")
    pairs = [item for p in parts if p["type"] == "video" for item in p["parts"] if item["type"] == "video_pair"]
    if len(pairs) + sum(p["type"] == "image_url" for p in parts) > 32:
        raise ValueError("too many visual inputs. Attach fewer clips or images")
    video_bytes = sum(len(url) for pair in pairs for url in pair["frames"])
    if sum(len(p.get("text", "")) for p in parts) > 1024 * 1024 or video_bytes + sum(
            len(p["image_url"]["url"]) for p in parts if p["type"] == "image_url") > 24 * 1024 * 1024:
        raise ValueError("attachments too large for one message")


def content(question, parts):
    text = "\n\n".join([p["text"] for p in parts if p["type"] == "text"] + [question])
    images = []
    for p in parts:
        if p["type"] == "image_url":
            images.append(p)
        elif p["type"] == "video":
            images.extend(p["parts"])
    return images + [{"type": "text", "text": text}] if images else text
