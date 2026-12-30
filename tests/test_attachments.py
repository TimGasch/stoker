"""Offline checks for Stoker terminal attachments and vision routing."""
import argparse
import base64
import io
from pathlib import Path
import sys
import tempfile
import struct
import shutil
import subprocess
import unittest
from unittest.mock import patch, Mock
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import attachments
import chat
import models
import vision


def projector(path):
    def string(value):
        return struct.pack("<Q", len(value)) + value
    path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 2)
                     + string(b"general.architecture") + struct.pack("<I", 8) + string(b"clip")
                     + string(b"clip.vision.projection_dim") + struct.pack("<II", 4, 2048))


class AttachmentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.text = self.root / "example data.csv"
        self.text.write_text("a,b\n1,2", encoding="utf-8-sig")
        self.image = self.root / "pixel.png"
        self.image.write_bytes(base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="))
        self.args = argparse.Namespace(verbose=False, nothink=True, hidethinking=False,
                                       temp=None, max=32, system=None, ctx=None, port=8080)
        self.entry = dict(ctx=2048, engine="stoker", files=[str(self.root / "model.gguf")])
        self.client = chat.Chat(self.args, self.entry, self.args, out=io.StringIO())

    def test_text(self):
        self.client.command(f'/attach "{self.text}"')
        with patch.object(chat, "stream", return_value=[("text", "ok")]) as stream:
            self.client.ask("sum?")
            msg = stream.call_args.args[1]["messages"][0]["content"]
            self.assertIn("1,2", msg)
            self.assertNotIn(str(self.root), msg)
            self.assertTrue(msg.endswith("sum?"))
            self.assertFalse(self.client.pending)
            self.assertEqual(self.client.log[0]["content"], msg)

    def test_vision(self):
        self.client.command(f"/attach {self.image}")
        self.assertFalse(self.client.pending)
        self.assertIn("--mmproj", self.client.out.getvalue())
        proj = self.root / "mmproj-test.gguf"
        projector(proj)
        with patch.object(models, "llama_server", return_value="llama-server"):
            entry = models.vision_entry(self.entry, "auto")
            cmd = models.command(entry, "serve", self.args)
            self.assertEqual(cmd[cmd.index("--mmproj")+1], str(proj.resolve()))
            self.assertEqual(self.entry["engine"], "stoker")
        self.client.e = entry
        for path in (self.image, self.text):
            self.client.command(f"/attach {path}")
        with patch.object(chat, "stream", return_value=[("text", "ok")]):
            self.client.ask("read")
        image, text = self.client.log[0]["content"]
        self.assertEqual(base64.b64decode(image["image_url"]["url"].split(",")[1]), self.image.read_bytes())
        self.assertIn("a,b", text["text"])

    def test_projector_types(self):
        files = ["mmproj-F32.gguf", "mmproj-BF16.gguf", "mmproj-Q8_0.gguf", "model.gguf"]
        self.assertEqual(vision.choose_projector(files, "model.gguf"), files[2])
        self.assertIsNone(vision.choose_projector(["mmproj-A.gguf", "mmproj-B.gguf"], "model.gguf"))
        with self.assertRaises(ValueError):
            vision.validate_projector({"general.architecture": "clip", "clip.has_vision_encoder": False}, 0)
        p = self.root / "mmproj-F16.gguf"
        projector(p)
        with self.assertRaises(models.Stop):
            models.projector_path(self.entry | dict(embedding_length=2560), "auto")

    def test_first_image_setup(self):
        entry = self.entry | dict(name="example", repo="owner/model", embedding_length=2048)
        def download(repo, name, info, folder):
            path = folder / name
            projector(path)
            return path
        with patch.object(models, "MODELS", self.root), patch.object(models, "REG", self.root / "reg.json"), \
                patch.object(models, "llama_server", return_value="llama-server"), \
                patch.object(models, "DISK_KEEP", 0), patch.object(models, "fetch", side_effect=download) as fetch, \
                patch.object(models, "repo_files", return_value=(None, {"mmproj-Q8_0.gguf": {"size": 128}})) as repo:
            models.store({"example": entry})
            args = argparse.Namespace(yes=True)
            target = models.vision_entry(entry, "auto", args)
            saved = models.entry("example")
            self.assertEqual(saved["engine"], "stoker")
            self.assertEqual(target["mmproj"], saved["vision_projector"])
            self.assertEqual(models.vision_entry(saved, "auto", args), saved | target)
            repo.assert_called_once_with("owner/model")
            fetch.assert_called_once()

    def test_lazy_vision(self):
        text, image, restored = Mock(), Mock(), Mock()
        self.client.s = text
        self.client.log = [{"role": "user", "content": "history"}]
        self.client.launch = Mock(side_effect=[image, restored])
        self.client.vision = lambda e: e | dict(engine="llama.cpp", mmproj="example")
        self.client.command(f"/attach {self.image}")
        self.assertEqual(self.client.log[0]["content"], "history")
        self.assertIs(self.client.s, image)
        text.stop.assert_called_once()
        self.client.command("/clear")
        self.assertIs(self.client.s, restored)
        self.assertEqual(self.client.e, self.entry | dict(vision_projector="example"))
        self.assertFalse(self.client.pending)
        image.stop.assert_called_once()

    def test_vision_launch_failure(self):
        self.client.s = Mock()
        restored = Mock()
        self.client.launch = Mock(side_effect=[RuntimeError("bad projector"), restored])
        self.client.vision = lambda e: e | dict(engine="llama.cpp", mmproj="bad")
        self.client.command(f"/attach {self.image}")
        self.assertIs(self.client.s, restored)
        self.assertFalse(self.client.pending)
        self.assertIn("bad projector", self.client.out.getvalue())

    def test_clear(self):
        for command in ("/clear", "/detach", "/set system new"):
            self.client.command(f"/attach {self.text}")
            self.client.command(command)
            self.assertFalse(self.client.pending)

    def test_paste_and_conversion(self):
        try:
            from PIL import Image, ImageGrab
        except ImportError:
            self.skipTest("Pillow unavailable")
        self.client.e = self.entry | dict(mmproj="example")
        with patch.object(ImageGrab, "grabclipboard", return_value=[str(self.text)]):
            self.client.command("/paste")
            self.assertFalse(self.client.pending)
        with patch.object(ImageGrab, "grabclipboard", return_value=Image.open(self.image)):
            self.client.command("/paste")
        self.assertEqual(len(self.client.pending), 1)
        with Image.open(self.image) as source:
            for ext in (".bmp", ".tiff", ".gif"):
                path = self.root / ("sample" + ext)
                source.convert("RGB").save(path)
                part = attachments.read_file(path)
                self.assertTrue(part["image_url"]["url"].startswith("data:image/png;base64,"))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    def test_video(self):
        clip = self.root / "sample clip.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x96:r=10:d=2",
                        "-c:v", "mpeg4", str(clip)], check=True)
        video = attachments.read_file(clip)
        with self.assertRaises(ValueError):
            attachments.check([video], False)
        attachments.check([video], True)
        parts = attachments.content("what changed?", [video])
        self.assertEqual([p["type"] for p in parts], ["text", "video_pair"] * 2 + ["text"])
        self.assertEqual([p["text"] for p in parts[::2]], ["<0.50 seconds>", "<1.50 seconds>", "what changed?"])
        for pair in parts[1::2]:
            a, b = pair["frames"]
            self.assertNotEqual(a, b)
            self.assertTrue(a.startswith("data:image/jpeg;base64,"))
        clip.write_bytes(b"bad video")
        with self.assertRaisesRegex(ValueError, "decode video"):
            attachments.read_file(clip)

    def test_docx(self):
        path = self.root / "sample.docx"
        with zipfile.ZipFile(path, "w") as doc:
            doc.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:r><w:t>abc</w:t></w:r></w:p></w:document>')
        self.assertIn("abc", attachments.read_file(path)["text"])

    def test_invalid(self):
        for name in ("bad.png", "bad.docx", "bad.bin"):
            p = self.root / name
            p.write_bytes(b"abc\0")
            with self.assertRaises(ValueError):
                attachments.read_file(p)
        with self.assertRaises(ValueError):
            attachments.read_file(self.root)
        with patch.object(attachments, "LIMIT", 2), self.assertRaises(ValueError):
            attachments.read_file(self.text)


if __name__ == "__main__":
    unittest.main()
