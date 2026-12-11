from __future__ import annotations

import ast
import io
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path


def _safe_load_stub(text: str):
    data = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        if value.startswith("["):
            try:
                data[key.strip()] = ast.literal_eval(value)
            except Exception:
                data[key.strip()] = []
        else:
            data[key.strip()] = value
    return data


def _dump_stub(data, *_args, **_kwargs):
    return "\n".join(f"{key}: {value}" for key, value in data.items()) + "\n"


if "yaml" not in sys.modules:
    sys.modules["yaml"] = types.SimpleNamespace(safe_load=_safe_load_stub, dump=_dump_stub)

from dataset_utils import safe_dataset_name
from security_utils import (
    ReversibleDirectoryRemoval,
    ReversibleDirectoryReplace,
    contained_path,
    named_file_lock,
    safe_extract_zip,
    validate_slug,
)


class SecurityUtilsTests(unittest.TestCase):
    def test_slug_rejects_parent_directory(self):
        with self.assertRaises(ValueError):
            validate_slug("..", "dataset name")

    def test_slug_rejects_windows_reserved_name(self):
        with self.assertRaises(ValueError):
            validate_slug("CON", "dataset name")

    def test_dataset_name_falls_back_for_non_ascii_filename(self):
        self.assertEqual(safe_dataset_name("ข้อมูล.zip"), "dataset")

    def test_contained_path_rejects_sibling_prefix_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "run"
            root.mkdir()
            with self.assertRaises(ValueError):
                contained_path(root, "../run-sibling/file.txt")


    def test_named_file_lock_rejects_concurrent_same_name(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with named_file_lock(root, "shared_dataset", "dataset name"):
                with self.assertRaises(FileExistsError):
                    with named_file_lock(root, "shared_dataset", "dataset name"):
                        pass
                with self.assertRaises(FileExistsError):
                    with named_file_lock(root, "shared_dataset", "dataset name"):
                        pass
            self.assertTrue((root / ".locks" / "shared_dataset.lock").exists())

    def test_stale_lock_file_does_not_block_new_writer(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            locks = root / ".locks"
            locks.mkdir()
            (locks / "shared_dataset.lock").write_text("999999", encoding="utf-8")
            with named_file_lock(root, "shared_dataset", "dataset name"):
                pass

    def test_directory_replace_rolls_back_to_original(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "dataset"
            staging = root / "staging"
            target.mkdir()
            staging.mkdir()
            (target / "value.txt").write_text("old", encoding="utf-8")
            (staging / "value.txt").write_text("new", encoding="utf-8")
            operation = ReversibleDirectoryReplace(staging, target).apply()
            operation.rollback()
            self.assertEqual((target / "value.txt").read_text(encoding="utf-8"), "old")
            self.assertEqual((staging / "value.txt").read_text(encoding="utf-8"), "new")

    def test_directory_removal_rolls_back_to_original(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "run"
            target.mkdir()
            operation = ReversibleDirectoryRemoval(target).apply()
            operation.rollback()
            self.assertTrue(target.is_dir())

    def test_safe_extract_rejects_parent_directory(self):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as output:
            output.writestr("../outside.txt", "unsafe")
        archive.seek(0)
        with tempfile.TemporaryDirectory() as temp:
            with zipfile.ZipFile(archive) as source, self.assertRaises(ValueError):
                safe_extract_zip(source, Path(temp) / "dataset")

    def test_safe_extract_treats_zero_byte_implied_directory_as_directory(self):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as output:
            output.writestr("smoke_yolo", "")
            output.writestr("smoke_yolo/images/train/image.jpg", b"image")
        archive.seek(0)
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "dataset"
            with zipfile.ZipFile(archive) as source:
                safe_extract_zip(source, target)
            self.assertTrue((target / "smoke_yolo" / "images" / "train" / "image.jpg").is_file())

    def test_safe_extract_rejects_spoofed_header_file_size_and_cleans_up(self):
        import struct
        import zlib

        payload = b"A" * 65536
        compressor = zlib.compressobj(level=9, wbits=-zlib.MAX_WBITS)
        compressed = compressor.compress(payload) + compressor.flush()
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        name = b"train/class_a/bomb.jpg"
        spoofed_size = 10
        local_header = struct.pack(
            "<IHHHHHIIIHH",
            0x04034B50, 20, 0, 8, 0, 0, crc, len(compressed), spoofed_size, len(name), 0,
        ) + name
        cd_offset = len(local_header) + len(compressed)
        central_header = struct.pack(
            "<IHHHHHHIIIHHHHHII",
            0x02014B50, 20, 20, 0, 8, 0, 0, crc, len(compressed), spoofed_size, len(name), 0, 0, 0, 0, 0, 0,
        ) + name
        eocd = struct.pack(
            "<IHHHHIIH",
            0x06054B50, 0, 0, 1, 1, len(central_header), cd_offset, 0,
        )
        raw_zip = local_header + compressed + central_header + eocd
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "dataset"
            with zipfile.ZipFile(io.BytesIO(raw_zip)) as source:
                with self.assertRaises((zipfile.BadZipFile, ValueError)):
                    safe_extract_zip(source, target)
            self.assertFalse(target.exists())

            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as builder:
                builder.writestr("train/class_a/tiny.jpg", b"A" * 10)
            archive.seek(0)
            with zipfile.ZipFile(archive) as source:
                original_open = source.open
                def spoofed_open(member, *args, **kwargs):
                    if member.filename.endswith("tiny.jpg"):
                        return io.BytesIO(b"A" * 1024)
                    return original_open(member, *args, **kwargs)
                source.open = spoofed_open
                with self.assertRaisesRegex(ValueError, "maximum allowed size"):
                    safe_extract_zip(source, target)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
