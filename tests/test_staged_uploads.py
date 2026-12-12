from __future__ import annotations

import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path
from security_utils import named_file_lock

from dataset_storage import dataset_lock_name, owner_dataset_root
from staged_uploads import MAX_STAGED_UPLOADS_PER_USER, StagedUploadStore


def _make_extracted_dataset(root: Path, name: str = "sample") -> Path:
    source = root / name
    (source / "train" / "cat").mkdir(parents=True, exist_ok=True)
    (source / "train" / "cat" / "img.jpg").write_bytes(b"img")
    return source


class StagedUploadTests(unittest.TestCase):
    def test_token_is_owner_bound_and_single_stage_can_be_consumed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            (source / "data.txt").write_text("data", encoding="utf-8")
            store = StagedUploadStore(root / "datasets")
            manifest = store.create("user-a", "sample", source, {"formats": ["imagefolder"]})
            with self.assertRaises(FileNotFoundError):
                store.consume(manifest["token"], "user-b")
            peeked, pending_dataset, pending_stage = store.peek(manifest["token"], "user-a")
            self.assertEqual(peeked["dataset_name"], "sample")
            self.assertTrue(pending_dataset.is_dir())
            self.assertTrue(pending_stage.is_dir())
            self.assertTrue(pending_stage.is_relative_to(owner_dataset_root(root / "datasets", "user-a")))
            loaded, dataset_dir, _ = store.consume(manifest["token"], "user-a")
            self.assertEqual(loaded["dataset_name"], "sample")
            self.assertTrue((dataset_dir / "data.txt").is_file())
            with self.assertRaises(FileNotFoundError):
                store.consume(manifest["token"], "user-a")

    def test_legacy_tokens_still_work_and_cleanup_preserves_consuming_data(self):
        with tempfile.TemporaryDirectory() as temp:
            store = StagedUploadStore(Path(temp) / "datasets")
            token = "legacy-token"
            stage = store.root / token
            data = stage / "dataset"
            data.mkdir(parents=True)
            (data / "data.txt").write_text("preserve", encoding="utf-8")
            manifest = {"token": token, "owner_id": "user-a", "dataset_name": "sample",
                        "expires_at": time.time() + 3600, "fingerprint": store._fingerprint(data)}
            (stage / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(store.peek(token, "user-a")[2], stage)
            self.assertEqual(store.consuming_path(token, "user-a"), store.root / f".consuming-{token}")
            _, consumed, consuming = store.consume(token, "user-a")
            manifest["expires_at"] = 0
            (consuming / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            store.cleanup()
            self.assertEqual((consumed / "data.txt").read_text(encoding="utf-8"), "preserve")
            self.assertEqual(store.consuming_path(token, "user-a"), consuming)

    def test_cleanup_removes_only_expired_stages_with_valid_manifests(self):
        with tempfile.TemporaryDirectory() as temp:
            store = StagedUploadStore(Path(temp) / "datasets")
            root = store.owner_root("user-a")
            expired = root / "expired"
            malformed = root / "incomplete"
            expired.mkdir(parents=True)
            malformed.mkdir()
            (expired / "manifest.json").write_text(json.dumps({"owner_id": "user-a", "expires_at": 0}))
            (malformed / "data.txt").write_text("preserve")
            store.cleanup("user-a")
            self.assertFalse(expired.exists())
            self.assertEqual((malformed / "data.txt").read_text(), "preserve")

    def test_upload_clear_ten_times_exceeds_slot_limit_and_leaves_zero_staged_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            datasets = root / "datasets"
            scratch = root / "scratch"
            store = StagedUploadStore(datasets)

            for idx in range(10):
                extracted = _make_extracted_dataset(scratch, f"ds_{idx}")
                staged = store.create("alice", f"ds_{idx}", extracted, {"formats": ["imagefolder"]})
                self.assertTrue(store.discard(staged["token"], "alice"))
                # Idempotent double-clear returns False.
                self.assertFalse(store.discard(staged["token"], "alice"))

            owner_stage = store.owner_root("alice")
            self.assertEqual(list(owner_stage.iterdir()), [])

    def test_replace_before_import_frees_slot_and_enforces_owner_and_consuming_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            datasets = root / "datasets"
            scratch = root / "scratch"
            store = StagedUploadStore(datasets)

            tokens = []
            for idx in range(MAX_STAGED_UPLOADS_PER_USER):
                staged = store.create("alice", f"ds_{idx}", _make_extracted_dataset(scratch, f"ds_{idx}"), {})
                tokens.append(staged["token"])

            # Cross-owner discard cannot delete Alice's stage.
            self.assertFalse(store.discard(tokens[0], "bob"))
            self.assertTrue((store.owner_root("alice") / tokens[0]).is_dir())

            # Without discard, hitting the cap fails.
            with self.assertRaises(ValueError):
                store.create("alice", "extra", _make_extracted_dataset(scratch, "extra"), {})

            # Discarding one slot allows replacing with a new ZIP.
            self.assertTrue(store.discard(tokens[0], "alice"))
            replacement = store.create("alice", "replacement", _make_extracted_dataset(scratch, "rep"), {})
            self.assertTrue((store.owner_root("alice") / replacement["token"]).is_dir())

            # Consumed stages (.consuming-<token>) are never removed by discard.
            _manifest, _ds_dir, consuming_dir = store.consume(tokens[1], "alice")
            self.assertFalse(store.discard(tokens[1], "alice"))
            self.assertTrue(consuming_dir.is_dir())

    def test_cleanup_preserves_upload_under_import_lock_even_when_expired(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            datasets = root / "datasets"
            scratch = root / "scratch"
            store = StagedUploadStore(datasets)

            protected = store.create("alice", "keep", _make_extracted_dataset(scratch, "keep"), {})["token"]
            expired = store.create("alice", "drop", _make_extracted_dataset(scratch, "drop"), {})["token"]
            for token in (protected, expired):
                manifest_path = store.owner_root("alice") / token / "manifest.json"
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                data["expires_at"] = 0
                manifest_path.write_text(json.dumps(data), encoding="utf-8")

            digest = hashlib.sha256(protected.encode("ascii")).hexdigest()
            with named_file_lock(datasets, dataset_lock_name("alice", digest)):
                store.cleanup()

            self.assertTrue((store.owner_root("alice") / protected).is_dir())
            self.assertFalse((store.owner_root("alice") / expired).exists())


if __name__ == "__main__":
    unittest.main()
