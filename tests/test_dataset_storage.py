from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from dataset_storage import (
    dataset_lock_name,
    owner_dataset_path,
    owner_dataset_root,
    owner_run_path,
    owner_run_root,
    registered_storage_path,
    resolve_run_dir,
)


class DatasetStorageTests(unittest.TestCase):
    def test_same_dataset_slug_is_isolated_per_owner(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "datasets"
            owner_a = owner_dataset_path(root, "user-a", "car-park.coco")
            owner_b = owner_dataset_path(root, "user-b", "car-park.coco")

            self.assertNotEqual(owner_a, owner_b)
            self.assertEqual(owner_a.name, owner_b.name)
            self.assertTrue(owner_a.is_relative_to(root.resolve()))
            self.assertTrue(owner_b.is_relative_to(root.resolve()))

            owner_a.mkdir(parents=True)
            owner_b.mkdir(parents=True)
            (owner_a / "owner.txt").write_text("user-a", encoding="utf-8")
            (owner_b / "owner.txt").write_text("user-b", encoding="utf-8")

            self.assertEqual((owner_a / "owner.txt").read_text(encoding="utf-8"), "user-a")
            self.assertEqual((owner_b / "owner.txt").read_text(encoding="utf-8"), "user-b")

    def test_owner_roots_and_locks_are_stable_and_distinct(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "datasets"
            self.assertEqual(owner_dataset_root(root, "user-a"), owner_dataset_root(root, "user-a"))
            self.assertNotEqual(owner_dataset_root(root, "user-a"), owner_dataset_root(root, "user-b"))
            self.assertNotEqual(
                dataset_lock_name("user-a", "shared"),
                dataset_lock_name("user-b", "shared"),
            )

    def test_registered_storage_must_remain_under_dataset_root(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "datasets"
            expected = owner_dataset_path(root, "user-a", "sample")
            self.assertEqual(registered_storage_path(root, expected), expected)
            with self.assertRaises(ValueError):
                registered_storage_path(root, root.parent / "outside")

    def test_same_run_slug_is_isolated_per_owner(self):
        with tempfile.TemporaryDirectory() as temp:
            runs_root = Path(temp) / "runs"
            run_a = owner_run_path(runs_root, "user-a", "shared-run")
            run_b = owner_run_path(runs_root, "user-b", "shared-run")

            self.assertNotEqual(run_a, run_b)
            self.assertEqual(run_a.name, run_b.name)
            self.assertEqual(owner_run_root(runs_root, "user-a"), run_a.parent)
            self.assertTrue(run_a.is_relative_to(runs_root.resolve() / ".owners"))
            self.assertTrue(run_b.is_relative_to(runs_root.resolve() / ".owners"))

            run_a.mkdir(parents=True)
            run_b.mkdir(parents=True)
            (run_a / "owner.txt").write_text("user-a", encoding="utf-8")
            (run_b / "owner.txt").write_text("user-b", encoding="utf-8")

            self.assertEqual(resolve_run_dir(runs_root, "shared-run", owner_id="user-a"), run_a)
            self.assertEqual(resolve_run_dir(runs_root, "shared-run", owner_id="user-b"), run_b)
            self.assertEqual((resolve_run_dir(runs_root, "shared-run", owner_id="user-a") / "owner.txt").read_text(), "user-a")

    def test_resolve_run_dir_preserves_legacy_flat_paths_and_rejects_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            runs_root = Path(temp) / "runs"
            legacy = runs_root / "legacy-run"
            legacy.mkdir(parents=True)

            self.assertEqual(resolve_run_dir(runs_root, "legacy-run", owner_id="user-a"), legacy.resolve())

            owner_scoped = owner_run_path(runs_root, "user-a", "legacy-run")
            owner_scoped.mkdir(parents=True)
            self.assertEqual(resolve_run_dir(runs_root, "legacy-run", owner_id="user-a"), owner_scoped)

            self.assertEqual(
                resolve_run_dir(runs_root, "legacy-run", owner_id="user-b", storage_path=str(legacy)),
                legacy.resolve(),
            )
            with self.assertRaises(ValueError):
                resolve_run_dir(runs_root, "legacy-run", owner_id="user-a", storage_path=str(runs_root.parent / "outside"))


if __name__ == "__main__":
    unittest.main()
