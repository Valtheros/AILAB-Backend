from __future__ import annotations

import json
import hashlib
import logging
import secrets
import shutil
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from dataset_storage import dataset_lock_name, owner_dataset_root
from resource_repository import resource_repository as registry
from security_utils import contained_path, named_file_lock


STAGED_UPLOAD_TTL_SECONDS = 30 * 60
MAX_STAGED_UPLOADS_PER_USER = 3


class StagedUploadStore:
    def __init__(self, dataset_root: Path):
        self.dataset_root = dataset_root.resolve()
        self.root = contained_path(self.dataset_root, ".staged")
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def owner_root(self, owner_id: str) -> Path:
        return contained_path(owner_dataset_root(self.dataset_root, owner_id), ".staged")

    def _roots(self, owner_id: str | None = None) -> list[Path]:
        if owner_id is not None:
            return [self.owner_root(owner_id), self.root]
        roots = [self.root]
        owners = contained_path(self.dataset_root, ".owners")
        if owners.is_dir():
            for directory in owners.iterdir():
                if directory.is_dir() and not directory.is_symlink():
                    roots.append(contained_path(directory, ".staged"))
        return roots

    @staticmethod
    def _validate_token(token: str) -> None:
        if not token or len(token) > 128 or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for character in token):
            raise ValueError("Invalid upload token")

    def cleanup(self, owner_id: str | None = None) -> None:
        with self._lock, ExitStack() as resources:
            connection = None
            now = time.time()
            for root in self._roots(owner_id):
                if not root.is_dir():
                    continue
                for item in root.iterdir():
                    if not item.is_dir() or item.is_symlink() or item.name.startswith(".consuming-"):
                        continue
                    manifest = self._read_manifest(item)
                    if not manifest or (owner_id is not None and manifest.get("owner_id") != owner_id):
                        continue
                    owner = manifest.get("owner_id")
                    if not isinstance(owner, str) or not owner or manifest.get("token", item.name) != item.name:
                        continue
                    try:
                        expired = float(manifest["expires_at"]) <= now
                    except (KeyError, TypeError, ValueError):
                        continue
                    if not expired:
                        continue
                    # An import may have committed its intent but not yet renamed the stage.
                    digest = hashlib.sha256(item.name.encode()).hexdigest()
                    try:
                        with named_file_lock(self.dataset_root, dataset_lock_name(owner, digest), "dataset import"):
                            if registry.enabled:
                                if connection is None:
                                    connection = resources.enter_context(registry._connect())
                                    connection.autocommit = True
                                if connection.execute(
                                    "select 1 from dataset_import_intents where owner_user_id=%s and token_sha256=%s and status='pending'",
                                    (owner, digest),
                                ).fetchone():
                                    continue
                            if item.is_dir():
                                self._remove_stage(item)
                    except FileExistsError:
                        continue
                    except OSError:
                        logging.getLogger(__name__).warning("Could not remove expired upload", exc_info=True)

    @staticmethod
    def _remove_stage(stage: Path) -> None:
        # Keep the ownership manifest available for a retry if deleting the dataset fails.
        data = stage / "dataset"
        if data.exists():
            shutil.rmtree(data)
        shutil.rmtree(stage)

    def discard(self, token: str, owner_id: str) -> bool:
        self._validate_token(token)
        with self._lock:
            for root in self._roots(owner_id):
                candidate = contained_path(root, token)
                if candidate.is_symlink() or not candidate.is_dir():
                    continue
                manifest = self._read_manifest(candidate)
                if manifest.get("token") == token and manifest.get("owner_id") == owner_id:
                    self._remove_stage(candidate)
                    return True
            return False

    def create(self, owner_id: str, dataset_name: str, extracted_dir: Path, profile: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.cleanup(owner_id)
            owned = [
                item for root in self._roots(owner_id) if root.is_dir() for item in root.iterdir()
                if item.is_dir() and not item.is_symlink() and self._read_manifest(item).get("owner_id") == owner_id
            ]
            if len(owned) >= MAX_STAGED_UPLOADS_PER_USER:
                raise ValueError(f"At most {MAX_STAGED_UPLOADS_PER_USER} pending dataset uploads are allowed per user")
            token = secrets.token_urlsafe(32)
            root = self.owner_root(owner_id)
            root.mkdir(parents=True, exist_ok=True)
            stage_dir = contained_path(root, token)
            stage_dir.mkdir(mode=0o700)
            target = contained_path(stage_dir, "dataset")
            extracted_dir.replace(target)
            expires_at = int(time.time()) + STAGED_UPLOAD_TTL_SECONDS
            manifest = {
                "token": token,
                "owner_id": owner_id,
                "dataset_name": dataset_name,
                "expires_at": expires_at,
                "profile": profile,
                "fingerprint": self._fingerprint(target),
            }
            (stage_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            return manifest

    def peek(self, token: str, owner_id: str, *, reserved: bool = False) -> tuple[dict[str, Any], Path, Path]:
        self._validate_token(token)
        stage_dir = None
        manifest = {}
        for root in self._roots(owner_id):
            candidate = contained_path(root, token)
            candidate_manifest = self._read_manifest(candidate)
            if candidate_manifest.get("token") == token and candidate_manifest.get("owner_id") == owner_id:
                stage_dir, manifest = candidate, candidate_manifest
                break
        if stage_dir is None:
            raise FileNotFoundError("Pending upload was not found")
        if not reserved and float(manifest.get("expires_at", 0)) <= time.time():
            raise ValueError("Pending upload has expired. Upload the ZIP again.")
        dataset_dir = contained_path(stage_dir, "dataset")
        if not dataset_dir.is_dir():
            raise FileNotFoundError("Pending upload data was not found")
        if manifest.get("fingerprint") != self._fingerprint(dataset_dir):
            raise ValueError("Pending upload changed after inspection. Upload the ZIP again.")
        return manifest, dataset_dir, stage_dir

    def consume(self, token: str, owner_id: str, *, reserved: bool = False) -> tuple[dict[str, Any], Path, Path]:
        manifest, _dataset_dir, stage_dir = self.peek(token, owner_id, reserved=reserved)
        consuming_dir = contained_path(stage_dir.parent, f".consuming-{token}")
        try:
            stage_dir.replace(consuming_dir)
        except FileNotFoundError as exc:
            raise FileNotFoundError("Pending upload was already used") from exc
        return manifest, contained_path(consuming_dir, "dataset"), consuming_dir

    def find_token(self, owner_id: str, token_hash: str) -> str | None:
        # A browser refresh loses the raw token. Only match this owner's staging manifest.
        for root in self._roots(owner_id):
            if not root.is_dir():
                continue
            for item in root.iterdir():
                token = item.name.removeprefix(".consuming-")
                if hashlib.sha256(token.encode()).hexdigest() != token_hash or item.is_symlink():
                    continue
                manifest = self._read_manifest(item)
                if manifest.get("owner_id") == owner_id and manifest.get("token") == token:
                    return token
                raise ValueError("Cannot verify the pending upload owner.")
        return None

    def consuming_path(self, token: str, owner_id: str) -> Path:
        self._validate_token(token)
        roots = self._roots(owner_id)
        for name in (f".consuming-{token}", token):
            for root in roots:
                candidate = contained_path(root, name)
                manifest = self._read_manifest(candidate)
                if manifest.get("token") == token and manifest.get("owner_id") == owner_id:
                    return contained_path(root, f".consuming-{token}")
        return contained_path(roots[0], f".consuming-{token}")

    @staticmethod
    def _read_manifest(stage_dir: Path) -> dict[str, Any]:
        try:
            data = json.loads((stage_dir / "manifest.json").read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _fingerprint(dataset_dir: Path) -> str:
        digest = hashlib.sha256()
        for path in sorted((item for item in dataset_dir.rglob("*") if item.is_file()), key=lambda item: item.relative_to(dataset_dir).as_posix()):
            stat = path.stat()
            digest.update(path.relative_to(dataset_dir).as_posix().encode("utf-8"))
            digest.update(str(stat.st_size).encode("ascii"))
            digest.update(str(stat.st_mtime_ns).encode("ascii"))
        return digest.hexdigest()
