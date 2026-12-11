import os
from pathlib import Path
import socket
import tempfile
import unittest

from storage_reconciliation import breakdown


class StorageReconciliationTests(unittest.TestCase):
    def test_counts_allocated_blocks_and_deduplicates_hardlinks_by_project(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('dataset', 'runs', 'storage', 'label-studio'):
                (root / name).mkdir()
            path = root / 'dataset/source'
            path.write_bytes(b'image')
            os.link(path, root / 'runs/link')
            owned = path.stat().st_ino
            result = breakdown(root, {1: 'alice', 2: 'bob'},
                               lambda fd: [0, 0, 0, 1 if os.fstat(fd).st_ino == owned else 0])
            self.assertEqual(result, {'alice': {'datasets': path.stat().st_blocks * 512}, 'bob': {}})
            (root / 'dataset/link').symlink_to(root / 'runs', target_is_directory=True)
            with self.assertRaises(ValueError):
                breakdown(root, {}, lambda _fd: [0, 0, 0, 0])

    def test_skips_sockets_and_fifos_while_still_rejecting_symlinks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('dataset', 'runs', 'storage', 'label-studio'):
                (root / name).mkdir()
            sock_dir = root / 'runs' / '.compute' / 'job-1' / 'tmp' / 'pymp-1'
            sock_dir.mkdir(parents=True)
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.bind(str(sock_dir / 'listener-1'))
                os.mkfifo(sock_dir / 'pipe-1')
                data_file = root / 'dataset' / 'file.bin'
                data_file.write_bytes(b'hello')
                owned = data_file.stat().st_ino
                result = breakdown(root, {1: 'alice'},
                                   lambda fd: [0, 0, 0, 1 if os.fstat(fd).st_ino == owned else 0])
                self.assertEqual(result, {'alice': {'datasets': data_file.stat().st_blocks * 512}})
            finally:
                sock.close()
            (root / 'runs' / 'bad_file_link').symlink_to(root / 'dataset' / 'file.bin')
            with self.assertRaises(ValueError):
                breakdown(root, {1: 'alice'}, lambda _fd: [0, 0, 0, 0])
