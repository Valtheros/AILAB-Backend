"""Integration tests require a disposable PostgreSQL database with 'test' in its name."""
import json
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

import label_studio_jobs as jobs
import label_studio_api as api
from starlette.requests import Request


DSN = os.getenv('AILAB_LABEL_ACCOUNT_TEST_DSN', '')


@unittest.skipUnless(DSN, 'Requires a disposable PostgreSQL test database')
class LabelAccountCleanupIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if 'test' not in urlsplit(DSN).path.lower():
            raise RuntimeError('Refusing to use a database without test in its name')
        cls.schema = 'label_cleanup_' + uuid.uuid4().hex
        with psycopg.connect(DSN, autocommit=True) as c:
            c.execute(sql.SQL('create schema {}').format(sql.Identifier(cls.schema)))
            c.execute(sql.SQL('set search_path to {}, public').format(sql.Identifier(cls.schema)))
            c.execute('create table "user" (id text primary key, banned boolean not null default false)')
            c.execute((Path(__file__).resolve().parents[1] / 'database/label_studio_schema.sql').read_text())

    @classmethod
    def tearDownClass(cls):
        with psycopg.connect(DSN, autocommit=True) as c:
            c.execute(sql.SQL('drop schema {} cascade').format(sql.Identifier(cls.schema)))

    def connect(self):
        return psycopg.connect(DSN, row_factory=dict_row, options=f'-c search_path={self.schema},public')

    def setUp(self):
        with self.connect() as c:
            c.execute('truncate label_studio_operations, label_studio_projects, label_studio_accounts, "user" cascade')
            c.execute('insert into "user"(id,banned) values (%s,true),(%s,true)', ('alice', 'bob'))
            c.execute('insert into label_studio_accounts(owner_user_id,ls_user_id) values (%s,1),(%s,2)', ('alice', 'bob'))
            self.alice_project = c.execute(
                "insert into label_studio_projects(owner_user_id,ls_project_id,name,kind) values('alice',1,'Alice','object_detection') returning id"
            ).fetchone()['id']
            self.bob_project = c.execute(
                "insert into label_studio_projects(owner_user_id,ls_project_id,name,kind) values('bob',2,'Bob','object_detection') returning id"
            ).fetchone()['id']

    def prepare(self):
        data = {'id': 1, 'name': 'Alice', 'kind': 'object_detection', 'external_id': str(self.alice_project)}
        request = Request({'type': 'http', 'headers': [(b'x-label-project', json.dumps(data).encode())]})
        with patch.object(api, 'bridge_owner', return_value={'id': 'alice'}):
            return api.prepare_project_deletion(1, request)

    def test_delete_blocks_old_retry_and_reservation_blocks_new_work_until_rollback(self):
        with self.connect() as c:
            c.execute("""update "user" set banned=false where id='alice'""")
            old = c.execute("""insert into label_studio_operations(owner_user_id,project_id,kind,status,created_at)
                values('alice',%s,'publish','failed',now()-interval '1 day') returning id""", (self.alice_project,)).fetchone()['id']
            c.execute("""insert into label_studio_operations(owner_user_id,project_id,kind,status)
                select 'alice',%s,'publish','completed' from generate_series(1,5)""", (self.alice_project,))
        with patch.object(jobs.registry, '_connect', side_effect=self.connect), patch.object(jobs, 'enqueue'):
            jobs.retry('alice', old)
            with self.assertRaises(api.HTTPException) as conflict:
                self.prepare()
            self.assertEqual(conflict.exception.status_code, 409)
            jobs.cancel('alice', old)
            self.assertTrue(self.prepare()['prepared'])
            with self.assertRaises(FileNotFoundError):
                jobs.retry('alice', old)
            with self.assertRaises(FileNotFoundError):
                jobs.create('alice', self.alice_project, 'publish')
            with self.connect() as c:
                c.execute("update label_studio_projects set delete_requested_at=now()-interval '5 minutes' where id=%s",
                          (self.alice_project,))
            with patch.object(jobs, 'bridge', return_value={'deleted': False}):
                jobs.reconcile_project_deletions()
            self.assertEqual(jobs.retry('alice', old)['status'], 'queued')

    def test_worker_retries_interrupted_delete_and_only_cleans_owned_temporary_files(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(jobs, 'DATASET_DIR', Path(tmp)), \
             patch.object(jobs, 'WORK_DIR', Path(tmp) / '.work'), patch.object(jobs, 'enabled', return_value=True), \
             patch.object(jobs, 'trim_idle') as trim, patch.object(jobs, 'request_storage_reconcile') as reconcile, \
             patch.object(jobs.registry, '_connect', side_effect=self.connect):
            archive = Path(tmp) / '.label-studio-uploads' / 'a.zip'
            archive.parent.mkdir()
            archive.touch()
            published = Path(tmp) / 'published-v1'
            published.mkdir()
            with self.connect() as c:
                op = c.execute("""insert into label_studio_operations(owner_user_id,project_id,kind,status,preview_only,upload_path)
                    values('alice',%s,'publish','completed',true,%s) returning id""",
                    (self.alice_project, str(archive))).fetchone()['id']
            preview = Path(tmp) / '.label-studio-previews' / str(op)
            work = jobs.WORK_DIR / str(op)
            for folder in (preview, work):
                folder.mkdir(parents=True)
            self.prepare()
            with self.assertRaises(FileNotFoundError):
                jobs.accept_preview('alice', op, discard=True)
            with self.connect() as c:
                c.execute("update label_studio_projects set delete_requested_at=now()-interval '5 minutes' where id=%s",
                          (self.alice_project,))
            with patch.object(jobs, 'bridge', return_value={'deleted': True}) as bridge:
                with patch.object(jobs.shutil, 'rmtree', side_effect=PermissionError), self.assertLogs(jobs.logger, 'ERROR'):
                    jobs.reconcile_project_deletions()
                trim.assert_not_called()
                jobs.reconcile_project_deletions()
                jobs.reconcile_project_deletions()
                self.assertEqual(bridge.call_count, 2)
            self.assertEqual(jobs.finish_project_deletion('alice', 1, self.alice_project), 0)
            self.assertTrue(published.is_dir())
            self.assertFalse(any(path.exists() for path in (preview, work, archive)))
            trim.assert_called_once_with('alice')
            reconcile.assert_called_once_with('alice')
            with self.connect() as c:
                self.assertEqual(c.execute("select status from label_studio_operations where id=%s", (op,)).fetchone()['status'], 'cancelled')
                self.assertIsNone(c.execute("select deleted_at from label_studio_projects where id=%s", (self.bob_project,)).fetchone()['deleted_at'])

    def test_removes_foreign_keys_only_for_owner_and_is_retryable(self):
        with self.connect() as c:
            for owner, project in (('alice', self.alice_project), ('bob', self.bob_project)):
                c.execute("insert into label_studio_operations(owner_user_id,project_id,kind,status) values(%s,%s,'publish','completed')", (owner, project))
        with patch.object(jobs.registry, '_connect', side_effect=self.connect), patch.object(jobs, 'bridge') as bridge:
            jobs.delete_account_data('alice')
            jobs.delete_account_data('alice')
            bridge.assert_called_once_with('alice', 'delete-account')
        with self.connect() as c:
            self.assertIsNone(c.execute("select 1 from label_studio_accounts where owner_user_id='alice'").fetchone())
            self.assertIsNotNone(c.execute("select 1 from label_studio_operations where owner_user_id='bob'").fetchone())
            c.execute("delete from \"user\" where id='alice'")
            self.assertIsNotNone(c.execute("select 1 from \"user\" where id='bob'").fetchone())

    def test_active_operation_and_bridge_failure_preserve_records(self):
        with self.connect() as c:
            c.execute("insert into label_studio_operations(owner_user_id,project_id,kind,status) values('alice',%s,'publish','running')", (self.alice_project,))
        with patch.object(jobs.registry, '_connect', side_effect=self.connect), patch.object(jobs, 'bridge') as bridge:
            with self.assertRaisesRegex(ValueError, 'active Label Studio'):
                jobs.delete_account_data('alice')
            bridge.assert_not_called()
        with self.connect() as c:
            c.execute("update label_studio_operations set status='completed' where owner_user_id='alice'")
        with patch.object(jobs.registry, '_connect', side_effect=self.connect), patch.object(jobs, 'bridge', side_effect=RuntimeError('unavailable')):
            with self.assertRaisesRegex(RuntimeError, 'unavailable'):
                jobs.delete_account_data('alice')
        with self.connect() as c:
            self.assertIsNotNone(c.execute("select 1 from label_studio_accounts where owner_user_id='alice'").fetchone())
            self.assertIsNotNone(c.execute("select 1 from label_studio_operations where owner_user_id='alice'").fetchone())


if __name__ == '__main__':
    unittest.main()
