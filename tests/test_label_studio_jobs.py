import json
import unittest
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import label_studio_jobs as jobs


class QueueDurabilityTests(unittest.TestCase):
    def test_disabled_account_cannot_create_or_retry_operations(self):
        context = MagicMock()
        context.__enter__.return_value.execute.return_value.fetchone.return_value = None
        with patch.object(jobs.registry, '_connect', return_value=context), patch.object(jobs, 'enqueue') as enqueue:
            with self.assertRaisesRegex(ValueError, 'disabled'):
                jobs.create('owner', 'project', 'import')
            with self.assertRaisesRegex(ValueError, 'disabled'):
                jobs.retry('owner', 'operation')
            enqueue.assert_not_called()

    def test_account_cleanup_requires_disabled_account(self):
        context = MagicMock()
        context.__enter__.return_value.execute.return_value.fetchone.return_value = None
        with patch.object(jobs.registry, '_connect', return_value=context), patch.object(jobs, 'bridge') as bridge:
            with self.assertRaisesRegex(ValueError, 'Disable this account'):
                jobs.delete_account_data('owner')
            bridge.assert_not_called()

    def test_account_cleanup_refuses_active_operations(self):
        context = MagicMock()
        connection = context.__enter__.return_value
        connection.execute.return_value.fetchone.return_value = {'exists': 1}
        connection.execute.return_value.fetchall.side_effect = [[], [{'status': 'running'}]]
        with patch.object(jobs.registry, '_connect', return_value=context), patch.object(jobs, 'bridge') as bridge:
            with self.assertRaisesRegex(ValueError, 'active Label Studio'):
                jobs.delete_account_data('owner')
            bridge.assert_not_called()

    def test_account_cleanup_removes_only_owned_artifacts(self):
        context = MagicMock()
        connection = context.__enter__.return_value
        operation_id = 'f743540c-57df-4732-bf60-a92037566002'
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            upload = root / '.label-studio-uploads' / 'owned.zip'
            upload.parent.mkdir()
            upload.touch()
            preview = root / '.label-studio-previews' / operation_id
            preview.mkdir(parents=True)
            other = root / '.label-studio-previews' / 'other'
            other.mkdir()
            connection.execute.return_value.fetchall.side_effect = [[], [{'id': operation_id, 'status': 'completed', 'upload_path': str(upload)}]]
            connection.execute.return_value.fetchone.return_value = {'exists': 1}
            with patch.object(jobs, 'DATASET_DIR', root), patch.object(jobs, 'WORK_DIR', root / '.label-studio-work'), patch.object(jobs.registry, '_connect', return_value=context), patch.object(jobs, 'bridge') as bridge:
                jobs.delete_account_data('owner')
            bridge.assert_called_once_with('owner', 'delete-account')
            self.assertFalse(upload.exists())
            self.assertFalse(preview.exists())
            self.assertTrue(other.exists())
            self.assertTrue(all(call.args[1] == ('owner',) for call in connection.execute.call_args_list if call.args[0].startswith('delete from label_studio_')))

    def test_validation_error_is_visible_but_server_details_are_private(self):
        message = 'Image 403 is unfinished. Submit its annotation or exclude it before publishing.'
        self.assertEqual(jobs.operation_error(jobs.BridgeError(message, 400)), message)
        for error in (jobs.BridgeError('secret database credentials', 503), RuntimeError('secret database credentials')):
            self.assertNotIn('secret', jobs.operation_error(error))
        self.assertLessEqual(len(jobs.operation_error(jobs.BridgeError('x' * 1000, 400))), 500)

    def test_preview_requires_owner_and_completed_state(self):
        context = MagicMock()
        connection = context.__enter__.return_value
        with patch.object(jobs.registry, '_connect', return_value=context), patch.object(jobs.registry, 'upsert_dataset') as register:
            connection.execute.return_value.fetchone.return_value = None
            with self.assertRaises(FileNotFoundError):
                jobs.accept_preview('other-user', 'preview')
            connection.execute.return_value.fetchone.return_value = {'preview_only': True, 'result': {}, 'status': 'running'}
            with self.assertRaises(ValueError):
                jobs.accept_preview('owner', 'preview')
            register.assert_not_called()

    def test_discard_removes_only_preview_without_registering_dataset(self):
        context = MagicMock()
        connection = context.__enter__.return_value
        connection.execute.return_value.fetchone.return_value = {'id': 'preview', 'preview_only': True, 'result': {}, 'status': 'completed'}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            preview = root / '.label-studio-previews' / 'preview'
            preview.mkdir(parents=True)
            original = root / 'original.png'
            original.touch()
            with patch.object(jobs, 'DATASET_DIR', root), patch.object(jobs.registry, '_connect', return_value=context), \
                 patch.object(jobs.registry, 'upsert_dataset') as register, patch.object(jobs, 'request_storage_reconcile') as refresh:
                self.assertEqual(jobs.accept_preview('owner', 'preview', discard=True), {'discarded': True})
                refresh.assert_called_once_with('owner')
                register.assert_not_called()
            self.assertFalse(preview.exists())
            self.assertTrue(original.exists())

    def test_accept_is_idempotent(self):
        context = MagicMock()
        result = {'accepted': True, 'datasetId': 'dataset'}
        context.__enter__.return_value.execute.return_value.fetchone.return_value = {'preview_only': True, 'result': result}
        with patch.object(jobs.registry, '_connect', return_value=context), patch.object(jobs.registry, 'upsert_dataset') as register:
            self.assertEqual(jobs.accept_preview('owner', 'preview'), result)
            register.assert_not_called()

    def test_accept_rejects_changed_preview_before_moving_or_registering(self):
        from dataset_versioning import source_manifest, write_manifest

        operation_id = 'preview'
        context = MagicMock()
        context.__enter__.return_value.execute.return_value.fetchone.return_value = {
            'id': operation_id, 'preview_only': True, 'result': {'datasetName': 'dataset'},
            'status': 'completed', 'version': 1, 'project_id': 'project',
        }
        guard = MagicMock()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            preview = root / '.label-studio-previews' / operation_id
            preview.mkdir(parents=True)
            (preview / 'image.png').write_bytes(b'original')
            metadata = {'classes': ['object'], 'formats': [], 'tasks': []}
            digest = write_manifest(preview, source_manifest(preview, metadata))
            (preview / '.ailab_dataset.json').write_text(json.dumps({
                'label_studio_operation': operation_id, 'label_schema': {}, 'content_sha256': digest}))
            (preview / 'image.png').write_bytes(b'changed')
            with patch.object(jobs, 'DATASET_DIR', root), patch.object(jobs.registry, '_connect', return_value=context), \
                 patch.object(jobs.registry, 'dataset_guard', return_value=guard), \
                 patch.object(jobs, 'inspect_dataset', return_value=metadata), \
                 patch.object(jobs, 'validate_dataset_for_upload'), patch.object(jobs.registry, 'upsert_dataset') as register:
                with self.assertRaisesRegex(ValueError, 'Dataset changed'):
                    jobs.accept_preview('owner', operation_id)
            register.assert_not_called()
            self.assertEqual((preview / 'image.png').read_bytes(), b'changed')

    def test_job_identity_is_committed_before_redis_enqueue(self):
        events = []
        connection = MagicMock()
        connection.execute.return_value.fetchone.return_value = {'id': 'operation'}
        context = MagicMock()
        context.__enter__.return_value = connection
        context.__exit__.side_effect = lambda *args: events.append('commit')
        queue = MagicMock()
        queue.enqueue.side_effect = lambda *args, **kwargs: events.append('enqueue')
        with patch.object(jobs.registry, '_connect', return_value=context), patch.object(jobs, 'Queue', return_value=queue):
            jobs.enqueue('operation')
        self.assertEqual(events, ['commit', 'enqueue'])

    def test_cancelled_operation_is_not_enqueued(self):
        context = MagicMock()
        context.__enter__.return_value.execute.return_value.fetchone.return_value = None
        queue = MagicMock()
        with patch.object(jobs.registry, '_connect', return_value=context), patch.object(jobs, 'Queue', return_value=queue):
            jobs.enqueue('operation')
        queue.enqueue.assert_not_called()

    def test_operation_is_not_run_twice_when_database_lock_is_held(self):
        context = MagicMock()
        context.__enter__.return_value.execute.return_value.fetchone.return_value = {'acquired': False}
        with patch.object(jobs.registry, '_connect', return_value=context), patch.object(jobs, '_run') as run:
            jobs.run('operation')
        run.assert_not_called()

    def test_repeated_worker_crashes_do_not_retry_forever(self):
        context = MagicMock()
        connection = context.__enter__.return_value
        connection.execute.return_value.fetchall.return_value = [{
            'id': 'operation', 'status': 'running', 'rq_job_id': None, 'attempt': 3, 'cancel_requested': False,
            'owner_user_id': 'owner', 'preview_only': True,
        }]
        connection.execute.return_value.fetchone.return_value = {'acquired': True}
        with patch.object(jobs.registry, '_connect', return_value=context), patch.object(jobs, 'Redis'), patch.object(jobs, 'enqueue') as enqueue:
            jobs.recover()
        enqueue.assert_not_called()
        self.assertTrue(any('Worker stopped repeatedly' in call.args[0] for call in connection.execute.call_args_list))

    def test_delete_account_data_preserves_deleted_at_when_bridge_fails(self):
        context = MagicMock()
        connection = context.__enter__.return_value
        connection.execute.return_value.fetchone.return_value = {'exists': 1}
        connection.execute.return_value.fetchall.side_effect = [[], [{'id': 'op-1', 'status': 'completed', 'upload_path': None}]]
        with patch.object(jobs.registry, '_connect', return_value=context), \
             patch.object(jobs, 'bridge', side_effect=jobs.BridgeError('down', 503)):
            with self.assertRaises(jobs.BridgeError):
                jobs.delete_account_data('owner')
        self.assertFalse(any('deleted_at' in call.args[0] for call in connection.execute.call_args_list))

    def test_cleanup_continues_after_bridge_error_and_clears_404_snapshots(self):
        op_fail = {'id': '11111111-1111-1111-1111-111111111111', 'owner_user_id': 'alice', 'snapshot_id': 's1', 'upload_path': None}
        op_404 = {'id': '22222222-2222-2222-2222-222222222222', 'owner_user_id': 'bob', 'snapshot_id': 's2', 'upload_path': None}
        expired_conn = MagicMock()
        expired_conn.execute.return_value.fetchall.return_value = []
        list_conn = MagicMock()
        list_conn.execute.return_value.fetchall.return_value = [{'id': op_fail['id']}, {'id': op_404['id']}]
        conn_1 = MagicMock()
        conn_1.execute.return_value.fetchone.return_value = op_fail
        conn_2 = MagicMock()
        conn_2.execute.return_value.fetchone.return_value = op_404
        contexts = [MagicMock(), MagicMock(), MagicMock(), MagicMock()]
        contexts[0].__enter__.return_value = expired_conn
        contexts[1].__enter__.return_value = list_conn
        contexts[2].__enter__.return_value = conn_1
        contexts[3].__enter__.return_value = conn_2

        def fake_bridge(_owner, _action, payload):
            if payload['snapshot'] == 's1':
                raise jobs.BridgeError('upstream down', 503)
            raise jobs.BridgeError('not found', 404)

        with tempfile.TemporaryDirectory() as folder, \
             patch.object(jobs, 'DATASET_DIR', Path(folder)), \
             patch.object(jobs, 'WORK_DIR', Path(folder) / '.work'), \
             patch.object(jobs.registry, '_connect', side_effect=contexts), \
             patch.object(jobs, 'bridge', side_effect=fake_bridge):
            jobs.cleanup()
        self.assertFalse(any('snapshot_id=null' in call.args[0] for call in conn_1.execute.call_args_list))
        self.assertTrue(any('snapshot_id=null' in call.args[0] for call in conn_2.execute.call_args_list))

    def test_pending_storage_refresh_does_not_wait_for_or_reset_periodic_sweep(self):
        refresh = MagicMock()
        with patch.object(jobs, '_NEXT_STAGED_CLEANUP', 9000.0):
            timers = jobs.run_periodic_maintenance(1000, 1500, 1500, 1300, reconcile_fn=refresh)
        self.assertEqual(timers, (1500, 1500, 1300))
        refresh.assert_called_once_with(requested_only=True)

    def test_periodic_maintenance_isolates_failures_and_updates_timers_independently(self):
        called = []
        with patch.object(jobs, '_NEXT_STAGED_CLEANUP', 0.0), \
             patch.object(jobs, 'reconcile_project_deletions', side_effect=lambda: called.append('deletions')):
            next_cleanup, next_index, next_reconcile = jobs.run_periodic_maintenance(
                1000.0, 0.0, 0.0, 0.0,
                cleanup_fn=lambda: (_ for _ in ()).throw(RuntimeError('cleanup boom')),
                cleanup_indexes_fn=lambda: called.append('indexes'),
                reconcile_fn=lambda: called.append('reconcile'),
                cleanup_staged_fn=lambda: called.append('staged'),
            )
            self.assertEqual(called, ['staged', 'indexes', 'deletions', 'reconcile'])
            self.assertEqual(next_cleanup, 1060.0)
            self.assertEqual(next_index, 4600.0)
            self.assertEqual(next_reconcile, 1300.0)
            self.assertEqual(jobs._NEXT_STAGED_CLEANUP, 1600.0)

    def test_cleanup_staged_uploads_skips_pending_import_intent_hashes(self):
        import hashlib
        import json
        from staged_uploads import StagedUploadStore

        with tempfile.TemporaryDirectory() as folder:
            datasets = Path(folder) / 'datasets'
            scratch = Path(folder) / 'scratch'
            for name in ('keep', 'drop'):
                (scratch / name / 'train' / 'cat').mkdir(parents=True)
                (scratch / name / 'train' / 'cat' / 'img.jpg').write_bytes(b'img')
            store = StagedUploadStore(datasets)
            keep_token = store.create('alice', 'keep', scratch / 'keep', {})['token']
            drop_token = store.create('alice', 'drop', scratch / 'drop', {})['token']
            for token in (keep_token, drop_token):
                manifest_path = store.owner_root('alice') / token / 'manifest.json'
                data = json.loads(manifest_path.read_text(encoding='utf-8'))
                data['expires_at'] = 0
                manifest_path.write_text(json.dumps(data), encoding='utf-8')

            keep_hash = hashlib.sha256(keep_token.encode('ascii')).hexdigest()
            context = MagicMock()
            def lookup(sql, args):
                self.assertIn("status='pending'", sql)
                return MagicMock(fetchone=lambda: args == ('alice', keep_hash))
            context.__enter__.return_value.execute.side_effect = lookup
            with patch.object(jobs, 'DATASET_DIR', datasets), \
                 patch.object(type(jobs.registry), 'enabled', new_callable=unittest.mock.PropertyMock, return_value=True), \
                 patch.object(jobs.registry, '_connect', return_value=context):
                jobs.cleanup_staged_uploads()

            self.assertTrue((store.owner_root('alice') / keep_token).is_dir())
            self.assertFalse((store.owner_root('alice') / drop_token).exists())

    def test_run_cancels_queued_operation_when_user_is_banned(self):
        context = MagicMock()
        connection = context.__enter__.return_value
        connection.execute.return_value.fetchone.side_effect = [
            {'id': 'op-1', 'owner_user_id': 'alice', 'status': 'queued', 'cancel_requested': False},
            None,
        ]
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(jobs, 'WORK_DIR', Path(folder)), \
             patch.object(jobs.registry, '_connect', return_value=context):
            jobs._run('op-1')
        self.assertTrue(any("status='cancelled'" in call.args[0] for call in connection.execute.call_args_list))
