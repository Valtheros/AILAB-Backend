import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import PropertyMock, patch

from fastapi import HTTPException
from starlette.requests import Request

import main
from api_errors import PublicError


class QaRegressionTests(unittest.TestCase):
    def test_query_artifact_checks_owner_and_path(self):
        request = Request({'type': 'http', 'headers': [(b'x-user-id', b'alice')]})
        other = Request({'type': 'http', 'headers': [(b'x-user-id', b'bob')]})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'run').mkdir()
            (root / 'run' / 'train.log').write_text('private log')
            with patch.object(main, 'RUNS_DIR', root), patch.object(main, '_run_owner', return_value='alice'):
                self.assertEqual(main.download_run_file_query('run', request, 'train.log').path, root / 'run' / 'train.log')
                with self.assertRaises(HTTPException) as denied:
                    main.download_run_file_query('run', other, 'train.log')
                self.assertEqual(denied.exception.status_code, 404)
                with self.assertRaises(HTTPException) as escaped:
                    main.download_run_file_query('run', request, '../outside')
                self.assertEqual(escaped.exception.status_code, 404)

    def test_compute_required_rejects_before_legacy_queue(self):
        with patch.dict(os.environ, {'COMPUTE_REQUIRED': 'true', 'COMPUTE_ENABLED': 'false'}), patch.object(main.training_service, 'start_training_container') as start:
            with self.assertRaises(PublicError) as error:
                main._start_train_request(None, None)
            self.assertEqual(error.exception.code, 'COMPUTE_DISABLED')
            start.assert_not_called()

    def test_label_studio_classification_display_uses_declared_labels(self):
        metadata = {'formats': ['imagefolder'], 'tasks': ['image_classification'], 'classes': ['000_curve', '001_junction'],
                    'image_count': 2, 'size_bytes': 2, 'warnings': [], 'errors': [],
                    'label_schema': {'origin': 'label_studio', 'task': 'image_classification', 'classes': ['curve', 'junction']}}
        profile = main._dataset_profile(metadata)
        self.assertEqual(profile['classes'], ['curve', 'junction'])
        self.assertEqual(metadata['classes'], ['000_curve', '001_junction'])

    def test_train_again_names_the_copy_without_changing_original(self):
        request = Request({'type': 'http', 'headers': [(b'x-user-id', b'alice')]})
        original = {'id': 'old', 'display_name': 'run', 'status': 'completed', 'params': {}}
        draft = {'id': '12345678-aaaa-aaaa-aaaa-aaaaaaaaaaaa'}
        with patch.object(main.resource_repository, 'get_task', return_value=original), \
             patch.object(main.resource_repository, 'create_task', return_value=draft), \
             patch.object(main.resource_repository, 'update_task_draft', side_effect=lambda _owner, _id, values: values), \
             patch.object(main, '_task_response', side_effect=lambda row: row):
            result = main.clone_task('old', request)
        self.assertRegex(result['display_name'], r'^run \(copy \d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC - 12345678\)$')
        self.assertEqual(original['display_name'], 'run')

    def test_metrics_keep_data_without_hardcoded_interpretation(self):
        request = Request({'type': 'http', 'headers': [(b'x-user-id', b'alice')]})
        rows = [{'epoch': '1', 'train/accuracy': '0.5', 'val/accuracy': '1.0'}]
        with patch.object(main, '_run_owner', return_value='alice'), \
             patch.object(main.training_service, 'get_training_metrics', return_value=rows):
            result = main.get_metrics('run', request)
        self.assertEqual(result['metrics'], rows)
        self.assertEqual(result['insights'], [])

    def test_compare_returns_metrics_without_hardcoded_interpretation(self):
        request = Request({'type': 'http', 'headers': [(b'x-user-id', b'alice')]})
        ids = ['01234567-0000-0000-0000-000000000001', '01234567-0000-0000-0000-000000000002']
        rows = [{'id': run_id, 'run_slug': f'run-{index}', 'dataset_slug': 'data'} for index, run_id in enumerate(ids)]
        with patch.object(type(main.resource_repository), 'enabled', new_callable=PropertyMock, return_value=True), \
             patch.object(main.resource_repository, 'assert_active_user'), \
             patch.object(main.resource_repository, 'get_task', side_effect=rows), \
             patch.object(main.training_service, 'get_training_metrics', return_value=[]), \
             patch.object(main, '_read_json_file', return_value={}), \
             patch.object(main, 'build_run_comparison', side_effect=lambda task_row, **_kwargs: task_row), \
             patch.object(main, 'summarise_comparison', return_value={'warnings': []}):
            result = main.compare_dataset_runs('data', ','.join(ids), request)
        self.assertEqual(len(result['runs']), 2)
        self.assertEqual(result['insights'], [])

    def test_require_request_user_id_rejects_unverified_and_banned_users(self):
        request = Request({'type': 'http', 'headers': [(b'x-user-id', b'alice')]})
        for row in (
            None,
            {'id': 'alice', 'emailVerified': False, 'banned': False},
            {'id': 'alice', 'emailVerified': True, 'banned': True},
        ):
            connection = type('Conn', (), {
                '__enter__': lambda s: s,
                '__exit__': lambda s, *_a: None,
                'execute': lambda s, *_a, r=row: type('Res', (), {'fetchone': lambda _s: r})(),
            })()
            with patch.object(type(main.resource_repository), 'enabled', new_callable=PropertyMock, return_value=True), \
                 patch.object(main.resource_repository, '_connect', return_value=connection):
                with self.assertRaises(HTTPException) as exc:
                    main._require_request_user_id(request)
                self.assertEqual(exc.exception.status_code, 403)
        verified_row = {'id': 'alice', 'emailVerified': True, 'banned': False}
        connection = type('Conn', (), {
            '__enter__': lambda s: s,
            '__exit__': lambda s, *_a: None,
            'execute': lambda s, *_a: type('Res', (), {'fetchone': lambda _s: verified_row})(),
        })()
        with patch.object(type(main.resource_repository), 'enabled', new_callable=PropertyMock, return_value=True), \
             patch.object(main.resource_repository, '_connect', return_value=connection):
            self.assertEqual(main._require_request_user_id(request), 'alice')

    def test_job_events_never_emits_empty_metrics_regression(self):
        import asyncio
        import json

        request = Request({'type': 'http', 'headers': [(b'x-user-id', b'alice')]})
        snapshots = [
            {'job_id': 'job-1', 'status': 'running', 'project_name': 'run-1', 'logs': '', 'log_offset': 0,
             'metrics': [{'epoch': '1', 'train/loss': '0.5'}]},
            {'job_id': 'job-1', 'status': 'running', 'project_name': 'run-1', 'logs': '', 'log_offset': 0,
             'metrics': []},
            {'job_id': 'job-1', 'status': 'exited', 'project_name': 'run-1', 'logs': '', 'log_offset': 0,
             'metrics': [{'epoch': '1', 'train/loss': '0.5'}, {'epoch': '2', 'train/loss': '0.3'}]},
        ]

        async def collect():
            with patch.object(main, '_assert_job_visible'), \
                 patch.object(main.training_service, 'get_job_snapshot', side_effect=snapshots), \
                 patch.object(main.training_service, 'read_job_log_chunk', return_value=('', 0, False)), \
                 patch.object(main.asyncio, 'sleep', return_value=None):
                response = await main.job_events('job-1', request)
                chunks = []
                async for chunk in response.body_iterator:
                    chunks.append(chunk if isinstance(chunk, str) else chunk.decode('utf-8'))
                return ''.join(chunks)

        raw_stream = asyncio.run(collect())
        events = []
        for frame in raw_stream.strip().split('\n\n'):
            lines = frame.splitlines()
            event_name = next((line[7:] for line in lines if line.startswith('event: ')), '')
            data_line = next((line[6:] for line in lines if line.startswith('data: ')), '{}')
            events.append((event_name, json.loads(data_line)))

        metric_events = [data['metrics'] for name, data in events if name == 'metrics']
        self.assertEqual(len(metric_events), 1)
        self.assertEqual(len(metric_events[0]), 2)
        self.assertEqual(events[-1], ('end', {'status': 'exited'}))

    def test_discard_staged_upload_enforces_validation_intent_conflict_and_ownership(self):
        from staged_uploads import StagedUploadStore

        with tempfile.TemporaryDirectory() as temp:
            datasets = Path(temp) / 'datasets'
            scratch = Path(temp) / 'scratch'
            (scratch / 'ds' / 'train' / 'cat').mkdir(parents=True)
            (scratch / 'ds' / 'train' / 'cat' / 'img.jpg').write_bytes(b'img')
            store = StagedUploadStore(datasets)
            token = store.create('alice', 'ds', scratch / 'ds', {})['token']

            alice_req = Request({'type': 'http', 'headers': [(b'x-user-id', b'alice')]})
            bob_req = Request({'type': 'http', 'headers': [(b'x-user-id', b'bob')]})

            with patch.object(main, '_require_request_user_id', side_effect=lambda req: req.headers['x-user-id']), \
                 patch.object(main, 'DATASET_DIR', datasets), \
                 patch.object(main, 'staged_uploads', store), \
                 patch.object(type(main.resource_repository), 'enabled', new_callable=PropertyMock, return_value=False):
                # Invalid token -> 400.
                with self.assertRaises(HTTPException) as bad:
                    main.discard_staged_upload('../bad', alice_req)
                self.assertEqual(bad.exception.status_code, 400)

                # Cross-user denial -> does not discard Alice's stage.
                self.assertEqual(main.discard_staged_upload(token, bob_req), {'ok': True, 'discarded': False})
                self.assertTrue((store.owner_root('alice') / token).is_dir())

            # Active/pending import intent -> 409 without deleting stage.
            intent_conn = type('Conn', (), {
                '__enter__': lambda s: s,
                '__exit__': lambda s, *_a: None,
                'execute': lambda s, *_a: type('Res', (), {'fetchone': lambda _s: {'id': 'intent-1'}})(),
            })()
            with patch.object(main, '_require_request_user_id', return_value='alice'), \
                 patch.object(main, 'DATASET_DIR', datasets), \
                 patch.object(main, 'staged_uploads', store), \
                 patch.object(type(main.resource_repository), 'enabled', new_callable=PropertyMock, return_value=True), \
                 patch.object(main.resource_repository, '_connect', return_value=intent_conn):
                with self.assertRaises(HTTPException) as conflict:
                    main.discard_staged_upload(token, alice_req)
                self.assertEqual(conflict.exception.status_code, 409)
                self.assertTrue((store.owner_root('alice') / token).is_dir())

            # Valid owner delete when no intent exists -> discards & calls trim_idle, idempotent on repeat.
            empty_conn = type('Conn', (), {
                '__enter__': lambda s: s,
                '__exit__': lambda s, *_a: None,
                'execute': lambda s, *_a: type('Res', (), {'fetchone': lambda _s: None})(),
            })()
            with patch.object(main, '_require_request_user_id', return_value='alice'), \
                 patch.object(main, 'DATASET_DIR', datasets), \
                 patch.object(main, 'staged_uploads', store), \
                 patch.object(type(main.resource_repository), 'enabled', new_callable=PropertyMock, return_value=True), \
                 patch.object(main.resource_repository, '_connect', return_value=empty_conn), \
                 patch.object(main.storage_service, 'trim_idle') as trim_mock:
                self.assertEqual(main.discard_staged_upload(token, alice_req), {'ok': True, 'discarded': True})
                trim_mock.assert_called_once_with('alice')
                self.assertFalse((store.owner_root('alice') / token).exists())
                self.assertEqual(main.discard_staged_upload(token, alice_req), {'ok': True, 'discarded': False})
                self.assertEqual(trim_mock.call_count, 1)

    def test_list_tasks_uses_single_connection_and_skips_results_csv(self):
        from unittest.mock import MagicMock

        for count in (1, 20):
            rows = [
                {
                    'id': f'00000000-0000-0000-0000-{i:012d}',
                    'owner_user_id': 'alice',
                    'display_name': f'Task {i}',
                    'status': 'completed',
                    'task_type': 'object_detection',
                    'model_type': 'yolo',
                    'model_name': 'yolo11n',
                    'dataset_slug': 'ds',
                    'dataset_id': None,
                    'params': {'epochs': 10, 'batch_size': 8},
                    'run_slug': f'run-{i}',
                    'rq_job_id': f'job-{i}',
                    'compute_job_id': f'11111111-1111-1111-1111-{i:012d}',
                    'cj_id': f'11111111-1111-1111-1111-{i:012d}',
                    'cj_kind': 'train',
                    'cj_status': 'completed',
                    'cj_mode': 'auto',
                    'cj_requested_gpu_uuid': None,
                    'cj_assigned_gpu_uuid': None,
                    'cj_gpu_name': None,
                    'cj_queue_reason': None,
                    'cj_error_code': None,
                    'cj_error_message': None,
                    'cj_progress_current': 10,
                    'cj_progress_total': 10,
                    'cj_input_name': None,
                    'cj_input_bytes': None,
                    'cj_created_at': None,
                    'cj_started_at': None,
                    'cj_finished_at': None,
                }
                for i in range(count)
            ]

            def fake_execute(sql, _args=()):
                res = MagicMock()
                if 'from "user"' in sql:
                    res.fetchone.return_value = {'id': 'alice', 'emailVerified': True, 'banned': False}
                else:
                    res.fetchall.return_value = rows
                return res

            conn = MagicMock()
            conn.__enter__.return_value = conn
            conn.execute.side_effect = fake_execute
            request = Request({'type': 'http', 'headers': [(b'x-user-id', b'alice')]})

            with patch.object(type(main.resource_repository), 'enabled', new_callable=PropertyMock, return_value=True), \
                 patch.object(main.resource_repository, '_connect', return_value=conn) as connect_mock, \
                 patch.object(main.training_service, 'list_runs', side_effect=AssertionError('list_runs must not be called')), \
                 patch.object(main.training_service, 'get_training_metrics', side_effect=AssertionError('results.csv must not be read')), \
                 patch.object(main.compute, 'get_job', side_effect=AssertionError('N+1 compute.get_job must not be called')):
                result = main.list_tasks(request)

            self.assertEqual(connect_mock.call_count, 1)
            self.assertEqual(conn.execute.call_count, 2)
            self.assertEqual(len(result['tasks']), count)
            self.assertEqual(result['tasks'][0]['computeJob']['status'], 'completed')

    def test_get_task_reads_only_target_run_directory_and_enforces_ownership(self):
        from unittest.mock import MagicMock
        from dataset_storage import owner_run_path

        with tempfile.TemporaryDirectory() as temp:
            runs = Path(temp) / 'runs'
            run_a1 = owner_run_path(runs, 'alice', 'run-1')
            run_a2 = owner_run_path(runs, 'alice', 'run-2')
            run_b1 = owner_run_path(runs, 'bob', 'run-1')
            for idx, rdir in enumerate((run_a1, run_a2, run_b1), 1):
                rdir.mkdir(parents=True)
                (rdir / 'results.csv').write_text(f'epoch,train/loss\n{idx},0.{idx}\n', encoding='utf-8')
                (rdir / 'best.pt').write_bytes(b'weights')

            row_a1 = {
                'id': '00000000-0000-0000-0000-000000000001',
                'owner_user_id': 'alice',
                'display_name': 'Alice Run 1',
                'status': 'completed',
                'task_type': 'object_detection',
                'model_type': 'yolo',
                'model_name': 'yolo11n',
                'dataset_slug': 'ds',
                'params': {'epochs': 5},
                'run_slug': 'run-1',
                'storage_path': str(run_a1),
                'cj_id': None,
            }

            def fake_execute(sql, args=()):
                res = MagicMock()
                if 'from "user"' in sql:
                    res.fetchone.return_value = {'id': args[0], 'emailVerified': True, 'banned': False}
                else:
                    res.fetchone.return_value = row_a1 if args[0] == 'alice' else None
                return res

            conn = MagicMock()
            conn.__enter__.return_value = conn
            conn.execute.side_effect = fake_execute

            with patch.object(type(main.resource_repository), 'enabled', new_callable=PropertyMock, return_value=True), \
                 patch.object(main.resource_repository, '_connect', return_value=conn), \
                 patch.object(main.training_service, 'runs_dir', runs), \
                 patch.object(main.training_service, 'list_runs', side_effect=AssertionError('list_runs must not be called')):
                res = main.get_task(row_a1['id'], Request({'type': 'http', 'headers': [(b'x-user-id', b'alice')]}))
                self.assertEqual(res['latestMetrics'], {'epoch': '1', 'train/loss': '0.1'})
                self.assertTrue(any(f['name'] == 'best.pt' for f in res['files']))
                with self.assertRaises(HTTPException) as not_found:
                    main.get_task(row_a1['id'], Request({'type': 'http', 'headers': [(b'x-user-id', b'bob')]}))
                self.assertEqual(not_found.exception.status_code, 404)

    def test_model_app_describe_many_batches_releases_and_usage_queries(self):
        from unittest.mock import MagicMock
        import model_app_service

        rows = [
            {'id': 'app-1', 'owner_user_id': 'alice', 'name': 'One', 'slug': 'one', 'description': '', 'published': True, 'active_version': 1},
            {'id': 'app-2', 'owner_user_id': 'alice', 'name': 'Two', 'slug': 'two', 'description': '', 'published': False, 'active_version': None},
            {'id': 'app-3', 'owner_user_id': 'alice', 'name': 'Three', 'slug': 'three', 'description': '', 'published': False, 'active_version': None},
        ]
        releases = [
            {'app_id': 'app-1', 'version': 1, 'run_slug': 'run-1', 'model_type': 'mask_rcnn', 'task_type': 'segmentation',
             'tested_at': None, 'checkpoint_sha256': 'abc', 'created_at': None},
        ]
        usages = [
            {'model_app_id': 'app-1', 'requests': 4, 'completed': 3, 'failed': 1, 'pending': 0, 'averageQueueSeconds': 1.25},
        ]
        conn = MagicMock()
        conn.execute.side_effect = [
            MagicMock(fetchall=MagicMock(return_value=releases)),
            MagicMock(fetchall=MagicMock(return_value=usages)),
        ]
        result = model_app_service.describe_many(conn, rows, managing=True)
        self.assertEqual(conn.execute.call_count, 2)
        self.assertIn('is_model_app', conn.execute.call_args_list[1].args[0])
        self.assertEqual(result[0]['taskType'], 'instance_segmentation')
        self.assertEqual(result[0]['usage']['requests'], 4)
        self.assertEqual(result[1]['usage'], {'requests': 0, 'completed': 0, 'failed': 0, 'pending': 0, 'averageQueueSeconds': None})

    def test_studio_project_deleted_bridge_handles_cleanup_guards_and_idempotency(self):
        import os
        import uuid
        from unittest.mock import MagicMock
        from dataset_storage import owner_dataset_path
        import label_studio_api

        with tempfile.TemporaryDirectory() as temp:
            datasets = Path(temp) / 'datasets'
            work = Path(temp) / 'work'
            uploads = datasets / '.label-studio-uploads'
            previews = datasets / '.label-studio-previews'
            published = owner_dataset_path(datasets, 'alice', 'published-v1')
            for d in (uploads, previews, work, published):
                d.mkdir(parents=True, exist_ok=True)
            (published / 'keep.txt').write_text('keep')

            op_preview = str(uuid.uuid4())
            op_upload = str(uuid.uuid4())
            (previews / op_preview).mkdir()
            (previews / op_preview / 'img.png').write_bytes(b'preview')
            (work / op_preview).mkdir()
            (uploads / 'u.zip').write_bytes(b'zip')
            (work / op_upload).mkdir()

            project_uuid = uuid.uuid4()
            ops_rows = [
                {'id': op_preview, 'preview_only': True, 'upload_path': None, 'result': {'accepted': False}},
                {'id': op_upload, 'preview_only': False, 'upload_path': str(uploads / 'u.zip'), 'result': {}},
            ]

            def make_conn(*, projects=None, active=False, ops=None):
                conn = MagicMock()
                conn.__enter__.return_value = conn
                def exec_sql(sql, _args=()):
                    res = MagicMock()
                    if 'pg_advisory_xact_lock' in sql:
                        return res
                    if 'from label_studio_projects where' in sql:
                        res.fetchall.return_value = projects or []
                    elif "status in ('queued','running')" in sql:
                        res.fetchone.return_value = {'?column?': 1} if active else None
                    elif 'select id,preview_only' in sql:
                        res.fetchall.return_value = ops or []
                    return res
                conn.execute.side_effect = exec_sql
                return conn

            headers = [(b'authorization', b'Bearer secret'), (b'x-user-id', b'alice')]
            req = Request({'type': 'http', 'headers': headers})
            bad_secret_req = Request({'type': 'http', 'headers': [(b'authorization', b'Bearer wrong'), (b'x-user-id', b'alice')]})

            with patch.dict(os.environ, {'LABEL_STUDIO_BRIDGE_SECRET': 'secret'}), \
                 patch.object(label_studio_api, 'DATASET_DIR', datasets), \
                 patch.object(label_studio_api.jobs, 'WORK_DIR', work), \
                 patch.object(label_studio_api, 'owner', return_value={'id': 'alice', 'emailVerified': True, 'banned': False}):
                # Unauthorized secret -> 401.
                with self.assertRaises(HTTPException) as unauth:
                    label_studio_api.studio_project_deleted(12, bad_secret_req, None)
                self.assertEqual(unauth.exception.status_code, 401)

                # Owner mismatch -> 403.
                with self.assertRaises(HTTPException) as mismatch:
                    label_studio_api.studio_project_deleted(
                        12, req, label_studio_api.ProjectDeletedInput(owner_user_id='bob', ls_project_id=12)
                    )
                self.assertEqual(mismatch.exception.status_code, 403)

                # Active operation -> 409.
                with patch.object(label_studio_api.registry, '_connect', return_value=make_conn(projects=[{'id': project_uuid}], active=True)):
                    with self.assertRaises(HTTPException) as busy:
                        label_studio_api.studio_project_deleted(12, req, None)
                    self.assertEqual(busy.exception.status_code, 409)

                # Missing project row (draft cancelled) -> idempotent 200.
                with patch.object(label_studio_api.registry, '_connect', return_value=make_conn(projects=[])):
                    self.assertEqual(label_studio_api.studio_project_deleted(99, req, None), {'deleted': True, 'cleanedOperations': 0})

                # Normal permanent delete -> cleans temp files, preserves published datasets, trims & reconciles.
                with patch.object(label_studio_api.registry, '_connect', return_value=make_conn(projects=[{'id': project_uuid}], ops=ops_rows)), \
                     patch.object(label_studio_api, 'enabled', return_value=True), \
                     patch.object(label_studio_api.ledger, 'trim_idle') as trim_mock, \
                     patch.object(label_studio_api.jobs, 'request_storage_reconcile') as reconcile_mock:
                    res = label_studio_api.studio_project_deleted(
                        12, req, label_studio_api.ProjectDeletedInput(owner_user_id='alice', ls_project_id=12, external_id=project_uuid)
                    )
                self.assertEqual(res, {'deleted': True, 'cleanedOperations': 2})
                trim_mock.assert_called_once_with('alice')
                reconcile_mock.assert_called_once_with('alice')
                self.assertFalse((previews / op_preview).exists())
                self.assertFalse((work / op_preview).exists())
                self.assertFalse((work / op_upload).exists())
                self.assertFalse((uploads / 'u.zip').exists())
                self.assertTrue((published / 'keep.txt').is_file())
