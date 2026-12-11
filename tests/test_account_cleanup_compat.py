import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from starlette.requests import Request
import main
from main import _assert_legacy_user_cleanup_supported, resource_repository


class AccountCleanupCompatibilityTests(unittest.TestCase):
    def test_absent_or_other_users_legacy_data_does_not_block_cleanup(self):
        context = MagicMock()
        connection = context.__enter__.return_value

        def execute(query, params):
            result = MagicMock()
            result.fetchone.return_value = {'name': 'annotation_projects'} if 'to_regclass' in query and params[0] == 'annotation_projects' else ({'name': None} if 'to_regclass' in query else None)
            return result

        connection.execute.side_effect = execute
        with patch.object(resource_repository, '_connect', return_value=context):
            _assert_legacy_user_cleanup_supported('owner')
        self.assertEqual(
            [call.args[1][0] for call in connection.execute.call_args_list if 'to_regclass' in call.args[0]],
            ['annotation_projects', 'annotation_operations'],
        )

    def test_owned_legacy_annotation_data_blocks_cleanup(self):
        context = MagicMock()
        connection = context.__enter__.return_value

        def execute(query, params):
            result = MagicMock()
            result.fetchone.return_value = {'name': 'annotation_projects'} if 'to_regclass' in query and params[0] == 'annotation_projects' else ({'name': None} if 'to_regclass' in query else {'exists': 1})
            return result

        connection.execute.side_effect = execute
        with patch.object(resource_repository, '_connect', return_value=context), self.assertRaises(HTTPException) as error:
            _assert_legacy_user_cleanup_supported('owner')
        self.assertEqual(error.exception.status_code, 409)
        self.assertIn('previous Annotation system', error.exception.detail)

    def test_admin_delete_user_resources_checks_ailab_locks_before_label_studio(self):
        request = Request({'type': 'http', 'headers': [(b'x-user-id', b'admin')]})
        with patch.object(main, '_require_admin', return_value='admin'), \
             patch.object(main, '_assert_legacy_user_cleanup_supported'), \
             patch.object(resource_repository, 'delete_user_resource_records', side_effect=ValueError('Cancel active jobs')) as delete_records, \
             patch('label_studio_jobs.delete_account_data') as delete_ls:
            with self.assertRaises(HTTPException) as exc:
                main.admin_delete_user_resources('target', request)
        self.assertEqual(exc.exception.status_code, 409)
        delete_records.assert_called_once_with('target')
        delete_ls.assert_not_called()

    def test_admin_delete_user_resources_stops_training_before_label_studio_and_cleans_compute_dir(self):
        import tempfile
        from pathlib import Path
        request = Request({'type': 'http', 'headers': [(b'x-user-id', b'admin')]})
        events = []
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runs_dir = root / 'runs'
            dataset_dir = root / 'dataset'
            compute_dir = runs_dir / '.compute' / '11111111-1111-1111-1111-111111111111'
            compute_dir.mkdir(parents=True)
            (compute_dir / 'output.json').write_text('{}')
            with patch.object(main, 'RUNS_DIR', runs_dir), \
                 patch.object(main, 'DATASET_DIR', dataset_dir), \
                 patch.object(main, '_require_admin', return_value='admin'), \
                 patch.object(main, '_assert_legacy_user_cleanup_supported'), \
                 patch.object(resource_repository, 'delete_user_resource_records', side_effect=lambda _u: (events.append('ailab_lock'), ([], [{'run_slug': 'r1', 'rq_job_id': 'j1', 'status': 'running', 'storage_path': None}]))[1]), \
                 patch.object(main.training_service, 'stop_training_container', side_effect=lambda _j: events.append('stop_train')), \
                 patch.object(main.training_service, 'get_container_status', return_value='stopped'), \
                 patch('label_studio_jobs.delete_account_data', side_effect=lambda _u: events.append('delete_ls')), \
                 patch.object(resource_repository, 'list_user_compute_job_ids', return_value=['11111111-1111-1111-1111-111111111111']), \
                 patch.object(resource_repository, 'finalize_user_resource_delete', side_effect=lambda _u: events.append('finalize')):
                result = main.admin_delete_user_resources('target', request)
            self.assertEqual(result['status'], 'success')
            self.assertEqual(events, ['ailab_lock', 'stop_train', 'delete_ls', 'finalize'])
            self.assertFalse(compute_dir.exists())


if __name__ == '__main__':
    unittest.main()
