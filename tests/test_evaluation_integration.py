"""Integration checks require the dedicated disposable PostgreSQL database."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import evaluation_executor
from dataset_versioning import source_manifest, write_manifest
from resource_repository import resource_repository as registry
from tests.isolation import require_test_database, require_test_storage


@unittest.skipUnless(os.getenv('COMPUTE_TESTS') == '1', 'Requires isolated PostgreSQL test stack')
class EvaluationIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_test_database(registry.database_url)
        require_test_storage('RUNS_DIR', 'DATASET_DIR', 'STORAGE_DIR', 'TMPDIR')
        from scripts.apply_schema import apply
        with registry._connect() as connection:
            connection.execute('''create table if not exists "user"(id text primary key,email text unique,name text,
                "emailVerified" boolean default true,banned boolean default false,role text default 'user')''')
            apply(connection)

    def setUp(self):
        with registry._connect() as connection:
            connection.execute('truncate compute_jobs,compute_nodes,training_tasks,"user" cascade')
            connection.execute("insert into \"user\"(id,email) values('alice','alice@test.invalid')")

    def test_box_and_mask_filters_page_without_decoding_details_and_preserve_legacy(self):
        import evaluation_api
        from starlette.requests import Request
        request = Request({'type': 'http', 'headers': [(b'x-user-id', b'alice')]})
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = registry.upsert_dataset('alice', 'alice@test.invalid', 'sample', str(root), {})
            eid = uuid.uuid4()
            with registry._connect() as connection:
                run = connection.execute("""insert into training_tasks(owner_user_id,created_by,run_slug,task_type,model_type,status)
                    values('alice','alice','run','segmentation','mask_rcnn','completed') returning id""").fetchone()
                connection.execute("""insert into evaluations(id,owner_user_id,run_id,dataset_version_id,origin,status,result_path)
                    values(%s,'alice',%s,%s,'manual','completed',%s)""",
                    (eid, run['id'], dataset['id'], str(root / 'evaluations' / str(eid) / 'report.json')))
            writer = evaluation_executor.EvaluationWriter(
                {'id': uuid.uuid4(), 'payload': {'evaluation_id': eid}, 'dispatch_token': uuid.uuid4()}, root, root)
            self.addCleanup(writer.close)
            for i in range(100):
                writer.add(root / f'{i}.png', 'incorrect', None, {'boxOutcome': 'correct', 'maskOutcome': 'incorrect',
                           'maskCounts': {'fp': 1, 'fn': 0}, 'predictions': []})
            writer.add(root / 'legacy.png', 'incorrect', None, {'counts': {'fp': 1}})
            result = writer.finish({})
            with (result.parent / 'images.jsonl').open('r+b') as stream:
                stream.write(b'!')
            with patch.object(evaluation_api, 'RUNS_DIR', root):
                with patch.object(Path, 'open', side_effect=AssertionError('listing read a detail file')):
                    def listing(outcome, offset=0):
                        return evaluation_api.evaluation_images(eid, request, outcome, offset=offset, limit=1)
                    self.assertEqual(listing('box_incorrect')['total'], 0)
                    self.assertNotIn('maskCounts', listing('all', 100)['images'][0])
                    page = listing('mask_incorrect', 99)
                    self.assertEqual(page['total'], 100)
                    self.assertEqual([item['ordinal'] for item in page['images']], [99])
                    self.assertEqual(page['images'][0]['maskCounts']['fp'], 1)
                with self.assertRaises(evaluation_api.PublicError) as err:
                    evaluation_api.evaluation_image(eid, 0, request)
                self.assertEqual(err.exception.status, 410)
                self.assertEqual(evaluation_api.evaluation_image(eid, 1, request)['boxOutcome'], 'correct')

    def test_evaluation_persists_results_and_source_hash_in_postgres(self):
        import torch

        class Classifier(torch.nn.Module):
            def forward(self, tensor):
                return torch.tensor([[2., 0.]], device=tensor.device)

        class MutatingClassifier(Classifier):
            def __init__(self, path):
                super().__init__()
                self.path = path

            def forward(self, tensor):
                self.path.write_bytes(b'changed during evaluation')
                return super().forward(tensor)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            datasets, runs = root / 'datasets', root / 'runs'
            source, run = datasets / 'sample', runs / 'run'
            (source / 'test' / 'cat').mkdir(parents=True)
            run.mkdir(parents=True)
            Image.new('RGB', (8, 8)).save(source / 'test' / 'cat' / 'image.png')
            metadata = {'classes': ['cat', 'dog'], 'formats': ['imagefolder'], 'tasks': ['image_classification']}
            digest = write_manifest(source, source_manifest(source, metadata))
            (run / 'best.pt').write_bytes(b'checkpoint')
            (run / 'job_config.json').write_text(json.dumps({'dataset_metadata': metadata}))
            dataset = registry.upsert_dataset('alice', 'alice@test.invalid', 'sample', str(source), metadata)
            evaluation_id, job_id, token = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
            with registry._connect() as connection:
                connection.execute('update datasets set content_sha256=%s where id=%s', (digest, dataset['id']))
                run_id = connection.execute('''insert into training_tasks(owner_user_id,created_by,run_slug,task_type,model_type,status)
                    values('alice','alice','run','image_classification','resnet','completed') returning id''').fetchone()['id']
                payload = {'evaluation_id': str(evaluation_id)}
                row = connection.execute('''insert into compute_jobs(id,owner_user_id,run_id,kind,mode,status,payload,
                    dataset_version_id,dispatch_token) values(%s,'alice',%s,'evaluate','cpu','running',%s::jsonb,%s,%s) returning *''',
                    (job_id, run_id, json.dumps(payload), dataset['id'], token)).fetchone()
                connection.execute('''insert into evaluations(id,owner_user_id,run_id,dataset_version_id,compute_job_id,
                    origin,status,dataset_content_sha256) values(%s,'alice',%s,%s,%s,'manual','running',%s)''',
                    (evaluation_id, run_id, dataset['id'], job_id, digest))
            entry = {'model': Classifier(), 'classes': ['cat', 'dog'], 'image_size': 8, 'device': 'cpu'}
            with patch.object(evaluation_executor, 'DATASET_DIR', datasets), patch.object(evaluation_executor, 'RUNS_DIR', runs), \
                 patch('inference_service.load_classifier', return_value=entry):
                checkpoint = run / 'best.pt'
                image_path = source / 'test' / 'cat' / 'image.png'
                original_image = image_path.read_bytes()
                for path, message in ((checkpoint, 'Checkpoint changed'), (image_path, 'Dataset changed')):
                    entry['model'] = MutatingClassifier(path)
                    with self.assertRaisesRegex(ValueError, message):
                        evaluation_executor.evaluate_job(row, 'cpu')
                    self.assertFalse((run / 'evaluations' / f'.{evaluation_id}-{token}').exists())
                    checkpoint.write_bytes(b'checkpoint')
                    image_path.write_bytes(original_image)
                entry['model'] = Classifier()
                result, status = evaluation_executor.evaluate_job(row, 'cpu')
            report = json.loads(Path(result).read_text())
            self.assertEqual(status, 'completed')
            self.assertTrue(report['sourceVerified'])
            self.assertEqual(report['datasetContentSha256'], digest)
            self.assertEqual(report['metrics']['accuracy'], 1.0)
            with registry._connect() as connection:
                image = connection.execute('select * from evaluation_images where evaluation_id=%s', (evaluation_id,)).fetchone()
                self.assertEqual(image['outcome'], 'correct')
                self.assertEqual(connection.execute('select progress_current from compute_jobs where id=%s', (job_id,)).fetchone()['progress_current'], 1)


if __name__ == '__main__':
    unittest.main()
