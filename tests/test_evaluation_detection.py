from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as coco_mask

from evaluation_detection import _coco_test_data, _yolo_test_data, evaluate_detection


class FakeDetector:
    def __init__(self, instance=False):
        self.roi_heads = SimpleNamespace()
        self.instance = instance

    def __call__(self, images):
        if images[0].mean().item() < .5:
            output = {'boxes': torch.tensor([[1., 1., 5., 5.]]), 'labels': torch.tensor([1]),
                      'scores': torch.tensor([.9])}
            if self.instance:
                mask = torch.zeros((1, 1, 8, 8))
                mask[:, :, 1:5, 1:5] = 1
                output['masks'] = mask
            return [output]
        output = {'boxes': torch.tensor([[0., 0., 2., 2.]]), 'labels': torch.tensor([2]),
                  'scores': torch.tensor([.9])}
        if self.instance:
            mask = torch.zeros((1, 1, 8, 8))
            mask[:, :, :2, :2] = 1
            output['masks'] = mask
        return [output]


class EvaluationDetectionTests(unittest.TestCase):
    def test_coco_boxes_masks_negative_images_and_reordered_classes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images = root / 'test' / 'images'
            images.mkdir(parents=True)
            Image.new('RGB', (8, 8), 'black').save(images / 'a.png')
            Image.new('RGB', (8, 8), 'white').save(images / 'b.png')
            binary = np.zeros((8, 8), dtype=np.uint8)
            binary[1:5, 1:5] = 1
            encoded = coco_mask.encode(np.asfortranarray(binary))
            document = {'images': [{'id': 9, 'file_name': 'images/a.png', 'width': 8, 'height': 8},
                                   {'id': 10, 'file_name': 'images/b.png', 'width': 8, 'height': 8}],
                        'categories': [{'id': 8, 'name': 'bus'}, {'id': 4, 'name': 'car'}],
                        'annotations': [{'id': 1, 'image_id': 9, 'category_id': 4, 'bbox': [1, 1, 4, 4],
                                         'area': 16, 'iscrowd': 0,
                                         'segmentation': {'size': encoded['size'], 'counts': encoded['counts'].decode()}}]}
            (root / 'test' / '_annotations.coco.json').write_text(json.dumps(document))
            entry = {'kind': 'instance', 'model': FakeDetector(instance=True), 'classes': ['car', 'bus'], 'device': 'cpu'}
            writer = MagicMock()
            writer.save_mask.side_effect = lambda kind, mask: f'{kind}.png'
            writer.add.side_effect = lambda source, outcome, score, detail, **kwargs: json.dumps(detail, allow_nan=False)
            with patch('segmentation_inference.load_segmenter', return_value=entry):
                result = evaluate_detection({}, root, {'formats': ['coco_instances']}, root, 'mask_rcnn',
                                            writer, 'cpu', MagicMock())
            self.assertEqual((result['status'], result['evaluated'], result['skipped']), ('completed', 2, 0))
            self.assertAlmostEqual(result['metrics']['boxes']['map50'], 1.0)
            self.assertAlmostEqual(result['metrics']['masks']['map50'], 1.0)
            self.assertEqual(result['classMapping'], {'8': 'bus', '4': 'car'})
            self.assertEqual([call.args[1] for call in writer.add.call_args_list], ['correct', 'incorrect'])
            self.assertEqual(writer.add.call_args_list[1].args[3]['counts']['fp'], 1)

    def test_coco_polygon_results_remain_json_serializable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'test').mkdir()
            Image.new('RGB', (8, 8), 'black').save(root / 'test' / 'a.png')
            document = {'images': [{'id': 1, 'file_name': 'a.png', 'width': 8, 'height': 8}],
                        'categories': [{'id': 1, 'name': 'car'}],
                        'annotations': [{'id': 1, 'image_id': 1, 'category_id': 1,
                                         'bbox': [1, 1, 4, 4], 'area': 16, 'iscrowd': 0,
                                         'segmentation': [[1, 1, 5, 1, 5, 5, 1, 5]]}]}
            (root / 'test' / '_annotations.coco.json').write_text(json.dumps(document))
            entry = {'kind': 'instance', 'model': FakeDetector(instance=True), 'classes': ['car'], 'device': 'cpu'}
            writer = MagicMock()
            writer.save_mask.side_effect = lambda kind, mask: f'{kind}.png'
            writer.add.side_effect = lambda source, outcome, score, detail, **kwargs: json.dumps(detail, allow_nan=False)
            with patch('segmentation_inference.load_segmenter', return_value=entry):
                result = evaluate_detection({}, root, {'formats': ['coco_instances']}, root, 'mask_rcnn',
                                            writer, 'cpu', MagicMock())
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(writer.add.call_args.args[3]['actual'][0]['segmentation'],
                             document['annotations'][0]['segmentation'])

    def test_no_test_does_not_fall_back_to_train(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'train').mkdir()
            (root / 'train' / '_annotations.coco.json').write_text('{}')
            self.assertIsNone(_coco_test_data(root, ['car']))

    def test_model_errors_are_not_reported_as_corrupt_detection_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'test').mkdir()
            Image.new('RGB', (8, 8)).save(root / 'test' / 'a.png')
            (root / 'test' / '_annotations.coco.json').write_text(json.dumps({
                'images': [{'id': 1, 'file_name': 'a.png', 'width': 8, 'height': 8}],
                'categories': [{'id': 1, 'name': 'car'}], 'annotations': []}))
            entry = {'kind': 'detector', 'model': FakeDetector(), 'classes': ['car'], 'device': 'cpu'}
            writer = MagicMock()
            with patch('detection_inference.load_detector', return_value=entry), \
                 patch('evaluation_detection._prediction', side_effect=ValueError('model is broken')):
                with self.assertRaisesRegex(ValueError, 'model is broken'):
                    evaluate_detection({}, root, {'formats': ['coco']}, root, 'faster_rcnn', writer, 'cpu', MagicMock())
            writer.add.assert_not_called()

    def test_coco_unknown_classes_and_train_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'test').mkdir()
            path = root / 'test' / '_annotations.coco.json'
            document = {'images': [{'id': 1, 'file_name': 'train/image.png'}],
                        'categories': [{'id': 1, 'name': 'unknown'}], 'annotations': []}
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, 'does not know'):
                _coco_test_data(root, ['car'])
            document['categories'][0]['name'] = 'car'
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, 'training or validation'):
                _coco_test_data(root, ['car'])

    def test_yolo_uses_importer_path_normalization_without_using_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'test' / 'images').mkdir(parents=True)
            (root / 'valid' / 'images').mkdir(parents=True)
            Image.new('RGB', (8, 8)).save(root / 'test' / 'images' / 'test.png')
            yaml = root / 'data.yaml'
            yaml.write_text('train: ../train/images\ntest: ../test/images\nnames: [car]\n')
            items, mapping = _yolo_test_data(root, ['car'])
            self.assertEqual(len(items), 1)
            self.assertEqual(mapping, {'0': 'car'})
            yaml.write_text('train: ../train/images\ntest: ../valid/images\nnames: [car]\n')
            with self.assertRaisesRegex(ValueError, 'training or validation'):
                _yolo_test_data(root, ['car'])

    def test_mask_rcnn_marks_image_incorrect_when_box_matches_but_mask_fails(self):
        class BoxOnlyDetector:
            def __init__(self):
                self.roi_heads = SimpleNamespace()

            def __call__(self, images):
                # Perfect bounding box [1,1,5,5] matching GT, but disjoint mask at [5:8,5:8].
                mask = torch.zeros((1, 1, 8, 8))
                mask[:, :, 5:8, 5:8] = 1
                return [{
                    'boxes': torch.tensor([[1., 1., 5., 5.]]),
                    'labels': torch.tensor([1]),
                    'scores': torch.tensor([.9]),
                    'masks': mask,
                }]

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'test').mkdir()
            Image.new('RGB', (8, 8), 'black').save(root / 'test' / 'a.png')
            Image.new('RGB', (8, 8), 'white').save(root / 'test' / 'empty.png')
            gt_mask = np.zeros((8, 8), dtype=np.uint8)
            gt_mask[1:5, 1:5] = 1
            encoded_gt = coco_mask.encode(np.asfortranarray(gt_mask))
            crowd_mask = np.zeros((8, 8), dtype=np.uint8)
            crowd_mask[0:1, 0:1] = 1
            encoded_crowd = coco_mask.encode(np.asfortranarray(crowd_mask))
            document = {
                'images': [
                    {'id': 1, 'file_name': 'a.png', 'width': 8, 'height': 8},
                    {'id': 2, 'file_name': 'empty.png', 'width': 8, 'height': 8},
                ],
                'categories': [{'id': 1, 'name': 'car'}],
                'annotations': [
                    {'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [1, 1, 4, 4], 'area': 16, 'iscrowd': 0,
                     'segmentation': {'size': encoded_gt['size'], 'counts': encoded_gt['counts'].decode()}},
                    {'id': 2, 'image_id': 2, 'category_id': 1, 'bbox': [0, 0, 1, 1], 'area': 1, 'iscrowd': 1,
                     'segmentation': {'size': encoded_crowd['size'], 'counts': encoded_crowd['counts'].decode()}},
                ],
            }
            (root / 'test' / '_annotations.coco.json').write_text(json.dumps(document))
            box_only_model = BoxOnlyDetector()
            writer = MagicMock()
            writer.save_mask.side_effect = lambda kind, mask: f'{kind}.png'
            writer.add.side_effect = lambda source, outcome, score, detail, **kwargs: json.dumps(detail, allow_nan=False)

            calls = [0]

            def detect_call(images):
                calls[0] += 1
                if calls[0] == 1:
                    return box_only_model(images)
                return [{'boxes': torch.empty((0, 4)), 'labels': torch.empty((0,), dtype=torch.long),
                         'scores': torch.empty((0,)), 'masks': torch.empty((0, 1, 8, 8))}]

            class CallableModel:
                roi_heads = SimpleNamespace()

                def __call__(self, images):
                    return detect_call(images)

            entry = {'kind': 'instance', 'model': CallableModel(), 'classes': ['car'], 'device': 'cpu'}

            with patch('segmentation_inference.load_segmenter', return_value=entry):
                result = evaluate_detection({}, root, {'formats': ['coco_instances']}, root, 'mask_rcnn',
                                            writer, 'cpu', MagicMock())

            self.assertAlmostEqual(result['metrics']['boxes']['map50'], 1.0)
            self.assertEqual(result['metrics']['masks']['map50'], 0.0)
            first_call = writer.add.call_args_list[0]
            self.assertEqual(first_call.args[1], 'incorrect')
            self.assertEqual(first_call.kwargs['fp'], 1)
            self.assertEqual(first_call.kwargs['fn'], 1)
            detail = first_call.args[3]
            self.assertEqual(detail['boxCounts'], {'tp': 1, 'fp': 0, 'fn': 0})
            self.assertEqual(detail['maskCounts'], {'tp': 0, 'fp': 1, 'fn': 1})
            self.assertEqual(detail['boxOutcome'], 'correct')
            self.assertEqual(detail['maskOutcome'], 'incorrect')
            # Second image has only an iscrowd=1 annotation and 0 predictions -> correct.
            second_call = writer.add.call_args_list[1]
            self.assertEqual(second_call.args[1], 'correct')
            self.assertEqual(second_call.kwargs['fp'], 0)
            self.assertEqual(second_call.kwargs['fn'], 0)

    def test_evaluation_images_endpoint_supports_box_mask_filters_and_legacy_records(self):
        import evaluation_api

        with tempfile.TemporaryDirectory() as temporary:
            runs = Path(temporary) / 'runs'
            eval_dir = runs / 'run-1' / 'evaluations' / 'eval-1'
            eval_dir.mkdir(parents=True)
            records = [
                {'counts': {'tp': 0, 'fp': 1, 'fn': 1}, 'boxCounts': {'tp': 1, 'fp': 0, 'fn': 0},
                 'maskCounts': {'tp': 0, 'fp': 1, 'fn': 1}, 'boxOutcome': 'correct', 'maskOutcome': 'incorrect'},
                {'counts': {'tp': 1, 'fp': 0, 'fn': 0}},  # legacy without boxCounts/maskCounts
            ]
            offsets = []
            with (eval_dir / 'images.jsonl').open('wb') as stream:
                for rec in records:
                    off = stream.tell()
                    data = (json.dumps(rec) + '\n').encode('utf-8')
                    stream.write(data)
                    offsets.append((off, len(data)))
            db_rows = [
                {'ordinal': 0, 'filename': 'a.png', 'outcome': 'incorrect', 'score': None, 'fp_count': 1, 'fn_count': 1,
                 'record_offset': offsets[0][0], 'record_length': offsets[0][1]},
                {'ordinal': 1, 'filename': 'legacy.png', 'outcome': 'correct', 'score': None, 'fp_count': 0, 'fn_count': 0,
                 'record_offset': offsets[1][0], 'record_length': offsets[1][1]},
            ]
            eval_row = {'id': 'eval-1', 'status': 'completed', 'result_path': str(eval_dir / 'report.json')}

            def fake_execute(sql, args=()):
                res = MagicMock()
                if 'count(*)' in sql:
                    res.fetchone.return_value = {'count': len(db_rows)}
                elif "outcome='incorrect'" in sql:
                    res.fetchall.return_value = [r for r in db_rows if r['outcome'] == 'incorrect']
                else:
                    res.fetchall.return_value = db_rows
                return res

            conn = MagicMock()
            conn.__enter__.return_value.execute.side_effect = fake_execute
            with patch.object(evaluation_api, 'RUNS_DIR', runs), \
                 patch.object(evaluation_api, 'owner', return_value={'id': 'alice'}), \
                 patch.object(evaluation_api, '_evaluation', return_value=eval_row), \
                 patch.object(evaluation_api.registry, '_connect', return_value=conn):
                all_res = evaluation_api.evaluation_images('eval-1', MagicMock(), outcome='all', offset=0, limit=48)
                mask_res = evaluation_api.evaluation_images('eval-1', MagicMock(), outcome='mask_incorrect', offset=0, limit=48)
                box_res = evaluation_api.evaluation_images('eval-1', MagicMock(), outcome='box_incorrect', offset=0, limit=48)

            self.assertEqual(all_res['images'][0]['maskOutcome'], 'incorrect')
            self.assertNotIn('maskCounts', all_res['images'][1])
            self.assertEqual([item['ordinal'] for item in mask_res['images']], [0])
            self.assertEqual(mask_res['total'], 1)
            self.assertEqual(box_res['images'], [])
            self.assertEqual(box_res['total'], 0)


if __name__ == '__main__':
    unittest.main()
