"""Input equivalence and bounded prefetch contracts; no accelerator required."""
import json
import random
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from tasks.e2e.common.fourcam import CAMERAS, FourCameraData, image_geometry
from tasks.e2e.common.numerics import difference, digest, tensor_snapshot
from tasks.e2e.common.performance import compare, numerical_gate
from tasks.e2e.common.pipeline import prepare_images, training_batches
from tasks.e2e.gaussianad.sparse_numerics import coalesce_sum


class FakeData(FourCameraData):
    def __init__(self):
        self.reads = []

    def neighbor(self, index, offset):
        return index + offset if index + offset >= 0 else None

    def images(self, index):
        self.reads.append((index, threading.get_ident()))
        return torch.full((4, 3, 2, 2), float(index))


class PipelineTests(unittest.TestCase):
    def test_image_refactor_is_bitwise_equal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'image.png'
            pixels = np.random.default_rng(43).integers(0, 256, (704, 1280, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(path)
            data = FourCameraData.__new__(FourCameraData)
            data.image_protocol = 'gt_virtual_fourcam_v1'
            data.rows = [dict(cams={name: dict(data_path=str(path)) for name in CAMERAS})]
            resized, crop, _ = image_geometry()
            pixels = np.array(Image.open(path).convert('RGB').resize(
                resized, Image.Resampling.BILINEAR).crop(crop), dtype=np.float32)
            expected = torch.from_numpy(((pixels-[123.675, 116.28, 103.53]) /
                                         [58.395, 57.12, 57.375]).astype(np.float32).transpose(2, 0, 1))
            self.assertTrue(torch.equal(data.images(0), torch.stack([expected]*4)))

    def test_original_order_and_main_thread_device_work(self):
        main = threading.get_ident()
        adapter = SimpleNamespace(TRAIN_FRAME_OFFSETS=(-1, 0, 1))

        def inputs(data, index, device):
            self.assertEqual(threading.get_ident(), main)
            return index, [data.images(i) for i in (max(0, index-1), index, index+1)]

        adapter.train_inputs = inputs
        source = FakeData()
        random_before, numpy_before, torch_before = random.getstate(), np.random.get_state(), torch.get_rng_state()
        with training_batches(adapter, source, [3, 0, 4], 'cpu', prefetch=2) as batches:
            actual = list(batches)
        with training_batches(adapter, FakeData(), [3, 0, 4], 'cpu') as batches:
            expected = list(batches)
        self.assertEqual([x[0] for x in actual], [3, 0, 4])
        for a, b in zip(actual, expected):
            for x, y in zip(a[1], b[1]):
                self.assertTrue(torch.equal(x, y))
        self.assertTrue(all(t != main for _, t in source.reads))
        self.assertEqual(random.getstate(), random_before)
        np.testing.assert_array_equal(np.random.get_state()[1], numpy_before[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_before))

    def test_history_does_not_add_future_and_copies_are_isolated(self):
        source = FakeData()
        prepared = prepare_images(source, 1, (-3, -2, -1, 0))
        self.assertEqual([i for i, _ in source.reads], [0, 1])
        prepared.images(0).add_(100)
        self.assertEqual(float(prepared.images(0).sum()), 0)

    def test_worker_exception_propagates(self):
        source = FakeData()
        def fail(index):
            raise OSError('image unavailable')
        source.images = fail
        adapter = SimpleNamespace(TRAIN_FRAME_OFFSETS=(0,), train_inputs=lambda *a: None)
        with self.assertRaisesRegex(OSError, 'image unavailable'):
            with training_batches(adapter, source, [1], 'cpu', prefetch=1) as batches:
                next(batches)

    def test_invalid_prefetch_rejected(self):
        with self.assertRaises(ValueError):
            with training_batches(None, None, [], 'cpu', prefetch=10):
                pass


class PerformanceTests(unittest.TestCase):
    def fixture(self, root):
        for mode, seconds in [('baseline', 2.), ('prefetch_bucket_view', 1.)]:
            path = root/mode
            path.mkdir()
            (path/'summary.json').write_text(json.dumps(dict(status='complete', world_size=8,
                measured_updates=6, seconds_per_update=seconds, samples_per_second=8/seconds,
                peak_allocated_gib=2.)))
            for rank in range(8):
                (path/f'rank_{rank}.json').write_text(json.dumps(dict(
                    input_sha256=['a'], runtime_sha256='b', infos_sha256='c', measured_updates=6,
                    warmup=2, global_batch=8, gt_virtual_ratio='4:4', world_size=8, rank=rank,
                    precision='FP32', records=[dict(step=1, token='a', lr=[1e-4],
                    losses={'loss_plan': 2.}, gradient_norm=1.)])))

    def test_compare_and_wrong_direction_speed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            result = compare(root)
            self.assertEqual(result['speedup'], 2.)
            self.assertEqual(result['time_reduction_pct'], 50.)
            self.assertTrue(result['recommend_for_longer_trial'])

    def test_numerical_difference_does_not_get_auto_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            path = root/'prefetch_bucket_view/rank_0.json'
            data = json.loads(path.read_text())
            data['records'][0]['losses']['loss_plan'] = 3.
            path.write_text(json.dumps(data))
            result = compare(root)
            self.assertFalse(result['numerical_comparison_passed'])
            self.assertFalse(result['recommend_for_longer_trial'])

    def test_prefetch_mode_requires_matching_qualification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            (root/'prefetch_bucket_view').rename(root/'prefetch')
            self.assertTrue(compare(root, 'prefetch')['recommend_for_longer_trial'])
            path = root/'prefetch/rank_0.json'
            receipt = json.loads(path.read_text())
            receipt['numerical_parent_sha256'] = 'different'
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, 'qualification differs'):
                compare(root, 'prefetch')

    def test_changed_sampler_is_not_a_valid_speed_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            path = root/'prefetch_bucket_view/rank_7.json'
            data = json.loads(path.read_text())
            data['records'][0]['token'] = 'different'
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'sequence differs'):
                compare(root)


class NumericalProbeTests(unittest.TestCase):
    def test_ordered_voxel_sum_preserves_formula_and_gradients(self):
        features = torch.randn(13, 4, generator=torch.Generator().manual_seed(43), requires_grad=True)
        inverse = torch.tensor([0, 2, 1, 3, 0, 2, 2, 1, 0, 3, 3, 0, 3])
        actual = coalesce_sum(features, inverse, 5, ordered=True)
        expected = coalesce_sum(features, inverse, 5, ordered=False)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        a = torch.autograd.grad(actual.square().sum(), features)[0]
        b = torch.autograd.grad(expected.square().sum(), features)[0]
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
        self.assertTrue(torch.equal(actual, coalesce_sum(features, inverse, 5, ordered=True)))

    def test_stage_snapshot_has_no_graph_or_alias(self):
        value = torch.tensor([2.], requires_grad=True)
        copy = tensor_snapshot(dict(feature=[value*3]))
        self.assertFalse(copy['output.feature.0'].requires_grad)
        self.assertEqual(float(copy['output.feature.0'][0]), 6.)

    def test_gate_rejects_unstable_baseline_despite_matching_prefetch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in range(8):
                baseline = [dict(step=step, input_sha256='input', rng_sha256='rng',
                                 loss=1., gradient_norm=1.) for step in (1, 2)]
                matched = [dict(row, losses_comparison=dict(passed=True),
                                gradients=dict(passed=True), parameters=dict(passed=True))
                           for row in baseline]
                receipt = dict(status='complete', rank=rank, initial_model_sha256='model',
                               initial_buffers_sha256='buffers', runtime_sha256='runtime',
                               bucket_view=False, deterministic_conv=False,
                               trials=dict(baseline=baseline, baseline_replay=matched, prefetch=matched))
                (root/f'rank_{rank}.json').write_text(json.dumps(receipt))
            self.assertTrue(numerical_gate(root)['passed'])
            path = root/'rank_0.json'
            receipt = json.loads(path.read_text())
            receipt['trials']['baseline_replay'][0]['parameters']['passed'] = False
            path.write_text(json.dumps(receipt))
            self.assertFalse(numerical_gate(root)['enable_optimization'])
            for setting in ('ordered_sparse', 'ordered_conv_bias', 'sparse_reference_baseline',
                            'sparse_host_plan_baseline'):
                receipt[setting] = True
                path.write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError, 'Numerical contract differs'):
                    numerical_gate(root)
                del receipt[setting]

    def test_full_input_digest_includes_targets_and_rng(self):
        sample = dict(img=torch.ones(2, 3), targets=np.array([1, 2]), rng=torch.arange(4))
        clone = dict(img=sample['img'].clone(), targets=sample['targets'].copy(),
                     rng=sample['rng'].clone())
        self.assertEqual(digest(sample), digest(clone))
        clone['targets'][0] = 3
        self.assertNotEqual(digest(sample), digest(clone))
        clone['targets'][0] = 1
        clone['rng'][0] = 9
        self.assertNotEqual(digest(sample), digest(clone))

    def test_parameter_drift_rejected_even_when_loss_matches(self):
        baseline = dict(weight=torch.tensor([0.0, 1.0]))
        actual = dict(weight=torch.tensor([0.0002, 1.0]))
        result = difference(actual, baseline)
        self.assertFalse(result['passed'])
        self.assertEqual(result['failed_names'], ['weight'])

    def test_probe_keeps_existing_tolerance(self):
        baseline = dict(weight=torch.tensor([0.0, 1.0]))
        self.assertTrue(difference(dict(weight=torch.tensor([1e-6, 1.00001])), baseline)['passed'])
        self.assertFalse(difference(dict(weight=torch.tensor([0.0, 1.001])), baseline)['passed'])

    def test_probe_rejects_changed_tensor_contract(self):
        with self.assertRaisesRegex(ValueError, 'names changed'):
            difference(dict(a=torch.zeros(1)), dict(b=torch.zeros(1)))
        with self.assertRaisesRegex(ValueError, 'contract changed'):
            difference(dict(a=torch.zeros(1)), dict(a=torch.zeros(2)))
        with self.assertRaisesRegex(FloatingPointError, 'Nonfinite'):
            difference(dict(a=torch.tensor([float('inf')])), dict(a=torch.tensor([float('inf')])))


if __name__ == '__main__':
    unittest.main()
