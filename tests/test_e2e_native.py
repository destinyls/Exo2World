"""CPU contracts for the five new adapters; not accelerator qualification."""
import ast
import importlib.util
import unittest
from pathlib import Path

import numpy as np

from tasks.e2e.common.fourcam import agent_future, ego_motion_bus, image_geometry, scene_partitions
from tasks.e2e.common.qualify import stages
from tasks.e2e.gaussianad.targets import flow_transform, resample

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    path = ROOT / 'tasks/e2e' / name / 'map_free.py'
    spec = importlib.util.spec_from_file_location(name + '_map_free', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GeometryTests(unittest.TestCase):
    def test_qualification_is_bounded_and_has_no_test_selection(self):
        planned = stages(Path('/qualification'), 'gt_virtual')
        self.assertEqual([name for name, _ in planned], ['train', 'resume', 'val'])
        self.assertEqual(planned[0][1], ['--mode', 'train', '--stop', '2'])
        self.assertIn('/qualification/gt_virtual/train/full_iter_000002', planned[1][1])
        self.assertIn('/qualification/gt_virtual/resume/full_iter_000004', planned[2][1])

    def test_vehicle_heading_is_not_rotated_with_lidar_axes(self):
        previous = dict(ego2global_rotation=[1., 0., 0., 0.], ego2global_translation=[0., 0., 0.])
        current = dict(previous, ego2global_translation=[2., 0., 0.],
                       lidar2ego_rotation=[2**-.5, 0., 0., -2**-.5], lidar2ego_translation=[1., 0., 2.])
        bus = ego_motion_bus(current, previous)
        np.testing.assert_allclose(bus[:3], [2., 0., 0.])
        self.assertEqual(bus[-2], 0.)
        self.assertEqual(bus[-1], 0.)
        # Native BEV shift: forward world +X becomes model/BEV +Y.
        heading_delta = bus[-2] - np.arctan2(bus[1], bus[0])
        np.testing.assert_allclose([np.sin(heading_delta), np.cos(heading_delta)], [0., 1.], atol=1e-6)
        np.testing.assert_array_equal(ego_motion_bus(current)[:3], [0., 0., 0.])

    def test_crop_and_intrinsics_share_affine(self):
        resized, crop, affine = image_geometry()
        self.assertEqual(resized, (704, 387))
        self.assertEqual(crop, (0, 131, 704, 387))
        point = np.array([600., 350., 10., 1.])
        actual = affine @ point
        np.testing.assert_allclose(actual[:2] / actual[2], [.55 * 60, .55 * 35 - 131])

    def test_scene_atomic_coverage_no_padding(self):
        rows = [dict(scene_token=f's{i // 3}', timestamp=(i % 3) * 500000) for i in range(17)]
        parts = scene_partitions(rows, 8)
        self.assertEqual(sorted(sum(parts, [])), list(range(17)))
        owners = {}
        for rank, indices in enumerate(parts):
            for index in indices:
                scene = rows[index]['scene_token']
                self.assertEqual(owners.setdefault(scene, rank), rank)

    def test_agent_horizon_does_not_duplicate_objects(self):
        traj = np.arange(48).reshape(2, 12, 2)
        row = dict(gt_agent_fut_trajs=traj, gt_agent_fut_masks=np.ones((2, 12)))
        actual = agent_future(row, np.array([True, True]))
        self.assertEqual(actual.shape, (2, 18))
        np.testing.assert_array_equal(actual[:, :12], traj[:, :6].reshape(2, 12))

    def test_empty_agent_frame_is_valid(self):
        row = dict(gt_agent_fut_trajs=np.zeros((0, 12, 2)), gt_agent_fut_masks=np.zeros((0, 12)))
        self.assertEqual(agent_future(row, np.zeros(0, dtype=bool)).shape, (0, 18))

    def test_wrong_horizon_rejected(self):
        row = dict(gt_agent_fut_trajs=np.zeros((1, 6, 2)), gt_agent_fut_masks=np.zeros((1, 6)))
        with self.assertRaises(ValueError):
            agent_future(row, np.array([True]))


class ForkTests(unittest.TestCase):
    def test_gaussian_print_log_compat_keeps_existing_logger(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from tasks.e2e.gaussianad.compat import enable_mmcv_logging
        legacy = object()
        utils = SimpleNamespace(print_log=legacy)
        with patch('tasks.e2e.gaussianad.compat.importlib.import_module', return_value=utils) as load:
            enable_mmcv_logging()
        self.assertIs(utils.print_log, legacy)
        load.assert_called_once_with('mmcv.utils')

    def test_gaussian_print_log_compat_uses_real_mmengine_logger(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from tasks.e2e.gaussianad.compat import enable_mmcv_logging
        logger = object()
        utils = SimpleNamespace()
        modules = {'mmcv.utils': utils, 'mmengine.logging': SimpleNamespace(print_log=logger)}
        with patch('tasks.e2e.gaussianad.compat.importlib.import_module', side_effect=modules.__getitem__):
            enable_mmcv_logging()
        self.assertIs(utils.print_log, logger)

    @unittest.skipUnless((ROOT / 'tasks/e2e/gaussianad/upstream').is_dir(), 'Acquire separately licensed GaussianAD source to test upstream transformations')
    def test_gaussian_native_corrections_are_scoped(self):
        patch = load('gaussianad')
        root = ROOT / 'tasks/e2e/gaussianad/upstream'
        for name, operation in (
            ('model/head/gaussian_head.py', patch.transform_head),
            ('model/encoder/temporal_encoder/gaussian_temporal_encoder.py', patch.transform_temporal),
            ('model/encoder/gaussian_encoder/spconv3d_module.py', patch.transform_sparse),
            ('loss/utils/lovasz_softmax.py', patch.transform_lovasz),
            ('model/dense_heads/voxelnext_head.py', patch.transform_detection_targets),
            ('model/detectors/voxelnext.py', patch.transform_voxelization),
        ):
            original = (root / name).read_text()
            transformed = operation(original)
            ast.parse(transformed)
            self.assertNotEqual(transformed, original)
            self.assertEqual(original, (root / name).read_text())
        head = patch.transform_head((root / 'model/head/gaussian_head.py').read_text())
        self.assertIn('cumsum(dim=2)', head)
        self.assertIn('torch.nonzero(mask).flatten()', head)

    def test_gaussian_checkpoint_keeps_shared_parameter_gradients(self):
        import torch

        from tasks.e2e.gaussianad.compat import non_reentrant_checkpoint
        layer = torch.nn.Linear(3, 2)
        x = torch.randn(2, 3)
        direct = layer(x).square().sum() + layer(x + 1).square().sum()
        expected = torch.autograd.grad(direct, tuple(layer.parameters()))
        actual_loss = (non_reentrant_checkpoint(layer, x).square().sum()
                       + non_reentrant_checkpoint(layer, x + 1).square().sum())
        actual = torch.autograd.grad(actual_loss, tuple(layer.parameters()))
        for first, second in zip(expected, actual):
            torch.testing.assert_close(first, second)

    @unittest.skipUnless((ROOT / 'tasks/e2e/gaussianad/upstream').is_dir(), 'Acquire separately licensed GaussianAD source to test upstream transformations')
    def test_gaussian_map_free_has_no_map_attention(self):
        patch = load('gaussianad')
        path = ROOT / 'tasks/e2e/gaussianad/upstream/model/planner/planner.py'
        original = path.read_text()
        result = patch.transform_planner(original)
        ast.parse(result)
        self.assertNotIn('prepare_map_query', result)
        self.assertNotIn('query=ego_map_query', result)
        self.assertIn('ego_fut_dec_in_dim = self.embed_dims * 2', result)
        self.assertIn('self.ego_agent_decoder(', result)
        self.assertIn('self.ego_gaussian_decoder(', result)
        self.assertEqual(original, path.read_text())

    @unittest.skipUnless((ROOT / 'tasks/e2e/gaussianad/upstream').is_dir(), 'Acquire separately licensed GaussianAD source to test upstream transformations')
    def test_gaussian_planning_mask_retained_without_map_loss(self):
        patch = load('gaussianad')
        path = ROOT / 'tasks/e2e/gaussianad/upstream/loss/plan_loss.py'
        result = patch.transform_loss(path.read_text())
        ast.parse(result)
        self.assertIn('ego_fut_masks[:, None, :, None]', result)
        self.assertNotIn('map_all_', result)
        self.assertNotIn('PlanMapBoundLoss', result)
        self.assertIn('return loss_plan_l1', result)

    def test_genad_keeps_detection_and_generative_architecture(self):
        patch = load('genad')
        path = ROOT / 'tasks/e2e/genad/upstream/projects/mmdet3d_plugin/GenAD'
        head = patch.transform_head((path / 'GenAD_head.py').read_text())
        transformer = patch.transform_transformer((path / 'GenAD_transformer.py').read_text())
        ast.parse(head)
        ast.parse(transformer)
        self.assertIn('gt_labels_3d[bz].clone()', head)
        self.assertIn('loss_vae_gen', head)
        self.assertNotIn('for lvl in range(map_hs.shape[0])', head)
        self.assertNotIn('self.map_decoder(', transformer)
        self.assertIn("rotation_angle = float(", transformer)

    def test_changed_sources_fail_closed(self):
        for name, operation in [('genad', 'transform_head'), ('gaussianad', 'transform_planner')]:
            with self.assertRaises(ValueError):
                getattr(load(name), operation)('unexpected revision')

    def test_genad_future_masks_allow_zero_objects(self):
        from types import SimpleNamespace

        import torch

        patch = load('genad')
        path = ROOT / 'tasks/e2e/genad/upstream/projects/mmdet3d_plugin/GenAD/GenAD_head.py'
        tree = ast.parse(patch.transform_head(path.read_text()))
        method = next(n for n in ast.walk(tree)
                      if isinstance(n, ast.FunctionDef) and n.name == '_get_target_single')
        statement = next(n for n in method.body if isinstance(n, ast.Assign)
                         and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'gt_fut_masks'
                         and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
                         and n.value.func.attr == 'view')
        expression = compile(ast.Expression(statement.value), str(path), 'eval')
        for count in (0, 1, 7):
            masks = torch.arange(count * 6, dtype=torch.float32).reshape(count, 6).requires_grad_()
            result = eval(expression, {'gt_fut_masks': masks, 'num_gt_bbox': count,
                                       'self': SimpleNamespace(fut_ts=6)})
            expected = masks.unsqueeze(-1).repeat(1, 1, 2).flatten(1)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            self.assertEqual(result.shape, (count, 12))
            result.sum().backward()
            torch.testing.assert_close(masks.grad, torch.full_like(masks, 2))

    def test_genad_targets_preserve_empty_background_and_nonempty_targets(self):
        from types import SimpleNamespace

        import torch

        path = ROOT / 'tasks/e2e/genad/upstream/projects/mmdet3d_plugin/GenAD/GenAD_head.py'
        original = path.read_text()

        def target_function(text):
            method = next(n for n in ast.walk(ast.parse(text))
                          if isinstance(n, ast.FunctionDef) and n.name == '_get_target_single')
            namespace = {'torch': torch}
            exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
            return namespace[method.name]

        before = target_function(original)
        after = target_function(load('genad').transform_head(original))
        for count in (0, 1, 3):
            boxes = torch.arange(count * 9, dtype=torch.float32).reshape(count, 9)
            pos = torch.arange(count)
            sample = SimpleNamespace(pos_inds=pos, neg_inds=torch.arange(count, 4),
                pos_assigned_gt_inds=pos, pos_gt_bboxes=boxes if count else torch.empty(0, 4))
            head = SimpleNamespace(fut_ts=6, valid_fut_ts=6, num_classes=10,
                assigner=SimpleNamespace(assign=lambda *args: None),
                sampler=SimpleNamespace(sample=lambda *args: sample))
            args = (head, torch.zeros(4, 10), torch.zeros(4, 10), torch.zeros(count, dtype=torch.long),
                    boxes, torch.ones(count, 18))
            actual = after(*args)
            if count:
                for a, b in zip(actual, before(*args)):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
            else:
                self.assertEqual(actual[2].shape, (4, 9))
                self.assertTrue(torch.all(actual[0] == 10))
                self.assertTrue(torch.all(actual[1] == 1))
                for target in actual[2:7]:
                    self.assertEqual(torch.count_nonzero(target).item(), 0)


class OccupancyGeometryTests(unittest.TestCase):
    def test_flow_grid_retains_current_axes_under_future_yaw(self):
        from tasks.e2e.common.fourcam import pose
        from tasks.e2e.gaussianad.targets import calibration
        anchor = dict(lidar2ego_rotation=[1., 0., 0., 0.], lidar2ego_translation=[0., 0., 1.],
                      ego2global_rotation=[1., 0., 0., 0.], ego2global_translation=[0., 0., 0.])
        future = dict(anchor, ego2global_rotation=[2**-.5, 0., 0., 2**-.5],
                      ego2global_translation=[3., 2., 0.])
        matrix = flow_transform(anchor, future, [3., 2.])
        future_ego_world = pose(future) @ np.linalg.inv(calibration(future))
        actual = future_ego_world @ matrix
        expected = pose(anchor)
        expected[:2, 3] += [3., 2.]
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_identity_matches_aligned_native_block_reduction(self):
        from tasks.occupancy_prediction.common.grid import GridSpec, aggregate_native
        semantics = np.full((10, 10, 10), 17, dtype=np.uint8)
        semantics[1, 1, 1] = 4
        semantics[7, 7, 7] = 0
        expected = aggregate_native(semantics, GridSpec((0., 0., 0.), (2, 2, 2), .5), origin=(0., 0., 0.))
        expected[expected == 0] = 17
        actual = resample(semantics, np.eye(4), origin=(0., 0., 0.), lower=(0., 0., 0.), shape=(2, 2, 2))
        np.testing.assert_array_equal(actual, expected)

    def test_canonical_y_uses_native_forward_x(self):
        semantics = np.full((10, 10, 10), 17, dtype=np.uint8)
        semantics[:5] = 4
        matrix = np.eye(4)
        matrix[:3, :3] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
        actual = resample(semantics, matrix, origin=(-.5, -.5, -.5), lower=(-.5, -.5, -.5), shape=(2, 2, 2))
        np.testing.assert_array_equal(actual[:, 0], 4)
        np.testing.assert_array_equal(actual[:, 1], 17)

    def test_full_sensor_translation_not_only_axis_rotation(self):
        semantics = np.full((10, 10, 10), 17, dtype=np.uint8)
        semantics[5:] = 4
        matrix = np.eye(4)
        matrix[0, 3] = .5
        actual = resample(semantics, matrix, origin=(0., 0., 0.), lower=(0., 0., 0.), shape=(1, 1, 1))
        np.testing.assert_array_equal(actual, 4)
        matrix[0, 3] = 2.
        outside = resample(semantics, matrix, origin=(0., 0., 0.), lower=(0., 0., 0.), shape=(1, 1, 1))
        np.testing.assert_array_equal(outside, 255)


if __name__ == '__main__':
    unittest.main()
