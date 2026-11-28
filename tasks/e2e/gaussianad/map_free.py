"""Explicit map-free GaussianAD transformations for a NEW runtime only."""
import ast


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f'Pinned GaussianAD source changed: {before[:70]!r}')
    return text.replace(before, after, 1)


def transform_planner(text):
    text = replace_once(text, 'ego_fut_dec_in_dim = self.embed_dims * 3',
                        'ego_fut_dec_in_dim = self.embed_dims * 2')
    start = text.index('        self.map_fus_mlp =')
    end = text.index('        self.gaussian_fus_mlp =', start)
    text = text[:start] + text[end:]
    start = text.index('    def prepare_map_query(')
    end = text.index('    def forward(', start)
    text = text[:start] + text[end:]
    text = replace_once(text, '        map_query = self.prepare_map_query(results)\n', '')
    start = text.index('        # ego <-> map interaction')
    end = text.index('        # ego <-> gaussian interaction', start)
    text = text[:start] + text[end:]
    text = replace_once(text, '            query=ego_map_query,', '            query=ego_agent_query,')
    text = replace_once(text, '                ego_map_query.permute(1, 0, 2),\n', '')
    # A random detector can return no boxes. All-masked attention produces NaNs;
    # an explicit zero context represents no detected agents, not fabricated GT.
    text = replace_once(text, '        return pred.unsqueeze(0), pad_mask.unsqueeze(0)',
                        '        if pad_mask.all():\n            pad_mask[0] = False\n'
                        '        return pred.unsqueeze(0), pad_mask.unsqueeze(0)')
    ast.parse(text)
    return text


def transform_loss(text):
    for line in (
        '        self.plan_bound_loss = PlanMapBoundLoss(loss_weight=1.0, dis_thresh=1.0)\n',
        '        self.plan_dir_loss = PlanMapDirectionLoss(loss_weight=0.5)\n',
        "        map_all_cls_scores = inputs['all_cls_scores'].squeeze(0)\n",
        "        map_all_pts_preds = inputs['all_pts_preds'].squeeze(0)\n",
    ):
        text = replace_once(text, line, '')
    start = text.index('        loss_plan_bound = self.plan_bound_loss(')
    end = text.index('    def forward(self, inputs):', start)
    text = text[:start] + '        return loss_plan_l1\n\n' + text[end:]
    # Remove unused map-loss classes as well; missing-map training must not depend
    # on map-specific kernels or imports.
    text = text[:text.index('class PlanMapBoundLoss(')]
    ast.parse(text)
    return text


def configure(cfg):
    model = cfg.model
    model.pop('map_decoder', None)
    model.planner_head.ego_map_decoder = None
    cfg.loss.loss_cfgs = [item for item in cfg.loss.loss_cfgs if item['type'] != 'MapLoss']
    expected = {'OccupancyLoss', 'OccupancyFlowLoss', 'DetectionLoss', 'PlanLoss'}
    if {item['type'] for item in cfg.loss.loss_cfgs} != expected:
        raise ValueError('Map-free must retain all non-map native objectives')
    for key in ('all_cls_scores', 'all_bbox_preds', 'all_pts_preds'):
        cfg.loss_input_convertion.pop(key, None)
    return cfg


def transform_temporal(text):
    return replace_once(text, 'batch_indices[:, 1] == batch_indices[:, 1].max()',
                        'batch_indices[:, 1] == 0')


def transform_head(text):
    text = replace_once(text, "kwargs['ego_fut_preds'].cumsum(dim=1)",
                        "kwargs['ego_fut_preds'].cumsum(dim=2)")
    text = replace_once(text, '((lidar - self.pc_min) / self.grid_size).to(torch.int)',
                        'torch.floor((lidar - self.pc_min) / self.grid_size).to(torch.int)')
    text = replace_once(text, 'torch.nonzero(mask).squeeze()', 'torch.nonzero(mask).flatten()')
    text = replace_once(text, '                mean_single = means\n',
                        '                mean_single = torch.cat([means, self.empty_mean], dim=1)\n')
    return text


def transform_lovasz(text):
    # Keep the native free-space ignore policy, additionally ignoring unobserved cells.
    return text.replace('valid = (labels != ignore)', 'valid = (labels != ignore) & (labels != 255)')


def transform_sparse(text):
    # Sparse voxels must have unique coordinates. Sum duplicate contributions,
    # then gather convolution outputs back to each original Gaussian anchor.
    text = 'from sparse_features import anchor_features\nfrom sparse_numerics import coalesce_sum\n' + text
    text = replace_once(text, '        x = spconv.SparseConvTensor(\n            instance_feature.flatten(0, 1), # bg, c\n            indices=batched_indices, # bg, 4',
                        '        indices_unique, inverse = torch.unique(batched_indices, dim=0, return_inverse=True)\n'
                        '        features = coalesce_sum(instance_feature.flatten(0, 1), inverse, len(indices_unique))\n'
                        '        x = spconv.SparseConvTensor(\n            features,\n            indices=indices_unique,')
    text = replace_once(text, 'output = x.features.unflatten(0, (bs, g))',
                        'output = anchor_features(x.features, x.indices, batched_indices, self.spatial_shape).unflatten(0, (bs, g))')
    text = replace_once(text, '        x = spconv.SparseConvTensor(\n            instance_feature, # n, c\n            indices=indices, # n, 5',
                        '        indices_unique, inverse = torch.unique(indices, dim=0, return_inverse=True)\n'
                        '        features = coalesce_sum(instance_feature, inverse, len(indices_unique))\n'
                        '        x = spconv.SparseConvTensor(\n            features,\n            indices=indices_unique,')
    return replace_once(text, 'self.output_proj(x.features)',
                        'self.output_proj(anchor_features(x.features, x.indices, indices, self.spatial_shape))')


def transform_spconv_version(text):
    return replace_once(text, 'if float(spconv.__version__[2:]) >= 2.2:',
                        'from packaging.version import Version\nif Version(spconv.__version__) >= Version("2.2"):')


def transform_bev_coalesce(text):
    text = 'from sparse_numerics import coalesce_sum\n' + text
    return replace_once(text,
                        '        features_unique = features_cat.new_zeros((indices_unique.shape[0], features_cat.shape[1]))\n'
                        '        features_unique.index_add_(0, _inv, features_cat)',
                        '        features_unique = coalesce_sum(features_cat, _inv, indices_unique.shape[0])')


def transform_shared_memory(text):
    text = replace_once(text, 'import SharedArray\n', '')
    return replace_once(text, '    x = SharedArray.create(', '    import SharedArray\n    x = SharedArray.create(')


def transform_detection_targets(text):
    text = replace_once(text, '    def forward(self, data_dict):\n',
                        '    def forward(self, data_dict):\n        self.forward_ret_dict = {}\n')
    before = "        # if self.training:\n        target_dict = self.assign_targets(\n            data_dict['gt_boxes'], num_voxels, spatial_indices, spatial_shape\n        )\n        self.forward_ret_dict['target_dicts'] = target_dict"
    after = "        if self.training:\n            target_dict = self.assign_targets(\n                data_dict['gt_boxes'], num_voxels, spatial_indices, spatial_shape\n            )\n            self.forward_ret_dict['target_dicts'] = target_dict"
    return replace_once(text, before, after)


def transform_voxelization(text):
    return 'from compat import voxelize\n' + replace_once(text, 'cur_module(res)', 'voxelize(cur_module, res)')
