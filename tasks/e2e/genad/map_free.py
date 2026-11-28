"""Explicit GenAD map-free fork; native detection, motion and CVAE retained.

Applied only while building a NEW runtime. No empty map labels, zero map losses,
or mutation of the pinned upstream checkout is used to simulate map supervision.
"""
import ast


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"GenAD source changed near {before[:80]!r}")
    return text.replace(before, after, 1)


def cut(text, start, end, replacement=""):
    first = text.index(start)
    last = text.index(end, first)
    return text[:first] + replacement + text[last:]


def transform_head(text):
    text = cut(text, "        if self.map_query_embed_type == 'all_pts':\n            map_query_embeds",
               "        bev_queries =", "        map_query_embeds = None\n\n")
    text = cut(text, "        map_hs = map_hs.permute", "        for lvl in range(hs.shape[0]):")
    text = cut(text, "        for lvl in range(map_hs.shape[0]):", "        # motion prediction")
    text = cut(text, "        map_outputs_classes = torch.stack", "        outputs_classes = torch.stack",
               "        map_outputs_classes = map_outputs_coords = map_outputs_pts_coords = None\n\n")
    # Native future-label conversion must not relabel the detection targets in place.
    text = replace_once(text, "            gt_label = gt_labels_3d[bz]", "            gt_label = gt_labels_3d[bz].clone()")
    # Empty-object frames still supervise background classification and ego planning.
    text = replace_once(text, ".view(num_gt_bbox, -1)  # [num_gt_bbox, fut_ts*2]",
                        ".view(num_gt_bbox, self.fut_ts * 2)  # [num_gt_bbox, fut_ts*2]")
    text = replace_once(text, "        bbox_targets[pos_inds] = sampling_result.pos_gt_bboxes\n\n        return (",
                        "        if pos_inds.numel():\n"
                        "            bbox_targets[pos_inds] = sampling_result.pos_gt_bboxes\n\n        return (")
    text = replace_once(text, "            if len(gt_fut_trajs_list) != 0 & len(gt_fut_trajs_list) < agent_dim:",
                        "            if len(gt_fut_trajs_list) > agent_dim:\n"
                        "                raise ValueError('Too many agents for native GenAD future encoder')\n"
                        "            if 0 < len(gt_fut_trajs_list) <= agent_dim:")
    ast.parse(text)
    return text


def transform_transformer(text):
    text = replace_once(text, "rotation_angle = kwargs['img_metas'][i]['can_bus'][-1]",
                        "rotation_angle = float(kwargs['img_metas'][i]['can_bus'][-1])")
    text = cut(text, "        map_query_pos, map_query = torch.split", "        query = query.permute")
    text = replace_once(text, "        map_query = map_query.permute(1, 0, 2)\n        map_query_pos = map_query_pos.permute(1, 0, 2)\n", "")
    start = text.index("        if self.map_decoder is not None:", text.index("    def forward(", text.index("class GenAD")))
    end = text.index("        return (", start)
    text = text[:start] + "        map_inter_states = map_init_reference_out = map_inter_references_out = None\n\n" + text[end:]
    ast.parse(text)
    return text


def install_loss(head):
    import types

    import torch
    from mmdet.core import multi_apply

    def loss(self, boxes, labels, map_boxes, map_labels, predictions, future, masks, command, attributes,
             gt_bboxes_ignore=None, **kwargs):
        if map_boxes is not None or map_labels is not None or self.motion_map_decoder is not None:
            raise ValueError("This runtime is explicitly map-free")
        p = predictions
        count = len(p['all_cls_scores'])
        targets = [torch.cat((b.gravity_center, b.tensor[:, 3:]), -1).to(labels[0].device) for b in boxes]
        cls, box, motion, motion_cls = multi_apply(self.loss_single,
            p['all_cls_scores'], p['all_bbox_preds'], p['all_traj_preds'], p['all_traj_cls_scores'],
            [targets] * count, [labels] * count, [attributes] * count, [gt_bboxes_ignore] * count)
        result = dict(loss_cls=cls[-1], loss_bbox=box[-1], loss_traj=motion[-1], loss_traj_cls=motion_cls[-1])
        for i in range(count - 1):
            result[f'd{i}.loss_cls'], result[f'd{i}.loss_bbox'] = cls[i], box[i]
        future = future.squeeze(1)
        masks = masks.reshape(future.shape[0], self.fut_ts)
        command = command.reshape(future.shape[0], self.ego_fut_mode)
        weight = (command[..., None, None] * masks[:, None, :, None]).repeat(1, 1, 1, 2)
        result['loss_plan_reg'] = self.loss_plan_reg(p['ego_fut_preds'],
            future[:, None].repeat(1, self.ego_fut_mode, 1, 1), weight)
        result['loss_plan_col'] = self.loss_plan_col(p['ego_fut_preds'][command == 1],
            p['all_bbox_preds'][-1][..., :2],
            p['all_traj_preds'][-1].reshape(future.shape[0], -1, self.fut_mode, self.fut_ts, 2),
            p['all_cls_scores'][-1].sigmoid(), p['all_traj_cls_scores'][-1].sigmoid(),
            weight=masks[:, :, None].repeat(1, 1, 2))
        result['loss_vae_gen'] = self.loss_vae_gen(p['loss_vae_gen'])
        return result

    head.loss = types.MethodType(loss, head)
    for name, parameter in head.named_parameters():
        if any(part in name for part in ("map_", "lane_encoder", "loss_plan_bound", "loss_plan_dir")):
            parameter.requires_grad_(False)
