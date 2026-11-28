"""Regression for empty 3D annotations with the deployed MMDetection sampler."""

import json

import torch

from bootstrap import model_config, register


def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    register()
    from mmdet.models import build_head

    config = model_config()
    head_config = config.model.pts_bbox_head.copy()
    head_config.train_cfg = config.model.train_cfg.pts
    head = build_head(head_config)
    results = []
    for count in (0, 1):
        boxes = torch.tensor([[0., 0., 0., 4., 2., 1.5, 0., 0., 0.]])[:count]
        labels = torch.zeros(count, dtype=torch.long)
        scores = torch.randn(1, 900, 10, requires_grad=True)
        predictions = torch.randn(1, 900, 10, requires_grad=True)
        targets = head._get_target_single(scores[0], predictions[0],
                                          gt_bboxes=boxes, gt_labels=labels)
        assert targets[2].shape == (900, 9)
        assert targets[4].numel() == count
        if count == 0:
            assert (targets[0] == head.num_classes).all()
            assert not targets[3].any()
            assert targets[5].numel() == 900
        loss_cls, loss_bbox = head.loss_single(scores, predictions, [boxes], [labels])
        loss = loss_cls + loss_bbox
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.isfinite(scores.grad).all() and scores.grad.abs().sum() > 0
        assert torch.isfinite(predictions.grad).all()
        results.append(dict(gt_boxes=count, loss=float(loss.detach()), backward="finite"))
    print(json.dumps(dict(status="passed", cases=results)))


if __name__ == "__main__":
    main()
