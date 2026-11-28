"""nuScenes matching metrics with explicit custom-data filtering semantics."""

import copy
from collections import Counter

import numpy as np

from .schema import CLASSES


def global_box(info, box, velocity, name, score=-1.):
    from nuscenes.eval.detection.data_classes import DetectionBox
    from pyquaternion import Quaternion

    lidar_q = Quaternion(info["lidar2ego_rotation"])
    ego_q = Quaternion(info["ego2global_rotation"])
    ego_center = lidar_q.rotate(box[:3]) + np.array(info["lidar2ego_translation"])
    center = ego_q.rotate(ego_center) + np.array(info["ego2global_translation"])
    rotation = ego_q * lidar_q * Quaternion(axis=[0, 0, 1], radians=box[6])
    v = ego_q.rotate(lidar_q.rotate([*velocity, 0.]))
    return DetectionBox(
        sample_token=str(info["token"]), translation=tuple(center),
        size=(float(box[4]), float(box[3]), float(box[5])),
        rotation=tuple(rotation.elements), velocity=tuple(v[:2]),
        ego_translation=tuple(ego_center), num_pts=-1,
        detection_name=name, detection_score=float(score), attribute_name="",
    )


def evaluate(infos, predictions, oracle=False):
    from nuscenes.eval.common.data_classes import EvalBoxes
    from nuscenes.eval.detection.algo import accumulate, calc_ap, calc_tp
    from nuscenes.eval.detection.config import config_factory

    tokens = [str(info["token"]) for info in infos]
    if len(set(tokens)) != len(tokens):
        raise ValueError("Duplicate input sample tokens")
    if not oracle and (len(predictions) != len(tokens) or set(predictions) != set(tokens)):
        raise ValueError("Prediction tokens do not exactly match the evaluation set")
    config = config_factory("detection_cvpr_2019")
    gt, pred, support = EvalBoxes(), EvalBoxes(), Counter()
    for info in infos:
        token = str(info["token"])
        boxes = []
        for b, v, name, valid in zip(info["gt_boxes"], info["gt_velocity"],
                                     info["gt_names"], info["valid_flag"]):
            if not valid or name not in CLASSES:
                continue
            box = global_box(info, b, v, str(name))
            if box.ego_dist < config.class_range[name]:
                boxes.append(box)
                support[name] += 1
        gt.add_boxes(token, boxes)
        if oracle:
            candidates = copy.deepcopy(boxes)
            for candidate in candidates:
                candidate.detection_score = 1.
        else:
            values = predictions[token]
            lengths = [len(values[key]) for key in ("boxes", "scores", "labels")]
            if len(set(lengths)) != 1 or lengths[0] > config.max_boxes_per_sample:
                raise ValueError(f"Invalid prediction count: {token}")
            candidates = []
            for b, score, label in zip(values["boxes"], values["scores"], values["labels"]):
                if not np.isfinite(b).all() or not np.isfinite(score) or min(b[3:6]) <= 0:
                    raise ValueError(f"Invalid prediction: {token}")
                name = CLASSES[int(label)]
                box = global_box(info, b[:7], b[7:9], name, score)
                if box.ego_dist < config.class_range[name]:
                    candidates.append(box)
        pred.add_boxes(token, candidates)
    classes = {}
    for name in CLASSES:
        ap = {}
        for threshold in config.dist_ths:
            md = accumulate(gt, pred, name, config.dist_fcn_callable, threshold)
            ap[str(threshold)] = float(calc_ap(md, config.min_recall, config.min_precision))
        md = accumulate(gt, pred, name, config.dist_fcn_callable, config.dist_th_tp)
        tp = {}
        for metric in ("trans_err", "scale_err", "orient_err", "vel_err"):
            unavailable = (not support[name] or
                           (name == "traffic_cone" and metric in ("orient_err", "vel_err")) or
                           (name == "barrier" and metric == "vel_err"))
            tp[metric] = None if unavailable else float(calc_tp(md, config.min_recall, metric))
        classes[name] = dict(gt_boxes=support[name], ap_by_distance=ap,
                             AP=float(np.mean(list(ap.values()))), **tp)
    aggregate = {}
    for metric in ("trans_err", "scale_err", "orient_err", "vel_err"):
        values = [c[metric] for c in classes.values() if c[metric] is not None]
        aggregate[metric] = float(np.mean(values)) if values else None
    present = [c["AP"] for c in classes.values() if c["gt_boxes"]]
    return dict(
        status="complete", samples=len(infos), gt_boxes=sum(support.values()),
        protocol="custom-fourcam-valid-annotation-nuscenes-distance-matching-v1",
        filtering="valid_flag and official class distance; no point-count or bicycle-rack filtering",
        attributes_available=False, NDS=None, mAAE=None,
        mAP_10class=float(np.mean([c["AP"] for c in classes.values()])),
        mAP_supported_classes=float(np.mean(present)) if present else None,
        per_class=classes, **aggregate,
    )
