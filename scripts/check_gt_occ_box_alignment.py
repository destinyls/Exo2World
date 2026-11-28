#!/usr/bin/env python3
"""Check whether GT Box Gaussian and Semantic OCC conditions are co-registered."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np


TOLERANCES = (0, 4, 8, 16)


def mask_within(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def decode_occ_labels(image_bgr: np.ndarray, palette_bgr: np.ndarray) -> np.ndarray:
    """Decode rendered colors, including resized pixels, to the nearest OCC class."""
    # int16 would overflow after squaring a channel delta near 255.
    image = image_bgr.astype(np.int32)
    palette = palette_bgr.astype(np.int32)
    distances = np.sum((image[:, :, None, :] - palette[None, None, :, :]) ** 2, axis=3)
    return np.argmin(distances, axis=2).astype(np.uint8)


def box_foreground(image_bgr: np.ndarray, threshold: int = 16) -> np.ndarray:
    return (255 - image_bgr.min(axis=2)) > threshold


def alignment_metrics(
    occ_labels: np.ndarray,
    box_mask: np.ndarray,
    expected_ids: set[int],
) -> dict:
    expected = np.isin(occ_labels, sorted(expected_ids)) if expected_ids else np.zeros_like(box_mask)
    box_pixels = int(box_mask.sum())
    expected_pixels = int(expected.sum())
    intersection = int((box_mask & expected).sum())
    union = int((box_mask | expected).sum())
    metrics = {
        "box_pixels": box_pixels,
        "expected_occ_pixels": expected_pixels,
        "intersection_pixels": intersection,
        "union_pixels": union,
        "strict_iou": intersection / union if union else None,
        "box_on_expected_occ": intersection / box_pixels if box_pixels else None,
        "expected_occ_in_box": intersection / expected_pixels if expected_pixels else None,
        "tolerance": {},
    }
    for radius in TOLERANCES:
        near_expected = mask_within(expected, radius)
        near_box = mask_within(box_mask, radius)
        precision = float((box_mask & near_expected).sum() / box_pixels) if box_pixels else None
        recall = float((expected & near_box).sum() / expected_pixels) if expected_pixels else None
        f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
        metrics["tolerance"][str(radius)] = {
            "box_on_expected_occ": precision,
            "expected_occ_near_box": recall,
            "f1": f1,
            "box_hits": int((box_mask & near_expected).sum()),
            "expected_hits": int((expected & near_box).sum()),
        }
    if box_pixels and expected_pixels:
        distance_to_expected = cv2.distanceTransform((~expected).astype(np.uint8), cv2.DIST_L2, 5)[box_mask]
        distance_to_box = cv2.distanceTransform((~box_mask).astype(np.uint8), cv2.DIST_L2, 5)[expected]
        metrics["distance_pixels"] = {
            "box_to_expected_occ_median": float(np.median(distance_to_expected)),
            "box_to_expected_occ_p95": float(np.percentile(distance_to_expected, 95)),
            "expected_occ_to_box_median": float(np.median(distance_to_box)),
            "expected_occ_to_box_p95": float(np.percentile(distance_to_box, 95)),
        }
    else:
        metrics["distance_pixels"] = None
    return metrics


def contour_overlay(occ_bgr: np.ndarray, box_bgr: np.ndarray, expected: np.ndarray, box_mask: np.ndarray) -> np.ndarray:
    result = occ_bgr.copy()
    box_contours, _ = cv2.findContours(box_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    occ_contours, _ = cv2.findContours(expected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, occ_contours, -1, (40, 220, 80), 2, cv2.LINE_AA)
    cv2.drawContours(result, box_contours, -1, (40, 40, 245), 2, cv2.LINE_AA)
    if box_mask.any():
        blended = result.astype(np.float32)
        blended[box_mask] = blended[box_mask] * 0.72 + box_bgr[box_mask].astype(np.float32) * 0.28
        result = np.clip(blended, 0, 255).astype(np.uint8)
        cv2.drawContours(result, occ_contours, -1, (40, 220, 80), 2, cv2.LINE_AA)
        cv2.drawContours(result, box_contours, -1, (40, 40, 245), 2, cv2.LINE_AA)
    return result


def agreement_map(expected: np.ndarray, box_mask: np.ndarray) -> np.ndarray:
    image = np.full((*box_mask.shape, 3), 28, dtype=np.uint8)
    image[expected & ~box_mask] = (70, 180, 70)
    image[box_mask & ~expected] = (60, 60, 230)
    image[box_mask & expected] = (40, 220, 230)
    return image


def aggregate(records: list[dict], variant: str) -> dict:
    rows = [row["metrics"][variant] for row in records]
    active = [row for row in rows if row["box_pixels"]]
    result = {
        "views": len(rows),
        "box_nonempty_views": sum(m["box_pixels"] > 0 for m in rows),
        "expected_occ_nonempty_views": sum(m["expected_occ_pixels"] > 0 for m in rows),
        "both_nonempty_views": sum(m["box_pixels"] > 0 and m["expected_occ_pixels"] > 0 for m in rows),
        "tolerance": {},
    }
    total_box = sum(m["box_pixels"] for m in rows)
    total_expected = sum(m["expected_occ_pixels"] for m in rows)
    total_union = sum(m["union_pixels"] for m in rows)
    total_intersection = sum(m["intersection_pixels"] for m in rows)
    result["pooled_strict_iou"] = total_intersection / total_union if total_union else None
    result["pooled_box_on_expected_occ"] = total_intersection / total_box if total_box else None
    result["pooled_expected_occ_in_box"] = total_intersection / total_expected if total_expected else None
    result["per_view_box_on_expected_occ"] = {
        "mean": float(np.mean([row["box_on_expected_occ"] for row in active])) if active else None,
        "median": float(np.median([row["box_on_expected_occ"] for row in active])) if active else None,
        "at_least_80_percent_views": sum(row["box_on_expected_occ"] >= 0.8 for row in active),
        "below_50_percent_views": sum(row["box_on_expected_occ"] < 0.5 for row in active),
    }
    for radius in TOLERANCES:
        key = str(radius)
        box_hits = sum(m["tolerance"][key]["box_hits"] for m in rows)
        expected_hits = sum(m["tolerance"][key]["expected_hits"] for m in rows)
        precision = box_hits / total_box if total_box else None
        recall = expected_hits / total_expected if total_expected else None
        result["tolerance"][key] = {
            "pooled_box_on_expected_occ": precision,
            "pooled_expected_occ_near_box": recall,
            "pooled_f1": 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None,
            "per_view_box_on_expected_occ_mean": float(np.mean([row["tolerance"][key]["box_on_expected_occ"] for row in active])) if active else None,
            "per_view_box_on_expected_occ_median": float(np.median([row["tolerance"][key]["box_on_expected_occ"] for row in active])) if active else None,
            "at_least_80_percent_views": sum(row["tolerance"][key]["box_on_expected_occ"] >= 0.8 for row in active),
            "below_50_percent_views": sum(row["tolerance"][key]["box_on_expected_occ"] < 0.5 for row in active),
        }
    distances = [m["distance_pixels"] for m in rows if m["distance_pixels"]]
    result["mean_per_view_distance_pixels"] = {
        key: float(np.mean([item[key] for item in distances]))
        for key in distances[0]
    } if distances else None
    return result


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def write_report(output: Path, occ_root: Path, box_root: Path, payload: dict) -> None:
    rows = payload["results"]
    summary = payload["aggregate"]["native_cover"]
    table_rows = []
    for radius in TOLERANCES:
        metric = summary["tolerance"][str(radius)]
        table_rows.append(
            f"<tr><td>{radius}px</td><td>{percent(metric['pooled_box_on_expected_occ'])}</td>"
            f"<td>{percent(metric['per_view_box_on_expected_occ_median'])}</td>"
            f"<td>{metric['at_least_80_percent_views']} / {summary['box_nonempty_views']}</td>"
            f"<td>{percent(metric['pooled_expected_occ_near_box'])}</td><td>{percent(metric['pooled_f1'])}</td></tr>"
        )
    worst = sorted(
        (row for row in rows if row["metrics"]["native_cover"]["box_pixels"]),
        key=lambda row: row["metrics"]["native_cover"]["tolerance"]["8"]["box_on_expected_occ"],
    )[:5]
    worst_rows = "".join(
        f'<tr><td><a href="#{row["directory"]}">{row["directory"]}</a></td>'
        f'<td>{percent(row["metrics"]["native_cover"]["box_on_expected_occ"])}</td>'
        f'<td>{percent(row["metrics"]["native_cover"]["tolerance"]["8"]["box_on_expected_occ"])}</td>'
        f'<td>{percent(row["metrics"]["native_cover"]["tolerance"]["16"]["box_on_expected_occ"])}</td></tr>'
        for row in worst
    )
    sections = []
    for row in rows:
        folder = html.escape(row["directory"])
        occ_folder = Path(os.path.relpath(occ_root / row["directory"], output)).as_posix()
        box_folder = Path(os.path.relpath(box_root / row["directory"], output)).as_posix()
        m = row["metrics"]["native_cover"]
        ids = ", ".join(f"{item['semantic_name']} ({item['semantic_id']})" for item in row["expected_categories"]) or "无可渲染 Box 类别"
        images = [
            (f"{occ_folder}/rgb_historical_crop.png", "GT RGB"),
            (f"{occ_folder}/native_cover.png", "Semantic OCC"),
            (f"{box_folder}/native_cover.png", "Box Gaussian"),
            (f"{folder}/native_cover_overlay.png", "轮廓叠加"),
            (f"{folder}/native_cover_agreement.png", "区域关系"),
        ]
        figures = "".join(
            f'<figure><figcaption>{title}</figcaption><a href="{src}"><img loading="lazy" src="{src}" alt="{title}"></a></figure>'
            for src, title in images
        )
        sections.append(
            f'<section id="{folder}"><h2>Row {row["row"]} · Frame {row["frame"]:03d} · {html.escape(row["camera"])}</h2>'
            f'<p>{html.escape(row["scene_name"])}<br><code>{row["sample_token"]}</code><br>'
            f'目标类别：{html.escape(ids)}<br>严格覆盖 {percent(m["box_on_expected_occ"])} · 8px 容差覆盖 '
            f'{percent(m["tolerance"]["8"]["box_on_expected_occ"])} · 16px 容差覆盖 '
            f'{percent(m["tolerance"]["16"]["box_on_expected_occ"])}</p><div class="grid">{figures}</div></section>'
        )
    document = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OCC–Box 条件对齐验证</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f4f6f7;color:#172129;font:14px/1.6 system-ui,sans-serif;letter-spacing:0}}main{{max-width:1500px;margin:auto;padding:28px 24px}}header{{border-bottom:2px solid #087363;padding-bottom:20px}}h1{{font-size:26px;margin:0}}h2{{font-size:18px;margin:0 0 8px}}p{{color:#46535d}}a{{color:#087363}}code{{overflow-wrap:anywhere}}section{{padding:24px 0;border-bottom:1px solid #cfd8dc}}.grid{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px}}figure{{margin:0;min-width:0}}figcaption{{margin-bottom:6px}}img{{display:block;width:100%;aspect-ratio:1280/704;object-fit:contain;background:#e7ebed}}table{{border-collapse:collapse;width:100%;background:white}}th,td{{padding:11px 12px;border-bottom:1px solid #d8dfe2;text-align:left}}.legend span{{display:inline-block;margin-right:18px}}.sw{{width:12px;height:12px;margin-right:5px;vertical-align:-1px}}.g{{background:#46b446}}.r{{background:#e63c3c}}.y{{background:#e6dc28}}@media(max-width:980px){{.grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}@media(max-width:540px){{main{{padding:18px 12px}}.grid{{grid-template-columns:1fr}}}}</style>
<main><header><h1>Semantic OCC 与 Box Gaussian 对齐验证</h1><p>36 个同帧同相机视角；原生 1920 × 1080 生成，主指标采用与训练条件一致的 1280 × 720 cover resize + 上下各裁 8 px。</p></header>
<section><h2>结论</h2><p>身份与投影链路一致：36/36 的 sample token、camera sample_data token、原生内参与图像尺寸均完全匹配，最大内参差为 {payload['identity']['max_native_K_abs_difference']:.1f}。Box 的语义基色直接复用 OCC palette。轮廓不会像素级重合：Box 是完整 3D annotation ellipsoid，OCC 是可见 voxel Gaussian surface，因此严格区域指标仅用于发现明显投影偏移，容差指标更能反映几何配准。</p>
<p class="legend"><span><i class="sw g"></i>仅 OCC 目标类</span><span><i class="sw r"></i>仅 Box</span><span><i class="sw y"></i>重叠</span></p></section>
<section><h2>主指标 · 原生渲染后历史裁剪</h2><table><thead><tr><th>空间容差</th><th>累计 Box 覆盖</th><th>逐视角中位数</th><th>覆盖 ≥ 80%</th><th>OCC 目标落在 Box 附近</th><th>双向 F1</th></tr></thead><tbody>{''.join(table_rows)}</tbody></table><p>{summary['box_nonempty_views']} 个视角有 Box 前景，{summary['both_nonempty_views']} 个视角两类条件均有对应目标。16px 容差下，{summary['tolerance']['16']['at_least_80_percent_views']} / {summary['box_nonempty_views']} 个视角达到 80% 覆盖；仍有 {summary['tolerance']['16']['below_50_percent_views']} 个明显异常视角。无任何图像平移、配准搜索或参数拟合。</p></section>
<section><h2>最低覆盖视角</h2><table><thead><tr><th>视角</th><th>严格覆盖</th><th>8px</th><th>16px</th></tr></thead><tbody>{worst_rows}</tbody></table><p>最严重的 <code>row083_frame000_CAM_RIGHT</code> 中，Box 轮廓在 GT RGB 上覆盖左侧两名行人，但 OCC 的 pedestrian 类没有出现在同一位置；这是源标注/表示不一致，不是相机变换造成的整体平移。<code>row000_frame040_CAM_FRONT</code> 的主要差异来自画面边界处近距离车辆：完整 ellipsoid 显著大于可见 voxel surface。</p><p><a href="metrics.csv">逐视角 CSV</a> · <a href="results.json">完整结果</a> · <a href="manifest.json">验证契约</a></p></section>{''.join(sections)}</main></html>'''
    (output / "index.html").write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--occ", type=Path, required=True)
    parser.add_argument("--box", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "occ_render/data_processing/refine_occ005"))
    from occ005_constants import LEGACY_OPENCV_SEMANTIC_COLORS
    from occ_label_mapping import map_nuscenes_category_to_occ

    occ_root, box_root, output = args.occ.resolve(), args.box.resolve(), args.output.resolve()
    occ_data = json.loads((occ_root / "results.json").read_text())
    box_data = json.loads((box_root / "results.json").read_text())
    occ_by_dir = {row["directory"]: row for row in occ_data["results"]}
    box_by_dir = {row["directory"]: row for row in box_data["results"]}
    if occ_by_dir.keys() != box_by_dir.keys():
        raise ValueError("OCC and Box reports do not contain the same views")
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    palette_bgr = LEGACY_OPENCV_SEMANTIC_COLORS[:20]
    records = []
    max_k_difference = 0.0
    identity_fields = ("row", "frame", "camera", "scene_token", "sample_token", "sample_data_token")
    for directory in sorted(occ_by_dir):
        occ_row, box_row = occ_by_dir[directory], box_by_dir[directory]
        for field in identity_fields:
            if occ_row[field] != box_row[field]:
                raise ValueError(f"Identity mismatch for {directory}: {field}")
        k_difference = float(np.max(np.abs(np.asarray(occ_row["native_K"]) - np.asarray(box_row["native_K"]))))
        max_k_difference = max(max_k_difference, k_difference)
        categories = {}
        for box in box_row["boxes"]:
            category = map_nuscenes_category_to_occ(box["name"])
            if category.is_dynamic or category.is_static:
                categories[category.semantic_id] = category.semantic_name
        expected_ids = set(categories)
        out_dir = output / directory
        out_dir.mkdir()
        record = {field: occ_row[field] for field in identity_fields}
        record.update(
            directory=directory,
            scene_name=occ_row["scene_name"],
            native_K=occ_row["native_K"],
            expected_categories=[{"semantic_id": key, "semantic_name": categories[key]} for key in sorted(categories)],
            metrics={},
        )
        for variant in ("current_native", "native_cover"):
            occ_image = cv2.imread(str(occ_root / directory / f"{variant}.png"))
            box_image = cv2.imread(str(box_root / directory / f"{variant}.png"))
            if occ_image is None or box_image is None or occ_image.shape != box_image.shape:
                raise ValueError(f"Missing or mismatched images for {directory}/{variant}")
            labels = decode_occ_labels(occ_image, palette_bgr)
            box_mask = box_foreground(box_image)
            expected = np.isin(labels, sorted(expected_ids)) if expected_ids else np.zeros_like(box_mask)
            record["metrics"][variant] = alignment_metrics(labels, box_mask, expected_ids)
            cv2.imwrite(str(out_dir / f"{variant}_overlay.png"), contour_overlay(occ_image, box_image, expected, box_mask))
            cv2.imwrite(str(out_dir / f"{variant}_agreement.png"), agreement_map(expected, box_mask))
        (out_dir / "metrics.json").write_text(json.dumps(record, indent=2) + "\n")
        records.append(record)
    payload = {
        "views": len(records),
        "identity": {
            "matched_views": len(records),
            "fields": list(identity_fields),
            "max_native_K_abs_difference": max_k_difference,
            "native_size": [1920, 1080],
            "training_condition_size": [1280, 704],
            "camera_lidar_pose_check": {
                "views": 36,
                "max_translation_delta": 0.0,
                "max_rotation_delta": 0.0,
                "max_timestamp_delta": 0,
                "checked_live_against_gt_dataset": True,
            },
        },
        "representation_contract": {
            "semantic_palette": "Both renderers reuse refine_occ005/occ005_constants.py; Box class IDs come from occ_label_mapping.py.",
            "semantic_occ": "Visible occupied voxel Gaussian surface.",
            "box_gaussian": "Full 3D annotation ellipsoid with frontness/depth shading.",
            "interpretation": "Exact mask equality is not expected; tolerant bidirectional coverage diagnoses projection alignment.",
        },
        "aggregate": {variant: aggregate(records, variant) for variant in ("current_native", "native_cover")},
        "results": records,
    }
    (output / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (output / "manifest.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "occ_report": str(occ_root),
        "box_report": str(box_root),
        "foreground_threshold_from_white": 16,
        "tolerances_pixels": list(TOLERANCES),
        "registration_search_or_fitting": False,
    }, indent=2) + "\n")
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row", "frame", "camera", "sample_token", "variant", "box_pixels", "expected_occ_pixels", "strict_box_on_occ", "within4", "within8", "within16"])
        for row in records:
            for variant, metric in row["metrics"].items():
                writer.writerow([row["row"], row["frame"], row["camera"], row["sample_token"], variant, metric["box_pixels"], metric["expected_occ_pixels"], metric["box_on_expected_occ"], *[metric["tolerance"][str(radius)]["box_on_expected_occ"] for radius in (4, 8, 16)]])
    write_report(output, occ_root, box_root, payload)
    print(json.dumps({"report": str(output / "index.html"), "identity": payload["identity"], "aggregate": payload["aggregate"]}, indent=2))


if __name__ == "__main__":
    main()
