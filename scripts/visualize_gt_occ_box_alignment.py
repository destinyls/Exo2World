#!/usr/bin/env python3
"""Overlay Semantic OCC and Box Gaussian conditions on the same GT RGB frames."""

from __future__ import annotations

import argparse
import html
import importlib.util
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np


def load_alignment_module(root: Path):
    path = root / "scripts/check_gt_occ_box_alignment.py"
    spec = importlib.util.spec_from_file_location("check_gt_occ_box_alignment", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rgb_overlay(rgb: np.ndarray, expected: np.ndarray, box_mask: np.ndarray) -> np.ndarray:
    result = rgb.astype(np.float32)
    states = (
        (expected & ~box_mask, np.asarray((55, 205, 65), dtype=np.float32)),
        (box_mask & ~expected, np.asarray((55, 55, 235), dtype=np.float32)),
        (expected & box_mask, np.asarray((40, 220, 235), dtype=np.float32)),
    )
    for mask, color in states:
        result[mask] = result[mask] * 0.58 + color * 0.42
    result = np.clip(result, 0, 255).astype(np.uint8)
    expected_contours, _ = cv2.findContours(expected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    box_contours, _ = cv2.findContours(box_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, expected_contours, -1, (40, 220, 70), 2, cv2.LINE_AA)
    cv2.drawContours(result, box_contours, -1, (35, 35, 245), 3, cv2.LINE_AA)
    return result


def resize_panel(image: np.ndarray, width: int = 320, height: int = 176) -> np.ndarray:
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def write_montage(output: Path, rows: list[dict], occ_root: Path, box_root: Path) -> Path:
    labels = ("GT RGB", "Semantic OCC", "Box Gaussian", "RGB overlay")
    cell_w, cell_h, label_h, row_title_h = 320, 176, 40, 30
    canvas = np.full((label_h + len(rows) * (cell_h + row_title_h), cell_w * 4, 3), 246, dtype=np.uint8)
    for index, label in enumerate(labels):
        cv2.putText(canvas, label, (index * cell_w + 10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (35, 42, 48), 1, cv2.LINE_AA)
    for row_index, row in enumerate(rows):
        top = label_h + row_index * (cell_h + row_title_h)
        cv2.putText(
            canvas,
            f'{row["directory"]} | strict {row["metrics"]["native_cover"]["box_on_expected_occ"]:.1%} | 16px {row["metrics"]["native_cover"]["tolerance"]["16"]["box_on_expected_occ"]:.1%}',
            (10, top + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (35, 42, 48), 1, cv2.LINE_AA,
        )
        image_top = top + row_title_h
        paths = (
            occ_root / row["directory"] / "rgb_historical_crop.png",
            occ_root / row["directory"] / "native_cover.png",
            box_root / row["directory"] / "native_cover.png",
            output / row["directory"] / "rgb_alignment_overlay.jpg",
        )
        for column, path in enumerate(paths):
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Missing montage image: {path}")
            canvas[image_top:image_top + cell_h, column * cell_w:(column + 1) * cell_w] = resize_panel(image, cell_w, cell_h)
    target = output / "worst_cases_overlay.jpg"
    if not cv2.imwrite(str(target), canvas, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise OSError(target)
    return target


def write_report(output: Path, rows: list[dict], occ_root: Path, box_root: Path) -> Path:
    ordered = sorted(
        (row for row in rows if row["metrics"]["native_cover"]["box_pixels"]),
        key=lambda row: row["metrics"]["native_cover"]["tolerance"]["8"]["box_on_expected_occ"],
    )
    sections = []
    for row in ordered:
        folder = row["directory"]
        occ_folder = Path(os.path.relpath(occ_root / folder, output)).as_posix()
        box_folder = Path(os.path.relpath(box_root / folder, output)).as_posix()
        metric = row["metrics"]["native_cover"]
        panels = (
            (f"{occ_folder}/rgb_historical_crop.png", "GT RGB"),
            (f"{occ_folder}/native_cover.png", "Semantic OCC"),
            (f"{box_folder}/native_cover.png", "Box Gaussian"),
            (f"{folder}/rgb_alignment_overlay.jpg", "同图叠加"),
            (f"{folder}/native_cover_agreement.png", "区域关系"),
        )
        figures = "".join(
            f'<figure><figcaption>{title}</figcaption><a href="{src}"><img loading="lazy" src="{src}" alt="{title}"></a></figure>'
            for src, title in panels
        )
        sections.append(
            f'<section><h2>{html.escape(folder)}</h2><p>严格覆盖 {metric["box_on_expected_occ"]:.1%} · '
            f'8px {metric["tolerance"]["8"]["box_on_expected_occ"]:.1%} · '
            f'16px {metric["tolerance"]["16"]["box_on_expected_occ"]:.1%}</p><div class="grid">{figures}</div></section>'
        )
    document = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OCC–Box RGB 叠加</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f4f6f7;color:#172129;font:14px/1.6 system-ui,sans-serif}}main{{max-width:1500px;margin:auto;padding:28px 24px}}header{{border-bottom:2px solid #087363;padding-bottom:20px}}h1{{font-size:26px;margin:0}}h2{{font-size:17px;margin:0}}p{{color:#46535d}}section{{padding:22px 0;border-bottom:1px solid #cfd8dc}}.grid{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px}}figure{{margin:0;min-width:0}}figcaption{{margin-bottom:6px}}img{{display:block;width:100%;aspect-ratio:1280/704;object-fit:contain;background:#e7ebed}}.legend span{{margin-right:18px}}.sw{{display:inline-block;width:12px;height:12px;margin-right:5px;vertical-align:-1px}}.occ{{background:#37cd41}}.box{{background:#eb3737}}.both{{background:#ebdc28}}@media(max-width:980px){{.grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}@media(max-width:540px){{main{{padding:16px 12px}}.grid{{grid-template-columns:1fr}}}}</style>
<main><header><h1>OCC 与 Box Gaussian · GT RGB 同图叠加</h1><p class="legend"><span><i class="sw occ"></i>仅 OCC 对应类别</span><span><i class="sw box"></i>仅 Box</span><span><i class="sw both"></i>重叠</span></p><p>按 8px 覆盖率从低到高排列；红线是 Box 外轮廓，绿线是 OCC 对应语义类别轮廓。</p><p><a href="index.html">返回完整数值报告</a> · <a href="worst_cases_overlay.jpg">最低覆盖视角总览</a></p></header>{''.join(sections)}</main></html>'''
    target = output / "overlay.html"
    target.write_text(document, encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--occ", type=Path, required=True)
    parser.add_argument("--box", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    module = load_alignment_module(root)
    sys.path.insert(0, str(root / "occ_render/data_processing/refine_occ005"))
    from occ005_constants import LEGACY_OPENCV_SEMANTIC_COLORS

    output, occ_root, box_root = args.alignment.resolve(), args.occ.resolve(), args.box.resolve()
    payload = json.loads((output / "results.json").read_text())
    palette = LEGACY_OPENCV_SEMANTIC_COLORS[:20]
    for row in payload["results"]:
        folder = row["directory"]
        rgb = cv2.imread(str(occ_root / folder / "rgb_historical_crop.png"))
        occ = cv2.imread(str(occ_root / folder / "native_cover.png"))
        box = cv2.imread(str(box_root / folder / "native_cover.png"))
        if rgb is None or occ is None or box is None or not (rgb.shape == occ.shape == box.shape):
            raise ValueError(f"Missing or mismatched input for {folder}")
        expected_ids = {item["semantic_id"] for item in row["expected_categories"]}
        labels = module.decode_occ_labels(occ, palette)
        expected = np.isin(labels, sorted(expected_ids)) if expected_ids else np.zeros(rgb.shape[:2], dtype=bool)
        box_mask = module.box_foreground(box)
        target = output / folder / "rgb_alignment_overlay.jpg"
        if not cv2.imwrite(str(target), rgb_overlay(rgb, expected, box_mask), [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise OSError(target)
    ordered = sorted(
        (row for row in payload["results"] if row["metrics"]["native_cover"]["box_pixels"]),
        key=lambda row: row["metrics"]["native_cover"]["tolerance"]["8"]["box_on_expected_occ"],
    )
    montage = write_montage(output, ordered[:3], occ_root, box_root)
    report = write_report(output, payload["results"], occ_root, box_root)
    print(json.dumps({"report": str(report), "montage": str(montage), "views": len(payload["results"])}))


if __name__ == "__main__":
    main()
