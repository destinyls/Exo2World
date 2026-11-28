#!/usr/bin/env python3
"""Generate the Box Gaussian companion report for the GT OCC regression."""

import argparse
import csv
import html
import json
import os
from pathlib import Path

import cv2
import numpy as np


def percent(value):
    return "无前景" if value is None else f"{value:.2%}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--occ-report", type=Path, required=True)
    args = parser.parse_args()
    root = args.directory.resolve()
    occ = args.occ_report.resolve()
    data = json.loads((root / "results.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    variants = {
        "current_at_reference_size": "当前代码 · 历史尺寸 / 正确标定",
        "native_cover": "原生渲染 + 历史裁剪",
        "native_direct": "原生渲染 + 直接缩放",
        "legacy1600_diagnostic": "旧 1600×900 公式（仅诊断）",
    }
    keys = ["foreground_iou", "foreground_rgb_mae", "overlap_rgb_mae", "global_rgb_mae", "reference_foreground_pixels", "candidate_foreground_pixels"]
    with (root / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row", "frame", "camera", "sample_token", "variant", *keys, "iou_threshold8", "iou_threshold32"])
        for row in data["results"]:
            for variant, m in row["metrics"].items():
                writer.writerow([row["row"], row["frame"], row["camera"], row["sample_token"], variant, *[m[key] for key in keys], m["threshold_sensitivity"]["8"], m["threshold_sensitivity"]["32"]])
    table = []
    for name, title in variants.items():
        m = data["aggregate"][name]
        table.append(f'<tr><th>{title}</th><td>{m["nonempty_views"]}</td><td>{percent(m["mean_foreground_iou"])}</td><td>{percent(m["pooled_foreground_iou"])}</td><td>{m["mean_foreground_rgb_mae"]:.3f}</td><td>{m["mean_overlap_rgb_mae"]:.3f}</td></tr>')
    sections = []
    for row in data["results"]:
        folder = html.escape(row["directory"])
        rgb_path = Path(os.path.relpath(occ / row["directory"] / "rgb_historical_crop.png", root)).as_posix()
        images = [(rgb_path, "GT RGB（历史裁剪）"), (f"{folder}/reference.png", "已有 BOX condition"), (f"{folder}/current_at_reference_size.png", "当前代码 · 正确标定"), (f"{folder}/native_cover.png", "原生渲染 · 历史裁剪"), (f"{folder}/native_direct.png", "原生渲染 · 直接缩放"), (f"{folder}/legacy1600_diagnostic.png", "旧 1600 公式（诊断）"), (f"{folder}/rgb_reference_overlay.jpg", "已有 BOX / GT RGB 叠加"), (f"{folder}/rgb_current_overlay.jpg", "当前原生 BOX / GT RGB 叠加"), (f"{folder}/current_at_reference_size_diff.png", "正确标定 · 前景差异"), (f"{folder}/native_cover_diff.png", "原生 + 裁剪 · 前景差异"), (f"{folder}/native_direct_diff.png", "原生 + 直接缩放 · 前景差异"), (f"{folder}/legacy1600_diagnostic_diff.png", "旧 1600 公式 · 前景差异")]
        panels = ''.join(f'<figure><figcaption>{title}</figcaption><a href="{src}"><img loading="lazy" src="{src}" alt="{title}"></a></figure>' for src, title in images)
        sections.append(f'<section><h2>Row {row["row"]} · Frame {row["frame"]:02d} · {row["camera"]}</h2><p>{html.escape(row["scene_name"])}<br><code>{row["sample_token"]}</code><br>前景 IoU：当前历史尺寸 {percent(row["metrics"]["current_at_reference_size"]["foreground_iou"])} · 原生后裁剪 {percent(row["metrics"]["native_cover"]["foreground_iou"])}</p><div class="grid">{panels}</div><p><a href="{folder}/current_native.png">原生 Box Gaussian · 1920 × 1080</a> · <a href="{folder}/metrics.json">框坐标、姿态、相机内参与指标</a></p></section>')
    m = data["aggregate"]
    current, native, direct, old = [m[x] for x in variants]
    parent_link = Path(os.path.relpath(occ / 'index.html', root)).as_posix()
    document = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>GT Box Gaussian · 对照验证</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f5f7f8;color:#19212a;font:14px/1.65 system-ui,sans-serif;letter-spacing:0}}main{{max-width:1500px;margin:auto;padding:28px 24px}}h1{{font-size:26px;margin:0}}h2{{font-size:18px;margin:0 0 8px}}p{{color:#485360}}a{{color:#087363}}header{{border-bottom:2px solid #10836e;padding-bottom:20px}}section{{padding:24px 0;border-bottom:1px solid #ced6da}}.grid{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}}figure{{margin:0;min-width:0}}figcaption{{font-size:13px;margin-bottom:6px}}img{{display:block;width:100%;aspect-ratio:1280/704;background:#eee;object-fit:contain}}.table{{overflow:auto}}table{{border-collapse:collapse;width:100%;background:white}}th,td{{text-align:left;padding:12px;border-bottom:1px solid #dae0e4;white-space:nowrap}}code{{overflow-wrap:anywhere}}.note{{border-left:3px solid #d08728;padding-left:12px}}@media(max-width:900px){{.grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}@media(max-width:520px){{main{{padding:18px 12px}}.grid{{grid-template-columns:1fr}}h1{{font-size:22px}}}}</style>
<main><header><h1>GT Box Gaussian 对照验证</h1><p>3 场景 × 3 帧 × 4 相机 · {data['views']} 组 · {manifest['created_utc']}<br>复用已核验的 sample token / camera token / 原始 RGB SHA-256。CPU analytic ellipsoid renderer，无模型重训。</p><a href="{parent_link}">Semantic OCC 对照报告</a></header>
<section><h2>结果</h2><p>当前代码按正确的 1920 × 1080 相机标定，在历史尺寸渲染：平均前景 IoU {percent(current['mean_foreground_iou'])}；原生渲染后裁剪：{percent(native['mean_foreground_iou'])}；直接缩放：{percent(direct['mean_foreground_iou'])}。这组已有 BOX 视频没有表现出旧 1600 × 900 内参缩放公式的特征，该诊断公式的平均前景 IoU 为 {percent(old['mean_foreground_iou'])}。</p><p>原生输出保持 1920 × 1080。与已有训练条件比较时采用 1280 × 720 等比缩放后上下各裁 8 px。旧尺寸仅作为独立诊断，不恢复为生产配置。本次不更改模型输入读取器或权重。</p></section>
<section><h2>指标</h2><div class="table"><table><thead><tr><th>版本</th><th>有前景视角帧</th><th>平均前景 IoU</th><th>累计前景 IoU</th><th>前景 RGB MAE</th><th>重叠区 RGB MAE</th></tr></thead><tbody>{''.join(table)}</tbody></table></div><p class="note">Box Gaussian 有连续的深度 / 朝向颜色，不使用 Semantic OCC 的调色板类别一致率。前景定义为与纯白背景至少一个通道相差大于 16；阈值 8/32 的敏感性结果也保留。两边都空白的视角不记为满分 IoU；任一侧存在框时计入比较。MAE 范围 0–255，参考为有损 MP4，并非无损像素真值。</p><p>差异图：灰色为共同前景，红色为仅参考存在，青色为仅当前渲染存在。无图像平移、配准或搜索参数拟合。</p><p><a href="metrics.csv">CSV</a> · <a href="manifest.json">配置与代码校验</a> · <a href="results.json">完整结果</a></p></section>{''.join(sections)}</main></html>'''
    (root / 'index.html').write_text(document, encoding='utf-8')
    # Choose one nonempty case per scene, with enough foreground to inspect.
    selected = []
    for scene in sorted({r['row'] for r in data['results']}):
        candidates = [r for r in data['results'] if r['row'] == scene]
        selected.append(max(candidates, key=lambda r: r['metrics']['current_at_reference_size']['reference_foreground_pixels']))
    labels = ['GT RGB', 'Reference BOX', 'Current / correct K', 'Native -> cover/crop', 'Native -> direct resize']
    sheet = np.full((45 + len(selected) * 213, 1600, 3), 247, np.uint8)
    for i, label in enumerate(labels):
        cv2.putText(sheet, label, (i * 320 + 8, 29), cv2.FONT_HERSHEY_SIMPLEX, .58, (35, 40, 45), 1, cv2.LINE_AA)
    for j, row in enumerate(selected):
        top = 45 + j * 213
        folder = root / row['directory']
        paths = [occ / row['directory'] / 'rgb_historical_crop.png', folder / 'reference.png', folder / 'current_at_reference_size.png', folder / 'native_cover.png', folder / 'native_direct.png']
        cv2.putText(sheet, f'Row {row["row"]} / frame {row["frame"]} / {row["camera"]}', (10, top + 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (35, 40, 45), 1, cv2.LINE_AA)
        for i, path in enumerate(paths):
            frame = cv2.imread(str(path))
            sheet[top + 27:top + 203, i * 320:(i + 1) * 320] = cv2.resize(frame, (320, 176), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(root / 'overview.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(root / 'index.html')


if __name__ == '__main__':
    main()
