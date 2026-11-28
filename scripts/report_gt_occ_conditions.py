#!/usr/bin/env python3
"""Build a local, self-contained visual report from GT OCC comparison results."""

import argparse
import csv
import html
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    data = json.loads((root / "results.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    variants = {
        "historical_rerender": "历史尺寸复现（诊断对照）",
        "native_cover": "原生渲染 + 历史裁剪",
        "native_direct": "原生渲染 + 当前推理缩放",
    }
    keys = ["rgb_mae_0_255", "class_agreement", "foreground_agreement", "foreground_miou", "interior_agreement_excluding_2px_boundary"]
    with (root / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row", "frame", "camera", "sample_token", "variant", *keys])
        for row in data["results"]:
            for variant in variants:
                writer.writerow([row["row"], row["frame"], row["camera"], row["sample_token"], variant, *[row["metrics"][variant][key] for key in keys]])
    table = []
    for variant, title in variants.items():
        m = data["aggregate"][variant]
        table.append(f'<tr><th>{title}</th><td>{m[keys[0]]:.3f}</td><td>{m[keys[1]]:.2%}</td><td>{m[keys[2]]:.2%}</td><td>{m[keys[3]]:.2%}</td><td>{m[keys[4]]:.2%}</td></tr>')
    sections = []
    panels = [
        ("rgb_historical_crop.png", "GT RGB（历史裁剪）"),
        ("reference.png", "已有 GT OCC condition"),
        ("historical_rerender.png", "当前代码 · 历史尺寸复现"),
        ("native_cover.png", "当前原生渲染 · 历史裁剪"),
        ("native_direct.png", "当前原生渲染 · 直接缩放"),
        ("historical_rerender_class_diff.png", "历史尺寸复现 · 类别差异"),
        ("native_direct_class_diff.png", "当前推理缩放 · 类别差异"),
        ("native_direct_overlay.png", "参考 / 当前推理缩放 · 叠加"),
    ]
    for row in data["results"]:
        directory = html.escape(row["directory"])
        images = "".join(f'<figure><figcaption>{title}</figcaption><a href="{directory}/{filename}"><img loading="lazy" src="{directory}/{filename}" alt="{title}"></a></figure>' for filename, title in panels)
        historical = row["metrics"]["historical_rerender"]["class_agreement"]
        direct = row["metrics"]["native_direct"]["class_agreement"]
        sections.append(f'<section><h2>Row {row["row"]} · Frame {row["frame"]:02d} · {row["camera"]}</h2><p>{html.escape(row["scene_name"])}<br>sample_token: <code>{row["sample_token"]}</code><br>类别一致率：历史尺寸复现 {historical:.2%} / 当前推理缩放 {direct:.2%}</p><div class="grid">{images}</div><p><a href="{directory}/current_native.png">原生 OCC condition · 1920 × 1080</a> · <a href="{directory}/gt_rgb_native.jpg">原生 GT RGB · 1920 × 1080</a> · <a href="{directory}/metrics.json">来源、标定和逐类指标</a></p></section>')
    min_psnr = min(x["rgb_psnr_db"] for x in manifest["rgb_identity_checks"])
    scores = {key: value["class_agreement"] for key, value in data["aggregate"].items()}
    document = f'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GT OCC Condition · Renderer Regression</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f5f7f8;color:#19212a;font:14px/1.65 system-ui,sans-serif;letter-spacing:0}}main{{max-width:1500px;margin:auto;padding:28px 24px}}h1{{font-size:26px;margin:0}}h2{{font-size:18px;margin:0 0 8px}}p{{color:#485360}}a{{color:#087363}}header{{border-bottom:2px solid #10836e;padding-bottom:20px}}section{{padding:24px 0;border-bottom:1px solid #ced6da}}.grid{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}}figure{{margin:0;min-width:0}}figcaption{{font-size:13px;margin-bottom:6px}}img{{display:block;width:100%;aspect-ratio:1280/704;background:#111;object-fit:contain}}.table{{overflow:auto}}table{{border-collapse:collapse;width:100%;background:white}}th,td{{text-align:left;padding:12px;border-bottom:1px solid #dae0e4;white-space:nowrap}}code{{overflow-wrap:anywhere}}.note{{border-left:3px solid #d08728;padding-left:12px}}@media(max-width:900px){{.grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}@media(max-width:520px){{main{{padding:18px 12px}}.grid{{grid-template-columns:1fr}}h1{{font-size:22px}}}}
</style><main><header><h1>GT OCC Condition 对照验证</h1><p>{len(manifest['mapping'])} 个场景 · {len(manifest['frames'])} 帧 / 场景 · 4 相机 · {data['views']} 组对照<br>{manifest['created_utc']} · 真实 Gaussian / HCU 渲染</p></header>
<section><h2>结论</h2><p>本次 GT 抽样中，当前代码按历史几何设置复现的一致率为 {scores['historical_rerender']:.2%}，原生渲染后采用相同裁剪为 {scores['native_cover']:.2%}，没有观察到大范围投影、轴向或帧对应错误。直接缩放为 {scores['native_direct']:.2%}，说明当前推理预处理与训练条件的历史几何口径仍有差异。</p><p>本次只增加验证代码和独立结果，未更改推理读取器、权重或训练任务。建议保留原生 1920 × 1080 condition，并在模型输入阶段明确采用与训练数据一致的预处理。由于没有原生 1920 × 1080 的既有参考，本次不声称原生输出已通过逐像素 GT 检验。</p></section>
<section><h2>比较口径</h2><p>同一 GT Occupancy、sample token、相机标定。已有 condition 为 1280 × 704；其元数据记录 1920 × 1080 → 1280 × 720 → 上下各裁 8 px。当前正式输出为原生 1920 × 1080，模型输入再直接缩放到 1280 × 704。</p><p>配套 RGB 独立核对全部 {data['views']} 个视角帧，最低 PSNR {min_psnr:.2f} dB。图像没有额外平移、配准或为了匹配参考而修改标定。</p><p class="note">已有 condition 是有损 MP4，不是无损语义标签。类别指标由最近调色板颜色恢复；红色差异图表示恢复后的类别不同。结果只验证本次抽样和 Semantic OCC 路径，不等同于全数据集、BOX condition 或模型生成质量验证。</p></section>
<section><h2>汇总指标（逐视角均值）</h2><div class="table"><table><thead><tr><th>比较版本</th><th>RGB MAE / 255</th><th>类别一致率</th><th>前景一致率</th><th>调色板前景 mIoU *</th><th>参考边界外一致率</th></tr></thead><tbody>{''.join(table)}</tbody></table></div><p class="note">* 不应把这个 mIoU 当作真实分割标签指标。它纳入有损视频边缘混色所匹配出的稀有类别，因此宏平均会被明显拉低。原始混淆矩阵和全部类别均保留，未为提高指标而删除低分项。边界外一致率排除了参考类别边界约 2 px 的区域。</p><p><a href="metrics.csv">完整指标 CSV</a> · <a href="manifest.json">来源与运行配置</a> · <a href="results.json">完整 JSON</a></p></section>{''.join(sections)}</main></html>'''
    (root / "index.html").write_text(document, encoding="utf-8")
    # Compact contact sheet; original-resolution images remain in each case directory.
    selected = []
    for idx, match in enumerate(manifest["mapping"]):
        selected.append(next(r for r in data["results"] if r["row"] == match["reference_row"] and r["frame"] == manifest["frames"][1] and r["camera"] == manifest["cameras"][idx]))
    cols = [("rgb_historical_crop.png", "GT RGB"), ("reference.png", "Reference OCC"), ("historical_rerender.png", "Historical geometry"), ("native_direct.png", "Native -> model resize"), ("native_direct_class_diff.png", "Class mismatch")]
    sheet = np.full((len(selected) * 213 + 45, 1600, 3), 247, np.uint8)
    for col, (_, label) in enumerate(cols):
        cv2.putText(sheet, label, (col * 320 + 10, 29), cv2.FONT_HERSHEY_SIMPLEX, .6, (32, 40, 45), 1, cv2.LINE_AA)
    for row_index, record in enumerate(selected):
        top = 45 + row_index * 213
        cv2.putText(sheet, f'Row {record["row"]} / frame {record["frame"]} / {record["camera"]}', (10, top + 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (32, 40, 45), 1, cv2.LINE_AA)
        for col, (filename, _) in enumerate(cols):
            source = cv2.imread(str(root / record["directory"] / filename))
            sheet[top + 27:top + 203, col * 320:(col + 1) * 320] = cv2.resize(source, (320, 176), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(root / "overview.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(root / "index.html")


if __name__ == "__main__":
    main()
