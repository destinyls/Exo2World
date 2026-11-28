# Exo2World 独立推理包

本目录提供打包和加载入口。生成的包包含 checkpoint-12000 Transformer、独立 LoRA、VAE、T5、完整 tokenizer 和匹配的冻结推理代码，不需要另外下载或指定 Wan2.2 基础模型目录。基础组件仍源于 Wan2.2，保留来源和许可要求。

## 推理

在已经安装匹配依赖和加速器驱动的 Python 环境中执行：

```bash
python /path/to/Exo2World-OCC2Video/inference.py --check-only
python /path/to/Exo2World-OCC2Video/inference.py --output /path/to/new-output
```

第二条命令默认使用包内示例，生成 FRONT、RIGHT、BACK、LEFT 四路视频，每路 81 帧、1280x704、10 fps。固定 50 denoise steps、seed 43、guidance 5、shift 5、BF16、model_cpu_offload，Prompt 来自示例 metadata。

换场景时指定 `--condition_dir`、`--meta_path` 和 `--sample_idx`。当前入口要求既有四相机 OCC/Box 视频和配套 metadata，不包含原始 OCC 的渲染步骤。输出目录必须是尚不存在的新目录，且位于模型包之外。

入口先校验包内全部文件的 SHA-256，然后检查 Transformer 参数名/形状及 LoRA 加载，完成后逐帧解码四路视频。结果保存在 `validation.json`，运行参数与实际依赖版本在 `run.json`。`--check-only` 仅检查文件，不代表 GPU 推理验收。

## 环境与边界

模型包包含代码与模型资产，不包含可跨平台直接使用的 GPU 驱动或 Python 环境。原始依赖列表保存在 `runtime/occ_render/requirements.txt`；已验收交付包另附 `environment.json`，记录实际容器镜像 ID 和完整依赖版本。HCU 与 NVIDIA 的 PyTorch/驱动安装不能混用，不应直接在 CUDA 环境安装 HCU 的 torch wheel。没有额外的 pip 安装命令会在推理中自动执行。

原 Transformer 与 LoRA 分开保存，未合并、未量化。当前入口只验收推理，不提供精确断点续训，也没有打包 optimizer、scheduler、RNG 或数据游标状态。

## 构建

```bash
python build_bundle.py \
  --checkpoint /path/to/checkpoint-12000 \
  --checkpoint-receipt /path/to/download_receipt.json \
  --base /path/to/Wan2.2-Fun-5B-Control \
  --snapshot /path/to/native_condition_contract_v2 \
  --example /path/to/verified-run/inputs/scene000 \
  --output /path/to/new-Exo2World-OCC2Video
```

只在构建时使用基础模型和旧代码路径。文件以独立副本保存，无跨目录符号链接，源目录保持不变。构建过程拒绝覆盖已有输出目录。
