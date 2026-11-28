# Exo2World 数据集上传准备

目标为现有 ModelScope 数据集仓库 [`xiaoyan/Exo2World`](https://modelscope.cn/datasets/xiaoyan/Exo2World/tree/master/Dataset) 的 `master` 分支、`Dataset/` 子目录，**只允许私有上传**。文件清单、分片计划与上传工具已准备好；已通过认证确认账号和仓库私有状态，但不代表数据已经上传。实际上传进度以运行状态和远端分片凭证为准。工具不会创建仓库、自动改变可见性或覆盖已有不同内容。

## 五个版本

| 目录名 | 序列 | 时间帧 / samples | 相机记录 | RGB 尺寸 | 图像性质 |
| --- | ---: | ---: | ---: | --- | --- |
| `gt_vehicle_nuscenes_full_20260718` | 200 | 16,200 | 64,800 | 1920×1080 | 真实 RGB |
| `gt_vehicle_nuscenes_1280x704` | 200 | 16,200 | 64,800 | 1280×704 | 同一 GT 的尺寸转换版 |
| `virtual_vehicle_nuscenes_full_20260718` | 1,008 | 81,648 | 326,592 | 1920×1080 | 占位图，不是真实 RGB |
| `virtual_vehicle_nuscenes_clean_no_pose_jitter_20261005` | 840 | 68,040 | 272,160 | 1920×1080 | 清理后版本，仍为占位图 |
| `virtual_vehicle_nuscenes_rgb` | 840 | 68,040 | 272,160 | 1280×704 | OCC2Video 生成 RGB |

这里一帧是一个时间采样点，对应四个相机记录；原始 Virtual 的多条记录可能共用占位图，不能把记录数当成独立真实照片数量。

版本关系：原始 GT → GT 1280×704；原始 Virtual → 删除 168 个静止位姿扰动序列 → clean Virtual → Virtual RGB。源数据位于灵初 `/path/to/project/datasets/`，此次准备不修改这些源目录，也不登录西湖。

这是**四相机、10 Hz、keyframe-only 的自定义 nuScenes-style 数据集**，不是官方 nuScenes 数据。保留相机 `CAM_FRONT / CAM_RIGHT / CAM_BACK / CAM_LEFT`、`LIDAR_TOP`、目标框、ego pose、标定及原有 token/索引。`gts` 是 0.1 m OCC，`gts_0.2` 是 0.2 m OCC。

1280×704 版本的图像与内参已经对应 `1920×1080 → 1280×720 → 上下各裁 8 px`，不要重复变换。生成 RGB 属于 label-conditioned synthetic data，不能当作真实拍摄的 GT RGB。

### 数据划分

| 源数据版本 | train 序列 | val 序列 | test 序列 |
| --- | ---: | ---: | ---: |
| 两个 GT 版本 | 146 | 20 | 34 |
| 原始 Virtual | 765 | 85 | 158 |
| clean Virtual / Virtual RGB | 625 | 75 | 140 |

上传保留这些源 split。DiffusionDrive、BEVFormer 的冻结对照 split、时序 anchor 筛选和有效未来过滤是另外的实验协议，不能直接用上表替代。模型专用 infos PKL 需要在下载后依据对应任务配置重新生成。

## 发布目录

```text
Dataset/
  <上述版本名>/
    README.md
    release.json
    completion.json          # 全部远端分片核验后最后上传
    archives/
      part-000001.tar
      part-000002.tar
      ...
```

每片不超过 4 GiB，均可独立解包，不是把一个 tar 简单切成无法单独读取的字节片段。解包后的数据根目录保留 `v1.0-trainval/`、`samples/`、`gts/`、`gts_0.2/`、已有 `conditions/` 和表引用的 maps，以及明确列出的版本说明/标定 sidecar。

同一版本中已有 ZIP 和解压目录不重复收录；相机目录里的旧备份 ZIP、未被表引用的 samples 文件、训练日志、模型权重和历史模型专用 PKL 不进入数据发布包。不同版本仍各自独立包含必要载荷，不依赖跨版本软链接。该发布包是可移植数据集，不是原服务器目录的逐字节备份。

原始 Virtual 的 OCC、元数据和 LiDAR 有部分只存在于 ZIP 中；工具直接流式读取，无需预先解压。不上传包含服务器源路径的 `private_plan.json` 或 `files.jsonl`；保留的源数据 sidecar 内容不作改写，公开前仍须复核其来源信息。

## 使用工具

代码：`scripts/modelscope_dataset_release.py`；五版本配置：`configs/modelscope-datasets.json`。

`prepare / pack / restore` 只用 Python 标准库。真正上传需要 Python 3.10+，建议独立虚拟环境安装 `requirements-dataset-release.txt`，不要改动训练环境。客户端固定为官方 [`modelscope-hub==0.5.1`](https://github.com/modelscope/modelscope_hub)。认证使用 SDK 登录配置或在受控终端设置 `MODELSCOPE_API_TOKEN`；不要把 token 放进代码、配置、日志或对话。

```bash
# 新准备目录；不会改动源数据，也不会传输到 ModelScope。
python3 scripts/modelscope_dataset_release.py prepare \
  --config configs/modelscope-datasets.json \
  --source-parent /path/to/project/datasets \
  --output /path/to/project/dataset-releases/<new-release>/prepared

# 每个版本使用独立 cache。每次仅生成一片，至少预留 4 GiB + 512 MiB。
python3 scripts/modelscope_dataset_release.py pack \
  --dataset-dir <prepared>/<dataset> --shard 1 --cache <cache>/<dataset>

# 默认预演，不联网、不上传；明确开始上传时才添加 --execute。
python3 scripts/modelscope_dataset_release.py upload \
  --dataset-dir <prepared>/<dataset> --archive <cache>/<dataset>/part-000001.tar

# 全部分片上传并核验后再执行；默认仍是预演。
python3 scripts/modelscope_dataset_release.py finalize --dataset-dir <prepared>/<dataset>

# 下载本版本的 completion.json 和全部 archives 后，恢复到不存在的新目录。
python3 scripts/modelscope_dataset_release.py restore \
  --package <download>/<dataset> --output <new-dataset-root>
```

实际执行上传时，对 `upload` 和 `finalize` 加 `--execute`。`upload` 核对源清单、tar 的 SHA-256、远端大小与 SHA-256；遇到非私有仓库、权限不足、校验值不明或同路径不同内容都会停止。已验证的相同分片可跳过；不承诺中断分片内部的断点续传。所有分片到齐后，`finalize` 上传数据说明并最后发布 `completion.json`。

元数据刚提交后，下载接口可能短暂返回 `NotExistError`。收尾回读会在 2、5、15、30 秒后最多重试四次，只重试下载，不重新提交文件；权限错误、校验不一致或持续不可读仍会停止，不跳过验收。

单片命令保留缓存。批量上传使用 `scripts/modelscope_dataset_upload.py`，顺序打包并上传五个版本；加 `--discard-verified-cache` 才会在远端大小、SHA-256 和本地上传凭证一致后删除本次生成的 tar，保留原始数据、清单和凭证。当前计划为 333 个分片，约 1.29 TiB。

```bash
# 使用已准备的清单；先真实上传一片，验证权限、配额与大文件传输。
python3 scripts/modelscope_dataset_upload.py \
  --ready <prepared> --cache <cache> --state <release>/upload-status.json \
  --execute --discard-verified-cache --max-shards 1

# 首片成功后移除 --max-shards 1，沿用其余参数继续整批上传。
# 再次执行时复核已完成分片的远端大小和哈希，不重复上传相同内容。
```

批量工具使用独占锁防止重复 worker，并记录当前版本、分片、阶段及已验证字节数。只有全部版本的分片与发布元数据都验证通过，整体状态才为 `complete`；进程启动或认证成功不等于上传完成。认证文件必须留在发布目录外，不得打入数据包或日志；在远端保存可复用凭证需单独授权。

本次授权的服务器临时登录可加 `--remove-cookie-on-complete "$MODELSCOPE_HOME/credentials/cookies"`。工具仅在五个版本全部核验完成后删除这一文件；失败或首片试传结束时保留，供继续上传。它不会删除其他 SDK 账号凭证；指定路径须与显式设置的 `MODELSCOPE_HOME` 一致，并使用 `0600` 权限。

## 当前验证范围

准备阶段检查表计数、相机记录/尺寸字段、split 分区、引用文件存在性、载荷大小和分片布局；不重复跑训练、全量图像解码或全量载荷哈希。全量哈希在正式打包时计算，解包前再次校验。

单元测试覆盖目录/ZIP/嵌套 LiDAR ZIP、多分片还原、源变更拒绝、私有可见性检查、远端冲突拒绝、路径穿越防护、批量续传及已验证缓存回收；上传行为使用模拟客户端测试，不等于真实大文件上传通过。已存在的 devkit 验证记录是源版本的历史验证，不等于下载后再次验证通过。

数据许可及再分发授权仍待确认，不能用代码仓库许可证代替数据许可证。在授权、隐私处理和拟公开范围明确前，保持私有。
