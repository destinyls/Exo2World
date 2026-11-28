# Occupancy Prediction 候选模型与 Benchmark 调研

调研日期：2026-10-21。范围：自动驾驶场景，重点服务于 GenieDrive 的 GT-only / GT+Virtual 对照实验。

本文核对作者论文、项目主页和公开代码说明，整理了 **45 个候选条目**，其中包含同一方法的版本，以及不同任务的扩展候选，不代表 45 个彼此独立、可以直接横向比较的模型。另列两个可叠加组件。公开代码状态是本次访问时的状态；未安装这些仓库、未运行 GPU/HCU 实验，也未验证全部权重下载链接。

**结论：优先建立 camera-only、闭集语义、当前时刻 3D occupancy benchmark。建议首批 FlashOcc、TPVFormer、SurroundOcc、COTR、OPUS、GaussianFormer-2；扩充时优先 ALOcc、GDFusion 和 GaussianWorld。** 该顺序是结合现有数据与工程条件的判断，不是当前数据集上的精度排名。

## 1. 先区分任务

| 任务 | 输入与输出 | 对本项目的意义 |
| --- | --- | --- |
| 当前时刻 3D Semantic Occupancy Prediction | 当前/历史相机图像，预测当前 3D 体素的占用及语义 | 主实验：检验生成 RGB 配合 Virtual OCC 监督能否改善真实场景感知 |
| Semantic Scene Completion，SSC | 常见为单目或前向相机，补全可见及遮挡区域 | 可作为单相机子实验；不能直接当成四相机环视结果 |
| Panoptic Occupancy | 在语义占据之外预测实例身份 | 需要体素级实例标识，只有语义标签不够 |
| Occupancy Flow | 占据与场景运动/速度 | 需要与 OCC 对齐的时序运动监督；不能用 ego_pose 代替所有物体运动 |
| 4D Occupancy Forecasting | 利用过去观测预测未来占据 | 回答未来预测问题，不能与当前时刻重建 mIoU 混排 |
| 自监督/2D 监督 Occupancy | 用视频、位姿、深度或二维语义学习三维占据 | 可研究降低 3D 标注依赖，但监督条件与主实验不同 |
| 开放词汇 Occupancy | 输出可通过文本检索的三维语义特征 | 适合长尾类别与开放集研究，不是普通闭集 mIoU 的直接替代 |

任务区分参考：[Occ3D](https://github.com/Tsinghua-MARS-Lab/Occ3D)、[Cam4DOcc](https://github.com/haomo-ai/Cam4DOcc)、[SelfOcc](https://github.com/huang-yh/SelfOcc)、[POP-3D](https://github.com/vobecant/POP3D)。Occ3D、OpenOccupancy、UniOcc 等首先是数据/评测体系，不能把名称直接当成一个预测模型。

## 2. 多相机监督式主候选

“优先”表示优先考虑接入；“补充”表示已有代表模型后再扩展。相机输入并不保证训练完全不使用 LiDAR 派生的深度/标签，必须按配置分别记录。表中接入风险为工程判断。

| # | 模型/版本及原始来源 | 年份/公开情况 | 核心路线 | 建议与主要接入问题 |
| --- | --- | --- | --- | --- |
| 1 | [BEVDet-Occ](https://github.com/HuangJunJie2017/BEVDet) | BEVDet 官方 occupancy 配置与实现 | BEV 特征预测体素占据 | 优先基线；可借鉴现有 BEVDet 数据处理，但检测 head 不能直接充当 occupancy head |
| 2 | [BEVDet-Occ-4D-Stereo](https://github.com/HuangJunJie2017/BEVDet/blob/dev3.0/configs/bevdet_occ/bevdet-occ-r50-4d-stereo-24e.py) | 官方时序/立体 occupancy 配置 | 时序立体深度与 BEV 融合 | 适合与单帧 BEVDet-Occ 做时序对照；需准确的相邻帧位姿、时间间隔与深度监督定义，不混称为另一仓库的 BEVStereo 原版 |
| 3 | [FlashOcc](https://github.com/Yzichen/FlashOCC) | 2023；训练代码已发布 | Channel-to-Height，将 BEV 通道组织为高度维 | **首批**；效率基线，先验证 BEV pooling 和梯度，再测原分辨率吞吐 |
| 4 | [FlashOCCV2](https://github.com/Yzichen/FlashOCC) | 2024；同仓库已发布版本 | FlashOcc 的增强实现 | 补充；与原版固定 commit/config，不能把两个版本混成同一实验 |
| 5 | [TPVFormer](https://github.com/wzzheng/TPVFormer) | CVPR 2023；代码公开 | 三个正交平面表达 3D 场景 | **首批**；有代表性的 TPV 表达。原始稀疏点监督与 dense OCC 适配要区分，预训练来源也需固定 |
| 6 | [SurroundOcc](https://github.com/weiyithu/SurroundOcc) | ICCV 2023；代码、数据构建与私有数据说明公开 | 多尺度图像到 3D 体素重建 | **首批**；经典 dense 基线，便于展示三维结构；高分辨率体素特征的显存风险较高 |
| 7 | [OccFormer](https://github.com/zhangyp15/OccFormer) | ICCV 2023；代码公开 | 双路径 Transformer 与 3D mask 解码 | 补充；适合研究空间上下文和类别不均衡，解码与标签适配工作量较大 |
| 8 | [CTF-Occ](https://github.com/Tsinghua-MARS-Lab/Occ3D) | NeurIPS 2023 benchmark；官方公告已发布模型/基线 | Coarse-to-Fine occupancy | 历史基线；落地前固定具体代码入口，不能用 Occ3D 数据目录替代模型实现 |
| 9 | [FB-OCC](https://github.com/NVlabs/FB-BEV) | 2023；FB-BEV/FB-OCC 官方仓库 | Forward/Backward view transformation | 优先扩展；适合与已有 BEVDepth 系列经验衔接，需控制时序长度和预训练 |
| 10 | [COTR](https://github.com/NotACracker/COTR) | CVPR 2024；训练/评测实现公开 | Compact occupancy 与分组 mask 解码 | **首批**；补充紧凑体素/查询路线，检查 view transformation、mask 监督及显存 |
| 11 | [PanoOcc](https://github.com/Robertwyq/PanoOcc) | CVPR 2024；支持 Occ3D occupancy 模式 | 统一 voxel 表达与时空融合 | 优先扩展；先使用 semantic occupancy 模式，panoptic 与 flow 不应默认已具备数据条件 |
| 12 | [CVT-Occ](https://github.com/Tsinghua-MARS-Lab/CVT-Occ) | ECCV 2024；代码公开 | 利用历史几何对应构建 cost volume | 补充；公开主实验为 Occ3D-Waymo，迁入本项目需重新适配相机、类别和标注 |
| 13 | [ViewFormer](https://github.com/ViewFormerOcc/ViewFormer-Occ) | ECCV 2024；代码公开 | View-guided attention 与 streaming temporal attention | 优先时序扩展；必须正确管理历史状态、序列边界和自定义 attention 算子 |
| 14 | [FastOcc](https://arxiv.org/abs/2403.02710) | 2024 论文已核实；本次未核实到官方训练仓库 | 融合 2D BEV 与 perspective-view 特征 | 论文候选；暂不列入可直接部署清单，不能仅凭名称中的 Fast 推断训练更快 |

BEVDet 路线的 occupancy 配置还可在 [FlashOcc 的对照配置](https://github.com/Yzichen/FlashOCC)与 [OccStudio](https://github.com/cdb342/OccStudio)交叉核对。选定某一实现后固定版本，不把不同仓库的增强配置混为同一个官方基线。

## 3. 稀疏、Gaussian 与较新模型

| # | 模型/版本及原始来源 | 年份/公开情况 | 核心路线 | 建议与主要接入问题 |
| --- | --- | --- | --- | --- |
| 15 | [SparseOcc，MCG-NJU](https://github.com/MCG-NJU/SparseOcc) | ECCV 2024；代码、权重公开 | Fully sparse occupancy 与稀疏查询 | 优先；RayIoU 很适合补充几何评测。v1.0/v1.1 与 semantic/panoptic 配置必须区分 |
| 16 | [SparseOcc，VISION-SJTU](https://github.com/VISION-SJTU/SparseOcc) | CVPR 2024；代码公开 | Sparse latent representation、稀疏体素处理 | 补充；与上一项是不同论文和实现，稀疏卷积带来额外后端适配风险 |
| 17 | [OPUS](https://github.com/jbwang1997/OPUS) | NeurIPS 2024；代码、权重公开 | 用稀疏集合预测占用位置和类别 | **首批**；与 dense/TPV 形成架构互补，需核查点集合 loss、匹配及采样算子 |
| 18 | [OPUS-V2](https://github.com/jbwang1997/OPUS) | 2026 年已发布代码和模型 | 连续预测到离散体素的映射 | 较新优先扩展；固定 V2/CD 或 DCD 配置。主实验排除 future-image、LiDAR-fusion 变体 |
| 19 | [GaussianFormer](https://github.com/huang-yh/GaussianFormer) | ECCV 2024；代码公开 | 语义 3D Gaussian 作为稀疏场景表示 | 优先；有表达多样性价值，但 Gaussian aggregation 等算子需单独验证 |
| 20 | [GaussianFormer-2](https://github.com/huang-yh/GaussianFormer) | CVPR 2025；同仓库发布 | 概率 Gaussian 叠加与分布式初始化 | **首批**；可优先于第一代，只保留第一代作为后续版本对照 |
| 21 | [GaussianWorld](https://github.com/zuosc19/GaussianWorld) | CVPR 2025；训练/评测公开 | 维护 Gaussian 状态进行 streaming occupancy | 优先时序扩展；当前视觉参与更新，不能等同于无未来图像的纯未来预测实验 |
| 22 | [ALOcc](https://github.com/cdb342/OccStudio) | ICCV 2025；作者框架列入模型库 | Adaptive lifting、卷积式 occupancy 建模 | **优先扩展**；可与 BEV 路线共用一部分数据工具，不能据此假设所有底层算子已适配 HCU |
| 23 | [GDFusion](https://github.com/cdb342/OccStudio) | CVPR 2025；作者框架列入模型库 | 从统一梯度下降视角设计时序融合 | **优先扩展**；适合检验多帧合成 RGB 的价值，需与单帧收益区分 |
| 24 | [STCOcc](https://github.com/lzzzzzm/STCOcc) | CVPR 2025；代码及两类配置公开 | Sparse spatial-temporal cascade，occupancy/flow | 第二批；可先用 Occ3D occupancy 配置，有可信 flow 标签后再研究 flow |
| 25 | [SuperOcc](https://github.com/Yzichen/SuperOcc) | 2026 预印本；代码、权重已发布 | Superquadric 表达、视角/对象时序建模 | 前沿候选；不是 Gaussian 的别名，superquadric-to-voxel 算子需独立适配 |
| 26 | [SPOT-Occ](https://github.com/chensuzeyu/SpotOcc) | 2026 预印本；代码与运行说明公开 | Prototype-guided sparse occupancy Transformer | 前沿候选；优先验证其稀疏表示、监督和本项目标签的兼容性 |

注意三组容易混淆的名称：两篇 **SparseOcc** 不同；Occupancy **COTR** 不是图像匹配 COTR；Occupancy **ViewFormer** 不是同名新视角合成项目。GaussianFormer 的学习式占据网络也不等于现有 `occ_render` 的 Gaussian Condition 渲染器。

较新实现并不自动更适合首批实验。尤其 [OPUS 官方仓库](https://github.com/jbwang1997/OPUS)同时包含 V2、Fusion 和使用未来输入的离线配置，必须选出因果 camera-only 配置，再与其他模型比较。

## 4. 二维监督、自监督和开放词汇

这些模型可以回答“Virtual 是否有助于低标注成本的 3D 学习”，但不建议与全 3D 监督主表混在一起。

| # | 模型及原始来源 | 公开情况 | 监督/表达特点 | 本项目适用性 |
| --- | --- | --- | --- | --- |
| 27 | [RenderOcc](https://github.com/pmj110119/RenderOcc) | ICRA 2024；训练/评测公开 | 通过 2D 语义和深度渲染监督 3D volume | 二维监督对照。不是完全无标签；其早期版本叫 UniOcc，与 2025 UniOcc benchmark 不同 |
| 28 | [SelfOcc](https://github.com/huang-yh/SelfOcc) | CVPR 2024；代码公开 | 视频/位姿约束，SDF 与可微渲染；语义可引入二维分割器 | 自监督首选候选；生成视频的光度一致性不能默认等同真实传感器视频 |
| 29 | [OccNeRF](https://github.com/LinShan-Bin/OccNeRF) | 2023 初版、TIP 2025；代码公开 | 多相机光度监督，语义使用预训练二维模型 | 可做 LiDAR-free 研究；原仓库完整训练配置注明较高显存需求，不能归为轻量路线 |
| 30 | [GaussianOcc](https://github.com/GANWANSHUI/GaussianOcc) | ICCV 2025；官方明确发布 Stage 2 训练/评测 | Gaussian splatting 的自监督 occupancy | 效率研究候选；不能把 Stage 2 代码发布解释为全部训练阶段已经核验齐全 |
| 31 | [GaussTR](https://github.com/hustvl/GaussTR) | CVPR 2025；代码公开 | 基础模型对齐的 Gaussian Transformer | 可研究预训练特征迁移；依赖 gsplat 与较新 OpenMMLab infos，环境与旧 MMCV1.x 路线不同 |
| 32 | [GSRender](https://github.com/Kamp-Sun/GSRender) | 作者代码及运行说明公开 | Gaussian splatting 支持的二维渲染监督 | 二维监督扩展；核对实际配置的语义/深度来源，不能笼统称“无监督” |
| 33 | [POP-3D](https://github.com/vobecant/POP3D) | NeurIPS 2023；代码公开 | 图像语言特征提升到 3D，支持开放词汇检索 | 开放词汇子任务；文本检索与闭集 semantic mIoU 分开评测 |
| 34 | [VEON](https://github.com/VISION-SJTU/VEON) | ECCV 2024；代码包含复现版及扩展版 | 深度基础模型与视觉语言模型结合 | 开放词汇优先扩展；额外预训练、深度缓存和时序版本必须记录 |

**可叠加组件，不另计为独立主模型：**

- [GaussRender](https://github.com/valeoai/GaussRender)，ICCV 2025：Gaussian rendering 训练方法，可增强既有 occupancy 模型，适合后续固定架构的训练策略消融。不要和上表 GSRender 混淆。
- [Panoptic-FlashOcc](https://github.com/Yzichen/FlashOCC)：同仓库的实例扩展；只有准备好可靠实例级体素监督后才纳入。

## 5. 单相机、点云与多模态候选

| # | 模型及原始来源 | 公开情况 | 主要特点 | 不作为当前主表首选的原因 |
| --- | --- | --- | --- | --- |
| 35 | [MonoScene](https://github.com/astra-vision/MonoScene) | CVPR 2022；代码公开 | 单 RGB 图像的 3D semantic scene completion | 经典单相机基线，主要是前向 SSC；改成环视会改变方法定义 |
| 36 | [VoxFormer](https://github.com/NVlabs/VoxFormer) | CVPR 2023；代码公开 | 深度驱动稀疏 voxel proposal，再稠密补全 | 需预估深度与相应输入约定；不是直接替换四相机 loader 即可 |
| 37 | [Symphonies](https://github.com/hustvl/Symphonies) | CVPR 2024；代码公开 | 利用上下文 instance queries 做 SSC | 适合单相机/实例语义研究；注意 Mask/Depth 预训练及 SemanticKITTI/KITTI-360 协议 |
| 38 | [CONet / OpenOccupancy baselines](https://github.com/JeffWang987/OpenOccupancy) | ICCV 2023；代码、训练说明公开 | Coarse-to-Fine，含 camera/LiDAR/fusion 基线 | Camera 分支可进入主表；LiDAR/fusion 配置应独立，且 OpenOccupancy 标注不同于 Occ3D |
| 39 | [OccMamba](https://github.com/USTCLH/OccMamba) | CVPR 2025；代码公开 | Mamba 与序列化体素表示 | 公开主配置涉及多模态；Mamba、causal-conv、spconv 的 HCU 适配风险较高，不能默认 camera-only |
| 40 | [OccFusion](https://github.com/DanielMing123/OCCFusion) | IEEE TIV 2024；代码公开 | Camera 与 LiDAR/Radar 融合 | 需要真实可用的对应传感器数据；OCC 反投影点不能冒充真实 LiDAR。此项不是同名人体重建项目 |
| 41 | [OccGen](https://occgen-ad.github.io/) | ECCV 2024；论文/主页已核实，本次未核实到官方训练代码 | 条件 diffusion 逐步生成 occupancy；论文含不同模态配置 | 生成式感知有研究价值，暂列论文储备，不承诺立即复现 |

Virtual 有 3D OCC 标签，并不自动意味着它具备独立、无监督信息泄漏的原始 LiDAR/Radar。为了研究“生成 RGB”的价值，第一轮 camera-only 比较更清晰。

## 6. 未来预测、泛化与观察清单

| # | 模型/工作及原始来源 | 公开情况 | 与本项目的关系 |
| --- | --- | --- | --- |
| 42 | [OCFNet，Cam4DOcc](https://github.com/haomo-ai/Cam4DOcc) | CVPR 2024；基线代码与数据说明公开 | Camera-only 未来 occupancy/flow；需要成对未来目标、预测时域及动态目标定义，适合第二阶段 4D benchmark |
| 43 | [OccWorld](https://github.com/wzzheng/OccWorld) | ECCV 2024；训练、评测代码公开 | 历史 OCC 到未来 OCC/ego movement，不是单纯 RGB 到当前 OCC；应独立评价世界模型收益 |
| 44 | [OccAny](https://github.com/valeoai/OccAny) | CVPR 2026；推理及训练说明公开 | 泛化、非受限城市 occupancy；依赖重建/分割基础模型，适合单独的跨域泛化路线，不与普通 R50 监督模型直接归因比较 |
| 45 | [EvOcc](https://github.com/boschresearch/evocc) | CVPR 2025；本次 README 仍为代码待发布 | 证据理论处理标签不确定性，适合参考 unknown/冲突标注设计；当前不能当作已可跑的完整训练仓库 |

其中 GaussianWorld 虽然包含 World 一词，主用途是结合当前图像的 streaming occupancy；OccWorld 才是以历史 OCC 推演未来的另一类任务。两者的结果不应合并。

## 7. 推荐的实验组合

### 7.1 最小而有代表性的六模型

| 模型 | 在论文中的角色 | 接入成本预估 | 主要风险 |
| --- | --- | --- | --- |
| FlashOcc | 高效 BEV 基线 | 相对较低 | BEV pooling、相机数量、depth supervision、通道/高度映射 |
| TPVFormer | TPV 表达基线 | 中 | 稀疏/稠密监督切换，attention 算子，预训练来源 |
| SurroundOcc | 经典 dense occupancy | 中到高 | 3D volume 显存、标签边界和多尺度监督 |
| COTR | 紧凑 occupancy / mask 方法 | 中到高 | Decoder、mask 类别映射、匹配与显存 |
| OPUS | Sparse set prediction | 中到高 | Chamfer/匹配/采样，连续位置离散化 |
| GaussianFormer-2 | Gaussian 表达 | 高 | 自定义 aggregation/稀疏算子、表示到体素的正确性 |

这里的成本是针对当前代码经验与 HCU 环境的相对判断，不是实测工期。可以先部署 FlashOcc，再接 TPVFormer/SurroundOcc，之后验证 OPUS 与 GaussianFormer-2 的关键算子。某个自定义算子暂不可用时，将该模型标记为阻塞，不用改变方法含义的近似实现冒充复现。

### 7.2 扩展到八至十模型

优先增加 **ALOcc、GDFusion**，补充较新的卷积/时序路线；再根据研究重点选 **GaussianWorld** 或 **PanoOcc**。希望更突出 2026 年新方法时，可以用 **OPUS-V2、SuperOcc** 作为补充，而不是把所有版本都当独立架构堆在主表。

若最重视落地速度，可先使用 **BEVDet-Occ / FlashOcc / FB-OCC** 建立公共标签与评测链路。不过这几项架构相关性较高，论文最终还应包含至少一种 sparse-set 和一种 Gaussian/TPV 路线。

## 8. 当前数据能否支撑

### 8.1 已知基础与尚未确认项

本地 [Virtual Condition 文档](virtual-conditions.md)说明原始 Virtual OCC 为 ego-frame、0.1 m、XYZ 数组轴、origin `(-64,-64,-6)`、现有 20 类语义映射；[RGB 数据集构建文档](virtual-rgb-dataset-build.md)规定生成数据使用四相机、10 Hz、1280 x 704 RGB，并保留原生 `gts`。这些是本地代码/文档证据，不是本次对远端数据逐文件验收。

这意味着已经具备“RGB + calibration + ego pose + 3D semantic labels”的有利基础，**但不等于已经拥有可以直接输入任意 Occ3D loader 的数据**。还要确认 GT 与 Virtual 的以下项目一致：

1. 体素类别的真实含义，以及 `free`、`unknown`、`ignore` 的独立定义。
2. 网格范围、分辨率、原点、轴序、体素中心，以及 label 与 ego_pose 的坐标关系。
3. 可见性与有效标注范围；投影进入相机视锥不等于没有被遮挡。
4. 原生 OCC 的生成质量，特别是动态物体跨帧累积是否已补偿，是否有重复/拖影。
5. GT 和 Virtual 的来源场景隔离、切片重叠与生成器训练数据范围，避免同源场景泄漏到测试。

**模型监督应来自三维 `gts/.../labels.npz`，不是二维彩色 OCC Condition。** Condition 渲染中忽略某个 ID，也不意味着 occupancy 训练应照搬为 ignore。原生标签内容和映射必须单独核对。

### 8.2 体素分辨率和图像分辨率是两回事

建议第一轮保持 RGB **1280 x 704**，从原生 0.1 m 标注派生一个统一、只读的 benchmark cache。可以先评估 **0.4 m** 网格的可行性，再设 **0.2 m** 细粒度子实验。该建议不是修改现有数据或已批准实验配置。

同样物理范围下，0.1 m 相比 0.4 m 有 **64 倍体素数**，0.2 m 相比 0.4 m 有 **8 倍体素数**；特征显存与算量不必严格同比，但不适合直接把主流 dense 模型的网格放大到原生尺寸。

不能简单“每四个索引取一个”就宣称完成标签转换。需要按物理坐标定义 coarse voxel，固定语义聚合、空闲/未知优先级，报告细小类别损失。若缩小 ROI，GT 与 Virtual 及所有模型必须一致。保留原始 0.1 m 文件不动。

[Occ3D 官方说明](https://github.com/Tsinghua-MARS-Lab/Occ3D)明确区分 LiDAR 观测与 camera visibility，并在相应评测中使用 camera mask。我们的标签若不具备等价掩码，应声明为自定义协议，不能称为官方 Occ3D 复现成绩。

### 8.3 时间组织

可沿用此前约定的 **10 Hz 原始序列 -> 五个错相位的 2 Hz anchor 流**，保留中间帧为因果历史输入。需要重新核对每个 OCC 模型的时间间隔，不能只把历史长度写成相同数字。

- 固定窗口模型：可以随机抽取当前 anchor，并为其构造同场景且不晚于当前时刻的历史窗口。
- Streaming 模型：必须保留序列顺序和正确的状态 reset；不能把来自不同场景的随机样本连续喂入同一 memory。
- Future forecasting：未来帧只能作为目标，不能进入感知输入或缓存；与当前 occupancy 单独设表。
- 五个相位必须共用原场景的 train/val/test 归属；时间边界不足的样本如何处理需要统一定义。

保留每个模型原有 history-only/no-grad 或全历史梯度策略；如果修改，单独命名和记录，不能作为无关的“效率优化”悄悄改变。

## 9. 建议的公平对照与指标

### 9.1 主实验

每个模型至少包含 GT-only 和 GT+Virtual 两组，从相同初始化出发，在相同真实 GT 测试集评测。相同模型的两组固定图像/体素几何、backbone、batch、时间输入、loss、优化器、训练预算、验证选模和测试协议。

Mixed 可以继续研究按数据规模采样，但应写清真实概率与累计 GT/Virtual 抽取数。**相同总 steps 下按比例替换 GT，与保持 GT 曝光不变再增加 Virtual，是两个不同问题。** 建议将前者作为等计算预算主对照，后者作为少数代表模型的曝光量控制实验，不能把两者合并解释。

不要直接复用现有 3D Detection 的 100K 数字作为已经论证合理的 OCC 预算。先用代表模型确定每步成本、验证收敛区间及可承受候选数，再冻结所有正式组的预算和 scheduler。训练中定期验证；按验证集选模，最后独立测试，不能用测试集调采样率或挑 checkpoint。

不同模型可有原方法所需的结构与合理超参数，但其各自 GT/Mixed 配对必须一致；跨模型尽可能统一预训练资源档位。FCOS3D、nuImages、COCO、深度/分割基础模型不能都写成“ImageNet 预训练”。使用模型官方额外预训练时单列，不与严格受控组混淆。

### 9.2 报告指标

| 维度 | 建议指标 | 注意事项 |
| --- | --- | --- |
| 语义占据 | mIoU、每类 IoU | 固定有效语义类别集合；free/unknown 是否参与必须明确 |
| 几何占据 | Occupied IoU、precision、recall | 区分“填得更多”和“位置更准确”；不使用被 free 类主导的 overall accuracy 作主结论 |
| 表面/深度 | RayIoU，适用时 | 固定射线起点、采样与阈值；先确认标签支持，不用它替代所有三维指标 |
| 长尾/细节 | 行人、骑行者、小物体、不同距离段 | 仅对本数据实际存在、定义可靠的类别做汇总 |
| 时序 | 对齐后的稳定性、动态区域误差 | 静态抖动与真实运动分开；跨帧一致不代表真实几何正确 |
| 效率 | 训练 step 时间、samples/s、峰值显存、推理延迟 | 固定设备、框架、精度、batch、输入和输出几何；包括必要的 voxelization 开销 |
| 其他赛道 | Panoptic PQ/RayPQ、flow 误差、未来各时域 IoU | 只在具有对应监督且单独定义协议时使用 |

[SparseOcc 的 RayIoU 说明](https://github.com/MCG-NJU/SparseOcc)提示，仅看 masked voxel mIoU 可能忽略预测表面变厚等问题。我们的最终结论应同时考虑语义、几何和可视化，而非只选最高的一个百分比。

指标提升统一使用：越大越好时 `(Mixed-GT)/GT`；误差越小越好时 `(GT-Mixed)/GT`。以百分数展示的 IoU 直接相减为**百分点**，不是相对提升百分比；基线为 0 时不计算相对比例。相邻视频帧相关性强，多 seed 或按场景统计比把每帧当独立试验更可靠。

## 10. 环境与代码组织建议

目前不建议为了扩充模型库直接拼接十几个仓库。可以在以后授权实施时增加独立任务目录：

```text
tasks/occupancy_prediction/
  common/       # labels, geometry, temporal infos, sampling, metrics
  flashocc/     # fixed upstream + explicit adapter
  tpvformer/
  surroundocc/
  cotr/
  opus/
  gaussianformer/
```

原有 `video_generation`、`planning`、`detection_3d` 保持不动；模型环境、实验 snapshot、权重和缓存与公共代码分离。上面只是建议目录，本次未创建。

[OccStudio](https://github.com/cdb342/OccStudio)可作为 BEVDetOcc/FB-OCC/ALOcc/GDFusion 的候选公共实现底座，但不能据 README 推断所有配置和自定义算子都兼容现有 HCU。旧 MMCV1.x、GaussTR 的 MMCV2.x 和不同 Gaussian/Mamba 扩展也不应强行装在同一个环境中。

推荐的接入顺序：

1. 验证一个 GT 和一个 Virtual 样本的三维标签、相机投影、网格与掩码，完成公共 loader/evaluator。
2. 用 FlashOcc 跑单卡前后向、小样本拟合与完整小验证，测原分辨率显存和吞吐。
3. 验证八卡保存/恢复、数据覆盖和分布式指标归并，确认结果与既定单卡口径一致。
4. 再分批接入其余架构，关键自定义算子先做小型输出/梯度正确性检查。
5. 协议和预算冻结后才开展正式对照；保留最佳权重、完整恢复状态和评测结果。

公开仓库的“FPS”不能直接用来估计当前训练时间。例如 [FlashOcc](https://github.com/Yzichen/FlashOCC)同时报告不同硬件/后端下的推理数字，TensorRT 推理与 HCU/PyTorch 训练不是一回事。正式实施前还需分别确认上游代码、权重和数据的许可条件。

## 11. 本次边界与最终建议

- 已完成：按原始来源整理 45 个候选条目，区分代码可用性、监督条件、任务方向与接入风险。
- 未完成、也未声称完成：本地安装、HCU 算子验证、四相机改造、权重下载核验或任何模型训练。
- 未修改：已有模型代码、实验配置、原始数据、远端任务、历史结果和 Git 远端。

**建议采用“六个代表架构 + 两个现代扩展”的组合，先证明 Virtual 在受控、真实 GT 测试集上的收益，再扩展到开放词汇和 4D。** 不必一开始追求候选数量最多；广泛候选用于选型，最终主表应有清楚的架构覆盖、统一证据和可解释的预算。
