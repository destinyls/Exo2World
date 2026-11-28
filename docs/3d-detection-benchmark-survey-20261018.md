# 3D Detection Benchmark 选型调研

调研日期：2026-10-18。研究对象是四相机 GT-only 与 GT+Virtual 对照，而不是直接复现官方六相机 nuScenes 排行榜。本报告依据作者论文、官方仓库及关键配置；优先级属于本项目选型建议，不代表已经在灵初 HCU 完成兼容、吞吐或精度验证。本次不修改或启动远端实验。

扩展版说明：原先四模型建议是最小组合，不是完整候选池。第11节新增20个检测候选，第12节列出7条增强路线，第13节补充8个有条件的跨模态候选，第14节给出8模型与12模型的实验组合。不同版本、增强组件和模态分支均显式区分，不把它们合计成独立架构数量。

## 1. 结论：先补齐架构，再追求模型数量

当前 BEVDepth 与 BEVFormer 分别覆盖深度引导的稠密 BEV 和注意力式稠密 BEV。下一步最有价值的是加入稀疏查询和对象级时序模型，回答 Virtual 的收益是否跨架构成立，而不是连续增加多个非常接近 BEVDepth 的变体。

建议顺序：

1. **SparseBEV：首选接入。** 固定多帧窗口便于复用现有时序索引，核心采样存在原生 PyTorch 回退路径，适合作为 HCU 上的优先候选。
2. **StreamPETR：首选主表模型。** 对象级流式记忆与已有两类模型互补，且作者提供 ImageNet R50 配方；主要成本是时序 sampler、记忆隔离和辅助 2D 监督。
3. **Sparse4D v3：强补充。** 稀疏实例递归与现有 SparseDrive 基础设施有复用潜力，但仍需处理专用聚合算子、训练深度监督及 temporal denoising。
4. **PETR：低时序复杂度的单帧对照。** 用于区分外观增强收益与时序一致性收益；预算有限时可与第三项二选一。
5. **PQR3D：2026 年方法探索。** 固定窗口设计有吸引力，但发布较新、默认 nuImages 初始化，先做小规模资格验证，不取代成熟主基线。

论文的紧凑组合建议为 **BEVDepth + BEVFormer + SparseBEV + StreamPETR**，有余力再增加 Sparse4D v3。若主要担忧流式接入成本，则先做 SparseBEV + PETR。以上是建议，不是已获授权的训练队列。

## 2. 与当前数据和协议的关系

本地依据：[五相位重训方案](detection-five-phase-retraining-plan.md)、[通用检测接口](../tasks/detection_3d/common/README.md)。

| 项目 | 本项目约束 | 选型影响 |
| --- | --- | --- |
| 相机 | FRONT / RIGHT / LEFT / BACK 四路物理相机 | 不能用复制图片或全黑图片冒充官方六路；必须更新投影、camera embedding 和 mask |
| 图像 | 源 RGB 为 1280×704；当前检测输入缩放为 800×440，底部 pad 至 800×448 | 官方 704×256 等配置不能直接视为相同输入；resize/crop 后必须同步更新内参 |
| 时序 | 81 帧、10Hz；五个交错的 2Hz 监督相位 | 2Hz 关键帧负责当前监督，10Hz 中间帧只提供历史输入；不能按相邻 infos 下标猜时间间隔 |
| 数据量 | GT train 10,368；Virtual train 43,011；GT val 1,620；GT test 2,754 anchors | 不能混用旧的 phase0 验证/测试数量；多相位帧不是独立场景 |
| 初始化 | 现行检测对照使用 ImageNet R50，不引入 nuScenes 检测权重 | nuImages、FCOS3D、DD3D、EVA02 等默认配置须另立外部预训练组，或改成受控初始化并标明适配 |
| 指标 | 十类 mAP、逐类 AP、mATE / mASE / mAOE / mAVE | 无完整属性标签，不报告官方 NDS / mAAE；不能将本项目 mAP 与官方榜单直接比较 |
| 当前计算对照 | 同一模型 GT-only 与 Mixed 相同更新预算、batch；Mixed 精确 1:1 | 检验替换一半 GT 抽样的效果，不等于保持 GT 曝光不变再额外添加 Virtual |

**两条评测路线必须分清：**

- 共同上下文路线：各模型使用明确的、匹配的因果历史窗口。接入和逐帧分布式评测较简单，但属于自定义模型适配。
- 模型原生时序路线：保留各模型原生窗口或递归记忆，在每个模型内部严格配对 GT/Mixed。更接近原方法，但跨模型性能同时受到历史长度影响。

当前三时刻 t−0.5s、t−0.1s、t 的设置不能不加说明地套到官方 8/9 帧模型。窗口匹配与忠实复现不能同时默认成立。无需为本次选型改动正在运行的正式协议。

## 3. 候选模型总览

下表“接入成本”为基于代码结构的判断，不是已实测人天或训练时间。“Camera-only”描述推理模态，不保证训练不使用 LiDAR 深度、2D 框或额外任务监督。

| 模型 | 主要范式 | 新增研究价值 | 主要接入成本 | 建议定位 |
| --- | --- | --- | --- | --- |
| [SparseBEV](https://github.com/MCG-NJU/SparseBEV) | 多帧自适应稀疏采样 | 稠密 BEV 之外的固定窗口基线 | 原生 8 帧、默认 nuImages、采样与旧 MMCV 兼容 | P0：优先 |
| [StreamPETR](https://github.com/exiawsh/StreamPETR) | 对象查询流式传播 | 检验合成视频的时序与运动信息 | 顺序采样、query memory、当前帧辅助 2D 标签 | P0：优先 |
| [Sparse4D v3](https://github.com/HorizonRobotics/Sparse4D) | 稀疏实例递归融合 | 与 SparseDrive 系列建立检测层面的联系 | 聚合算子、训练深度、anchors、temporal DN | P1：强补充 |
| [PETR / PETRv2](https://github.com/megvii-research/PETR) | 位置编码查询；单帧 / 时序 | 单帧外观与时序收益分离 | 旧环境、部分 DCN / 任务预训练配置 | P1：优先选单帧 PETR |
| [PQR3D](https://github.com/huiyegit/PQR3D) | 参考条件窗口内查询细化 | 2026 年近期方法、无全局流式记忆路线 | 原生 9 帧、2D 辅助损失、默认 nuImages、新发布代码 | P1：探索性 pilot |
| [RayDN](https://github.com/LiewFeng/RayDN) | StreamPETR + 射线深度去噪 | 在同一稀疏框架内考察更强训练策略 | 继承 StreamPETR 适配；默认 nuImages | P2：StreamPETR 之后 |
| [BEVDet / BEVDet4D](https://github.com/HuangJunJie2017/BEVDet) | LSS / 时序稠密 BEV | 深度监督、时序模块的诊断对照 | BEVPoolv2、CBGS 与当前采样的冲突 | P2：消融价值大于架构扩展 |
| [BEVStereo](https://github.com/Megvii-BaseDetection/BEVDepth) | 时序立体深度 | 检验虚拟视频的几何一致性 | 深度监督、相邻帧位姿和立体基线 | P2：几何专项 |
| [BEVNeXt](https://github.com/woxihuanjiangguo/BEVNeXt) | 强化稠密 BEV、长时序 | CVPR 2024 强稠密基线 | 两阶段训练、长时序吞吐与总预算核算 | P2：加强主表时考虑 |
| [SOLOFusion](https://github.com/Divadi/SOLOFusion) | 长短期时序融合 | 长历史是否放大或削弱 Virtual 收益 | 两阶段、历史边界、官方单卡 batch1 推理限制 | P2：后续专项 |
| [Fast-BEV](https://github.com/Sense-GVT/Fast-BEV) | 高效视图转换与 BEV | 精度以外的效率维度 | 旧环境、nuImages 初始化、推理优化不能代替训练提速验证 | P2：效率附表 |
| [MatrixVT](https://github.com/Megvii-BaseDetection/BEVDepth) | 矩阵化视图转换 | HCU 算子可移植性与工程消融 | 是可替换组件，不是完整独立架构；其他模块仍需验证 | 工程备选 |
| [DETR3D](https://github.com/WangYueFt/detr3d) | 单帧 3D-to-2D 查询 | 经典历史参照 | 官方主模型为 R101-DCN，统一 R50 后属自定义配方 | 预算充裕再加 |

## 4. 重点模型分析

### 4.1 SparseBEV：当前接入收益最均衡

SparseBEV 的价值是用少量查询在多视角、多尺度、多帧特征中自适应取样，补齐现有稠密 BEV 之外的检测范式。其官方 R50 配置使用 8 帧；改成现行三时刻窗口会改变模型配方，不能沿用作者成绩。默认初始化为 nuImages，需要为当前主实验单独定义 ImageNet R50 路线。[作者配置](https://github.com/MCG-NJU/SparseBEV/blob/main/configs/r50_nuimg_704x256.py)

对灵初最有利的具体证据是：采样 wrapper 在 CUDA 扩展不可用时调用基于 `grid_sample` 的原生 PyTorch 实现。这减少了一项专用算子移植风险，但**不保证 HCU 的 grid_sample 梯度、其他 MMCV 算子和完整训练均兼容**，也不保证更快。[采样实现](https://github.com/MCG-NJU/SparseBEV/blob/main/models/csrc/wrapper.py)

建议先验证四相机、8 帧因果窗口及梯度，再比较 PyTorch 与可用原生算子路径。它最适合优先完成成对实验，而不是直接承诺“兼容且高效”。

### 4.2 StreamPETR：最值得加入论文主表的时序稀疏模型

StreamPETR 以对象查询维护时序信息。作者提供 ImageNet R50 配方，有利于与现有初始化约束衔接；官方 FPS 采用六相机 RTX3090、FP32、无 FlashAttention，不能外推为本项目四相机 HCU 的训练速度。[官方结果与计时说明](https://github.com/exiawsh/StreamPETR)

实际配置同时包含 FocalHead 的 2D 分类、框、中心等辅助监督，并使用顺序 sampler、`prev_exists`、真实时间戳和 ego pose。它不是将 `num_cams=6` 改成 4 就能接入的普通逐帧 detector。[ImageNet R50 配置](https://github.com/exiawsh/StreamPETR/blob/main/projects/configs/StreamPETR/stream_petr_r50_flash_704_bs2_seq_90e.py)

有两种合理方式：

- 保留原生流式：每个 batch lane 维持同 scene/phase 的顺序流，GT 与 Virtual 分别维护状态，切换即 reset；需要新的采样和恢复规则。
- 固定窗口适配：每个 anchor 从明确过去窗口 warm-up memory，再只计算当前检测监督。容易与现行接口对齐，但必须称为 StreamPETR 的固定窗口适配版。

当前帧 2D 辅助标签可由可见 3D 框和物理标定按固定规则投影生成，但遮挡、裁剪、截断以及有效目标规则须在两组一致；它们是派生监督，不是额外人工 2D 标注。历史输入不应暗中加载检测标签。FlashAttention 为可选依赖，但替换后仍需数值和吞吐验证。[安装说明](https://github.com/exiawsh/StreamPETR/blob/main/docs/setup.md)

### 4.3 Sparse4D v3：强基线，但要完整计算训练信息来源

该模型适合考察稀疏实例递归融合。官方仓库给出 ImageNet R50、704×256 配方以及权重和日志，便于形成可追溯基线。[官方仓库](https://github.com/HorizonRobotics/Sparse4D)

关键配置包含专用 deformable aggregation、显式六相机 embedding、LiDAR 点投影产生的深度辅助监督、K-means 初始 anchors，以及 temporal denoising。**不能把仅图像推理误写成仅图像训练。** Temporal DN 的历史标签派生状态也必须与本项目“历史不带监督标签”的定义核对，不能静默引入。[R50 配置](https://github.com/HorizonRobotics/Sparse4D/blob/main/projects/configs/sparse4dv3_temporal_r50_1x8_bs6_256x704.py)

拟合 anchors 只能用训练域，不能下载含未知数据来源的上游拟合文件。若目标是隔离 RGB 数据收益，优先两组共享仅 GT train 拟合的 anchors；若按各自训练域拟合，需说明该比较同时改变了 anchor 先验。[官方准备流程](https://github.com/HorizonRobotics/Sparse4D/blob/main/docs/quick_start.md)

本地 SparseDrive 已有数据、恢复和部分聚合算子基础设施，可作为移植起点；这是工程复用推断，不代表 Sparse4D v3 已完成 HCU 部署，也不保证两者二进制/API 相同。

### 4.4 PETR：回答“生成图像本身是否有帮助”

单帧 PETR 不依赖跨帧状态，适合作为检测主表的低时序复杂度对照：若单帧和时序模型都获益，可以更有力地支持跨检测范式的有效性；若只有单帧受益，则应进一步检查时序几何与运动连续性。这是研究假设，不预设结果。

PETRv2 增加时序建模，可作为后续升级，但与 StreamPETR 同时加入时的新增信息可能小于增加单帧 PETR。官方仓库的 R50-DCN、VoVNet 和 DD3D 等配方需区分，不能混用骨干或任务预训练。检测分支与地图分割分支也应分开，不必默认引入 HD Map。[官方代码与配置](https://github.com/megvii-research/PETR)

### 4.5 PQR3D：值得关注，但先作为近期方法验证

截至调研日，作者已发布 2026 年 9 月预印本、代码、R50 配置、权重和日志链接。其窗口内查询细化无需长期持有全局流式 memory，理论上更容易支持独立 anchor 推理。这里未核实会议录用状态，按预印本报告。[论文](https://arxiv.org/abs/2609.32163)、[作者仓库](https://github.com/huiyegit/PQR3D)

默认 R50 使用 9 帧、nuImages 初始化及 FocalHead 类 2D 辅助损失，仍然需要适配相机布局、过去帧选择和派生标签；不能视为与当前输入合同直接相同。尤其不能将带 `trainval_future` 的大模型配置带入在线因果评测。[R50 配置](https://github.com/huiyegit/PQR3D/blob/main/configs/r50_nuimg_704x256.py)

适合在成熟基线之后增加方法新颖性证据。较新的发布时间是复现风险提示，不是代码一定不稳定的证据。

### 4.6 BEVNeXt、BEVStereo、RayDN：有针对性的扩展

- **BEVNeXt，CVPR 2024：** 官方有从 ImageNet 开始的两阶段 R50 配方；先单帧 warm-up，再训练长时序模型，第二阶段还更换部分模块。作者提示滑窗历史读取较慢并建议 16 卡。若加入，必须将两阶段都计入成对预算，不能只报第二阶段“相同步数”。[作者代码](https://github.com/woxihuanjiangguo/BEVNeXt)
- **BEVStereo，AAAI 2023：** 适合检测 Virtual 的多帧几何是否真的有益，但训练仍需深度监督；静止车辆片段的时序立体基线小，收益不能保证。官方与 BEVDepth 共用代码体系，属于几何专项而非最高架构增量。[作者代码](https://github.com/Megvii-BaseDetection/BEVDepth)
- **RayDN，ECCV 2024：** 基于 StreamPETR 的射线深度去噪，适合作为接通 StreamPETR 后的训练策略扩展；默认 R50 结果使用 nuImages，不能与 ImageNet R50 无条件比较。[作者代码](https://github.com/LiewFeng/RayDN)

### 4.7 效率方向：Fast-BEV 与 MatrixVT

Fast-BEV 有公开实现和优化推理方案，适合增加精度/延迟维度；但 CUDA/TensorRT 的推理优化不是 HCU 训练加速证据，默认预训练和旧 OpenMMLab 环境也需适配。[官方代码](https://github.com/Sense-GVT/Fast-BEV)

MatrixVT 的视图转换以矩阵运算实现，作者明确强调该组件不依赖定制算子，值得作为 HCU 工程备选。完整模型仍继承其他深度和检测模块，不能据此宣称“全模型无定制算子”，也不能用它直接解释或修复此前深度 DCN 的长期优化不稳定。[组件实现](https://github.com/Megvii-BaseDetection/BEVDepth/blob/main/bevdepth/layers/backbones/matrixvt.py)

## 5. 官方成绩参考：只用于判断基线强度

以下是作者仓库列出的官方 nuScenes 验证结果，不是本项目成绩，不构成严格横向排名。六相机、骨干细节、预训练、分辨率、CBGS、EMA、历史长度和训练预算不同；NDS 仅保留为来源信息，本项目不应照搬计算。

| 模型 / 官方配置 | 初始化或关键差异 | mAP (%) | NDS (%) | 来源 |
| --- | --- | ---: | ---: | --- |
| StreamPETR R50 / 90ep | ImageNet | 43.2 | 53.7 | [官方结果](https://github.com/exiawsh/StreamPETR#results-on-nuscenes-val-set) |
| Sparse4D v3 R50 | ImageNet | 46.46 | 56.37 | [官方 README](https://github.com/HorizonRobotics/Sparse4D) |
| SparseBEV R50 / 24ep | nuImages | 未在该 README 同表给出 | 55.6 | [官方结果](https://github.com/MCG-NJU/SparseBEV) |
| PQR3D R50 / 24ep | nuImages | 未在该 README 同表给出 | 58.2 | [官方结果](https://github.com/huiyegit/PQR3D) |
| RayDN R50 / 60ep | nuImages | 47.1 | 56.1 | [官方结果](https://github.com/LiewFeng/RayDN) |
| PETR R50-p4 | DCN，1408×512 | 31.70 | 36.7 | [官方结果](https://github.com/megvii-research/PETR) |
| BEVDet R50 | CBGS | 31.3 | 39.8 | [官方 dev3.0 结果](https://github.com/HuangJunJie2017/BEVDet/tree/dev3.0) |
| BEVStereo R50 / key+key | 无 EMA、无 CBGS | 34.56 | 45.16 | [官方结果](https://github.com/Megvii-BaseDetection/BEVDepth#benchmark) |
| SOLOFusion R50 | 无 CBGS | 40.6 | 49.7 | [官方结果](https://github.com/Divadi/SOLOFusion) |
| BEVNeXt R50 / Stage2 | 自身 ImageNet Stage1 初始化链路 | 43.7 | 54.8 | [官方结果](https://github.com/woxihuanjiangguo/BEVNeXt#model-zoo) |

Sparse4D 配置文件头与 README 的末位小数存在轻微差异，此处固定引用 README。PQR3D / SparseBEV 不用其他模型或大骨干的 mAP 填补空缺。公开权重与日志链接存在，不等于本次已下载并重跑验证。

## 6. 暂不作为第一批主 Benchmark 的候选

| 方法 | 暂缓原因 | 合理后续用途 |
| --- | --- | --- |
| Far3D，AAAI 2024 | 官方仓库明确只提供 Argoverse 2 完整流程，nuScenes 模型需移植到 StreamPETR；长距优势还受本项目有效标注距离限制 | StreamPETR 完成后再做远距专项；[作者说明](https://github.com/megvii-research/Far3D) |
| HENet / HENet++ | 多任务、额外数据和依赖更复杂；HENet++ 不能当作纯检测配置；项目声明商业用途需授权 | 多任务研究或单独许可证评估后的扩展；[作者说明](https://github.com/VDIGPKU/HENet) |
| DualViewDistill | 官方 README 仍声明论文录用后发布代码，本次未核实完整可训练发布包 | 跟踪代码发布，不拿榜单分数替代可复现性；[作者仓库](https://github.com/robot-learning-freiburg/dualviewdistill) |
| SOLOFusion 原生长时序 | 官方推理文档限制单 GPU、batch1，序列 sampler 的分布式评测需额外改造；并非模型理论上不能多卡 | 后续做 scene 级分片与长历史专项；[作者说明](https://github.com/Divadi/SOLOFusion) |
| LiDAR-only / LiDAR-camera fusion | 当前主要研究变量是生成 RGB，不能默认 Virtual LiDAR 的回波、噪声、强度和 sweeps 已具备同等真实性 | 先单独定义生成点云验证，再研究跨模态，而不是混进当前纯视觉主表 |

对于最新榜单条目，应分别核实论文、完整训练配置和公开代码。不能只因年份更近或分数更高，就默认它比成熟可复现方法更适合当前实验。

## 7. 接入时真正会改变结论的六个问题

### 7.1 顺序流与 1:1 采样不能各自独立设置

SparseBEV 等显式窗口模型可以保留 anchor 级 cycle sampling。StreamPETR / Sparse4D 原生流式训练则要求 batch lane 顺序和缓存状态一致。Mixed 即使每步仍为 4GT+4Virtual，也需定义每域如何轮遍、序列尾部如何处理、五相位如何 reset，并把 sampler 与 memory 一起保存。不能为了兼容模型暗中退回有放回采样或丢弃尾部 anchors。

### 7.2 历史“没有人工标注”不等于不会泄漏监督

当前监督可以使用当前 3D 标签派生的深度、2D 投影或 denoising 目标，但要申明来源并在两组一致。历史帧检测框、实例标签、teacher-forced memory 和 temporal DN 可能额外改变监督合同。是否允许这些是实验设计决策；未经定义，不直接启用官方完整 pipeline。未来帧禁止进入在线检测输入。

### 7.3 初始化与拟合先验应与数据增益分开

主表优先 R50 + ImageNet。不能从不同检测器任务权重启动两组，也不能将含 held-out 统计的 anchors 引入实验。若研究强预训练下 Virtual 是否仍有帮助，可以新增独立外部预训练 track，两组使用相同 checkpoint 并明确其训练数据来源；不与原有从 ImageNet 开始的结果混称同一设置。

### 7.4 不能照抄官方 epoch、LR 和 EMA

不同模型的官方 batch 和数据量不同。例如 Sparse4D R50 配置为 8×6、100 epochs，不能把其 LR 原样搬到当前 global batch8，再把 200k 更新称为官方配方。CBGS 会改变类曝光，EMA 也需保存和恢复 shadow state。加入它们时，应在两组同时定义，不改变域比例却不报告类采样变化。

### 7.5 HCU 兼容与真实效率需要两级验证

先做投影、目标编码、算子前反向和保存恢复的最小验证，再测真实四相机 GT/Virtual 的八卡稳定吞吐。报告最慢 rank 步时、data wait、峰值显存以及保存/验证开销；不能用显存占用、容器 running 或 NVIDIA 官方 FPS 证明高效训练。算子原生 PyTorch fallback 是降低移植风险的依据，不是已通过验证。

### 7.6 跨架构一致改善比单个更高 mAP 更有说服力

每个模型首先看自身 GT-only→Mixed 的绝对百分点及相对变化，再比较不同模型的增益趋势。重点保留逐类 AP、方向和速度退化，而不是只选择总 mAP 上升的条目。不同模型 train loss 的数值不能横比。所有方法统一评测器后，也不能抹去历史长度、预训练或深度监督差异。

## 8. 建议的后续实验安排

这部分是可执行建议，不改动已有 200k 正式任务。

| 阶段 | 建议工作 | 判断依据 |
| --- | --- | --- |
| 第一轮 | SparseBEV：四相机与因果 8 帧输入；原生采样或 fallback；两组最小训练/恢复/评测 | 无未来帧、无历史标签依赖、8 rank 合并无遗漏，HCU 吞吐可接受 |
| 第二轮 | StreamPETR：在固定窗口适配与原生顺序流之间先冻结一种；派生当前 2D 标签 | memory / phase / domain 隔离正确，两组监督与采样相同 |
| 第三轮 | 对候选做短程学习率和稳定性验证，再确定模型各自正式预算 | 只用训练/验证；不根据最终 test 调参；短程 loss 有限不是收敛证明 |
| 正式对照 | 每个模型的 GT-only / Mixed 相同更新数、batch、增强、历史与验证机会 | 独立初始化、完整 cycle、记录实际覆盖和选中 checkpoint 的曝光 |
| 强化证据 | 加 Sparse4D v3 或单帧 PETR；PQR3D 单独探索 | 优先提升架构覆盖，不先堆同一模型家族的变体 |

若继续使用 global batch8 / 200k：GT-only 总曝光为160万GT；Mixed为80万GT+80万Virtual，分别约154.32、77.16和18.60遍。相同 200k 是同模型更新与 batch 预算对照，不代表各模型相同 FLOPs、墙钟时间或同等充分收敛。

现行无遗漏要求下，Mixed 完成一遍 Virtual 至少需要10,753步。若采用相同 batch 和域内 cycle，12k之后选模门槛可作为参考；流式新 sampler 必须用实际计数确认，而不是仅沿用理论步数。不要把10k pilot当成已覆盖全部Virtual的正式结果。

建议正式新模型最终至少补到3个seed，并以源 recording / scene 为分组计算不确定性，而不是把五相位相邻帧当作独立重复。若资源只允许单seed，明确为初步离线结果，不宣称统计显著、闭环提升或官方排行榜结论。

## 9. 指标与论文呈现建议

主表每个模型一对 GT-only / GT+Virtual，列出 backbone、初始化、训练监督模态、历史长度、总预算、选中 step、mAP、mATE / mASE / mAOE / mAVE。附表给出十类 AP、近中远距、静止/运动、GT-only 与 Mixed 的效率和实际曝光；没有可靠分层标签的项目不强行填数。

可在同一预测上做场景级误差分析，重点关注 truck、construction_vehicle、方向和速度，不用某项 mAP 改善掩盖其他指标退化。可选增加受控扰动评测，考察合成数据对外观变化是否有帮助；RoboBEV 提供传感器故障、运动/处理、光照和天气扰动的参考，但四相机自定义结果不能直接称为官方 nuScenes-C 成绩。[RoboBEV](https://github.com/worldbench/RoboBEV)

用户此前要求的 validation+test 综合表继续保留为描述性分析。由于其中 validation 用于选模，不能称为独立测试；新的论文主结论建议同时保留未参与选模的 held-out 结果，或另行预先设计交叉验证。此建议不追溯修改既有接受结果与运行中实验。

最终研究叙事建议是：**在相同模型内控制训练预算和数据读取协议，验证生成式 Virtual 数据是否跨深度式 BEV、注意力式 BEV 与稀疏对象查询检测器产生可重复收益，并揭示其对定位、方向和速度的不同影响。** 这比增加模型数量或直接比较官方分数更有解释力。

## 10. 资料入口与证据边界

- 成熟主候选：[SparseBEV 论文](https://arxiv.org/abs/2308.09244)、[StreamPETR 论文](https://arxiv.org/abs/2303.11926)、[Sparse4D v3 论文](https://arxiv.org/abs/2311.11722)、[PETR 代码](https://github.com/megvii-research/PETR)。
- 后续候选：[RayDN](https://github.com/LiewFeng/RayDN)、[BEVNeXt](https://github.com/woxihuanjiangguo/BEVNeXt)、[PQR3D 论文与代码](https://github.com/huiyegit/PQR3D)、[BEVDet](https://github.com/HuangJunJie2017/BEVDet)、[SOLOFusion](https://github.com/Divadi/SOLOFusion)。
- 工程和专题：[BEVDepth / BEVStereo / MatrixVT](https://github.com/Megvii-BaseDetection/BEVDepth)、[Fast-BEV](https://github.com/Sense-GVT/Fast-BEV)、[RoboBEV](https://github.com/worldbench/RoboBEV)。
- 已核实的是发布说明、主要配置和部分关键实现；未逐一下载权重、验证所有链接内容或在独立 HCU/CUDA 环境重训。仓库可访问不等于全模型可以任意许可证重新分发，正式纳入开源包前仍需逐文件保留授权与来源。

## 11. 扩展候选池：新增20个检测候选

这一节不重复前面的SparseBEV、StreamPETR、Sparse4D、PETR、BEVDet等模型。推荐等级是本项目的研究判断：A为优先纳入扩展主表，B为适合消融或近期方法验证，C为先解决发布或适配条件。编号表示候选条目，不表示20种完全独立架构；例如Graph-DETR3D/4D是同一家族的静态/时序版本。

### 11.1 稠密与几何表示

| 编号 / 候选 | 核心差异 | 为什么值得做GT/Virtual对照 | 公开实现与主要限制 | 建议 |
| --- | --- | --- | --- | --- |
| D01 [AeDet](https://github.com/fcjian/AeDet)，CVPR 2023 | 方位等变卷积、方位相关anchor和camera-decoupled depth | 检验生成数据收益是否依赖观察方位与相机内参；对当前方向误差问题有研究针对性 | 官方有R50单帧/双关键帧配方；包含深度GT准备，AeConv路径需验证HCU | A |
| D02 [PolarFormer](https://github.com/fudan-zvg/PolarFormer)，AAAI 2023 | 极坐标BEV与跨视角Transformer | 与笛卡尔BEV形成真正不同的表示对照，适合分析径向距离和侧后方目标 | 有检测配置与权重；主配方R101-DCN/VoVNet，R50不是直接照搬已有结果 | A |
| D03 [UVTR-C / UVTR-CS](https://github.com/dvlab-research/UVTR)，NeurIPS 2022 | 保留高度维度的voxel表示；可加入camera sweeps | 检验Virtual是否也帮助三维体素表示，而不只是平面BEV | 官方单独列出camera、camera-sweep、蒸馏和融合分支；H5/H11是高度配置，不能误写为5/11帧 | A |
| D04 [BEVFormer v2](https://github.com/fundamentalvision/BEVFormer)，透视监督升级版 | 透视侧监督与BEV检测协作；有t1/t2/t8版本 | 判断Virtual收益在更强的同家族模型上是否仍存在 | 官方仓库已发布配置/权重；不等同当前Tiny V1。透视监督、显存与初始化需重新冻结 | A/B |
| D05 [FB-BEV](https://github.com/NVlabs/FB-BEV)，ICCV 2023 | forward/backward双向视图变换 | 与LSS和反向查询做中间路线比较 | README的现成model-zoo主要为FB-OCC占用结果；不能把IoU当作检测mAP，检测发布完整性另核实；非商业授权边界 | C，论文候选 |

**新增优先判断：** AeDet与PolarFormer虽然不是最新年份，但对本项目很有价值。前者改变方位归纳偏置，后者改变空间参数化；比再增加一个仅更换骨干的BEVDet变体更能说明数据收益是否跨表示成立。这不是它们一定能修复mAOE的保证。

UVTR要选择明确的camera分支。`UVTR-L2C`含LiDAR知识蒸馏，`UVTR-M`为多模态，不能拿这些成绩为纯相机输入、无蒸馏的主实验背书。官方实现建立于较旧的MMDetection3D，体素、采样和坐标约定需要单独适配。[作者实现及分支结果](https://github.com/dvlab-research/UVTR)

BEVFormer v2官方六相机配置列出的显存从约24GB到40GB不等，不能由当前Tiny V1的低显存推断v2同样轻量。这些数字也不代表四相机HCU实际占用。[作者model-zoo](https://github.com/fundamentalvision/BEVFormer#model-zoo)

### 11.2 对象查询、区域特征与跨相机关联

| 编号 / 候选 | 核心差异 | 主要研究价值 | 公开实现与主要限制 | 建议 |
| --- | --- | --- | --- | --- |
| D06 [MV2D-S / MV2D-T](https://github.com/tusen-ai/MV2D)，ICCV 2023 | 2D检测候选生成3D query；稀疏跨视图聚合 | 直接检查生成图像中的对象外观是否能转化为3D检测收益；S/T可分离时序因素 | 官方有R50单帧/双帧训练配置、权重；默认nuImages，需要2D标签和RoI相关算子 | A |
| D07 [SimMOD](https://github.com/zhangyp15/SimMOD)，AAAI 2023 | 单目预测提供候选，再进行多相机3D推理 | ImageNet R50官方配方适合受控初始化，提供BEV之外的对照 | 官方有训练、八卡评测和日志权重；需完整适配其单目目标与跨相机融合 | A/B |
| D08 [SRCN3D](https://github.com/synsin0/SRCN3D)，2022 | 稀疏R-CNN式级联框精炼、box-wise RoI特征 | 引入以局部对象区域为中心的卷积式稀疏路线 | 官方有实现/权重，参考环境mmdet3d 0.17.2；RoI算子与旧初始化来源需处理 | B |
| D09 [SpatialDETR](https://github.com/cgtuebingen/SpatialDETR)，ECCV 2022 | 射线几何位置编码、全局跨传感器注意力 | 检验生成RGB的跨相机信息是否可用于全局关联 | 有配置/日志/模型；全局注意力效率需实测，作者提醒旧新版mmdet3d结果可能不同 | B |
| D10 [Graph-DETR3D](https://github.com/zehuichen123/Graph-DETR4D/tree/graph-detr3d)，ACM MM 2022 | 多视角图结构关联 | 分析视角间图关联是否更能利用Virtual数据 | 代码在独立branch，不能用默认4D入口冒充3D版本 | B |
| D11 [Graph-DETR4D](https://github.com/zehuichen123/Graph-DETR4D)，TIP 2024 | 在图关联中加入时间维度 | 与Graph-DETR3D形成同家族时序增益对照 | 默认仓库有实现；需重定义真实时间、相位与因果历史，不能当成一个廉价参数开关 | B |
| D12 [CMT-C](https://github.com/junjie18/CMT)，ICCV 2023 | CMT框架的纯相机分支 | 为后续camera→fusion扩展提供共同框架 | 官方确有camera配置和结果，但主视觉配方为VoVNet+CBGS；不能引用C+L分支的70%以上NDS | B |
| D13 [DeformFormer3D-C](https://github.com/NVlabs/FocalFormer3D)，ICCV 2023代码中的camera基线 | deformable detector的纯相机R50分支 | 增加另一种稀疏聚合基线 | 官方列出camera-R50结果/权重；本轮未完成该分支独立训练入口验证；FocalFormer3D主体并非纯视觉 | B/C |
| D14 [ORA3D](https://kuai-lab.github.io/bmvc2022ora3d/)，BMVC 2022 | overlap-region-aware多视角检测 | 用于研究四相机实际重叠区域是否影响Virtual收益 | 作者项目页和论文存在；本轮未确认可访问完整训练包。四相机重叠不足时不应假定满足原几何条件 | C，专项候选 |

这里最值得提高优先级的是**MV2D和SimMOD**。MV2D的2D-object-guided路线与BEVDepth差异明显；SimMOD作者明确提供ImageNet R50配置，对保持当前初始化合同尤其方便。[MV2D](https://github.com/tusen-ai/MV2D)、[SimMOD](https://github.com/zhangyp15/SimMOD)

RoI候选模型需要按物理相机生成当前帧的2D投影目标，统一可见性、截断、空标注和跨相机重复目标的处理。不能将每张相机图像算一个训练样本后，仍宣称与四视角joint detector有相同anchor曝光预算。跨相机NMS也要在共同的ego/global坐标中进行。

### 11.3 较新方法与OCC相关方向

| 编号 / 候选 | 年份与研究方向 | 为什么与当前项目相关 | 接入边界 | 建议 |
| --- | --- | --- | --- | --- |
| D15 [StereoMV2D](https://github.com/Uddd821/StereoMV2D)，2025预印本 | RoI内时序立体增强2D-guided query | 与MV2D比较，直接检验生成视频的跨帧对象几何 | 作者已提供训练/评测入口，默认nuImages；位姿、运动和匹配可靠性需验证，未据此宣称已复现 | B，近期时序专项 |
| D16 [GaussianLSS-3D-Detection](https://github.com/HCIS-Lab/GaussianLSS-3D-Detection)，CVPR 2025扩展 | 用高斯表达深度不确定性；检测代码基于SparseBEV修改 | 检验Virtual的深度歧义与渲染不确定性，形成生成/感知两端联系 | 独立检测仓库确有train/val/config；不能引用主仓库的车辆分割IoU；Gaussian CUDA算子增加HCU和许可证检查成本 | B，近期方法 |
| D17 [Collaborative Perceiver / CoP](https://github.com/jichengyuan/Collaborative-Perceiver)，2025预印本 | 局部密度感知OCC辅助的3D检测 | 当前同时有OCC结构和生成RGB，适合研究结构辅助是否增强合成数据利用 | 官方有ImageNet R50配置，但含额外OCC监督、ShapeConv及点云/panoptic预处理；已有Occ3D不能默认直接替代LDO | B，强相关专项 |

**CoP值得单独立项，但不应混入“只增加RGB”的消融。** 建议将RGB-only与RGB+OCC辅助分别成组，两组均明示其训练监督，并在纯图像推理路径上评测。其官方配置包含18类占用头、单独的语义映射和局部密度相关数据路径；本项目0.1m OCC需要核对坐标、类别、可见性、free/unknown、分辨率和密度定义，不能直接改路径就称为同一监督。[配置](https://github.com/jichengyuan/Collaborative-Perceiver/blob/main/configs/cop/cop_r50_cbgs.py)

GaussianLSS值得注意的发布细节是：主仓库的README仍保留检测TODO，但其git submodule已指向真正的3D检测仓库。因此既不能只看TODO便说没有检测代码，也不能把BEV segmentation的IoU当成3D box AP。[主仓库submodule](https://github.com/HCIS-Lab/GaussianLSS/blob/main/.gitmodules)、[检测发布包](https://github.com/HCIS-Lab/GaussianLSS-3D-Detection)

### 11.4 单目检测：成本较可控的外观迁移对照

| 编号 / 候选 | 主要特点 | 本项目价值 | 必须调整 | 建议 |
| --- | --- | --- | --- | --- |
| D18 [FCOS3D](https://github.com/open-mmlab/mmdetection3d/tree/main/configs/fcos3d)，ICCVW 2021 | anchor-free单目3D检测 | 不依赖跨帧，适合测生成图像本身的检测价值 | 为四相机分别生成mono infos，转回共同坐标再融合，统计图像/anchor双重曝光 | B，基础对照 |
| D19 [PGD](https://github.com/open-mmlab/mmdetection3d/tree/main/configs/pgd)，CoRL 2021 | 概率深度与几何约束，FCOS3D增强路线 | 检验深度估计不确定性对Virtual收益的影响 | 官方实现注明并未包含论文全部几何图部分；必须按实际发布版本命名 | B，单目优先候选 |
| D20 [DD3D](https://github.com/TRI-ML/dd3d)，ICCV 2021 | 单目检测与大规模深度预训练 | 分析强几何预训练是否削弱或增强Virtual价值 | Detectron2系环境、DDAD15M深度预训练另立track；默认验证抽样需取消，使用完整共同评测集 | B，额外预训练专项 |

单目不表示只使用CAM_FRONT：可以将四相机分别检测再做场景级融合，但这仍不是四视角joint inference。GT/Mixed必须有相同相机采样和融合规则。DD3D官方代码说明为节省时间对nuScenes验证集作8倍下采样，这一默认不能带入当前完整五相位评测。[DD3D说明](https://github.com/TRI-ML/dd3d)

## 12. 七条增强路线：单列，不冒充独立模型

| 路线 | 公开来源 / 年份 | 可回答的研究问题 | 与当前合同的差异 |
| --- | --- | --- | --- |
| [HoP](https://github.com/Sense-X/HoP)，ICCV 2023 | 历史目标预测训练；官方当前发布BEVDet路线 | 更强时序训练是否提高对Virtual的利用率 | 明确需要历史时刻目标监督，与“历史无检测标签”不同；官方BEVFormer实现仍列为TODO，不能引用第三方实现当官方 |
| [DFA3D](https://github.com/IDEA-Research/3D-deformable-attention)，ICCV 2023 | 带深度的3D deformable feature lifting | 更准确的深度消歧是否减少域差异 | 是可插拔lifting算子；需要深度路径与专用算子的HCU适配，不是独立完整detector |
| [BEVDistill](https://github.com/zehuichen123/BEVDistill)，ICLR 2023 | LiDAR teacher向camera student蒸馏 | Virtual是否在强teacher监督下仍有收益 | teacher训练数据、权重来源和计算量必须计入；官方初版仅部分BEVFormer-T路线 |
| [GeoMIM](https://github.com/Sense-X/GeoMIM)，ICCV 2023 | 几何增强masked-image预训练 | 合成数据与几何预训练是否互补 | 增加LiDAR teacher与预训练阶段，不属于当前ImageNet-only主表 |
| [ToC3D](https://github.com/DYZhang09/ToC3D)，ECCV 2024 | 利用历史对象先验压缩ViT tokens | 做更强骨干时能否减少视觉编码开销 | 适配ViT和时序查询，不是当前R50训练的直接提速开关；训练/推理分别计时 |
| [SEPatch3D](https://github.com/Mingqj/SEPatch3D)，CVPR 2026 | 动态patch粒度、重要区域细化 | 更低推理成本下是否保留Virtual带来的收益 | 面向ViT稀疏检测，含多阶段配置；官方推理加速比例不能当作HCU训练提速 |
| [CoIn3D](https://github.com/kwong292521/CoIn3D)，CVPR 2026 | 相机配置感知特征与相机增强 | 检验不同内参、外参、相机数量/布局下的数据迁移 | 作者公开checkpoint以单类/三类跨数据集为主；不能直接当十类nuScenes主表；包含Gaussian renderer依赖 |

CoIn3D是本轮新增中与“四相机/跨标定迁移”最贴近的近期路线，但其正式问题是跨相机配置泛化，不能未经实验便把当前Virtual质量差归因于相机配置。适合单独保持RGB内容与训练划分不变，比较有无camera-aware adaptation。[论文](https://arxiv.org/abs/2603.05042)、[官方发布范围](https://github.com/kwong292521/CoIn3D)

对于HoP，最自然的路线是另外建立“允许历史标签的时序辅助监督”实验，而不是修改运行中baseline。只有重新定义并配对监督预算，才能判断收益来自Virtual还是新增历史监督。[论文](https://openaccess.thecvf.com/content/ICCV2023/papers/Zong_Temporal_Enhanced_Training_of_Multi-view_3D_Object_Detector_via_Historical_ICCV_2023_paper.pdf)

## 13. 八个有条件的跨模态候选

如果后续目标扩展为“生成数据支持哪些自动驾驶感知任务”，可以进一步加入以下模型。但当前生成RGB不等于已验证真实LiDAR/radar分布，本节不列为可直接启动的纯视觉实验。

| 候选 | 主要模态 / 范式 | 适合的对照问题 | 公开来源 |
| --- | --- | --- | --- |
| CenterPoint | LiDAR中心点检测 | 作为点云分支基线，分离RGB带来的贡献 | [作者代码](https://github.com/tianweiy/CenterPoint) |
| VoxelNeXt | 全稀疏LiDAR检测 | 稀疏体素点云表示下的数据收益 | [作者代码](https://github.com/JIA-Lab-research/VoxelNeXt) |
| DSVT | 稀疏体素Transformer | 相比卷积点云模型，数据收益能否迁移 | [作者代码](https://github.com/Haiyang-W/DSVT) |
| BEVFusion，MIT版本 | Camera+LiDAR BEV融合，也有camera配置 | 固定点云时，生成RGB对融合分支的增益 | [作者代码](https://github.com/mit-han-lab/bevfusion) |
| TransFusion | LiDAR query融合图像特征 | 在点云定位较强时，生成外观是否仍有帮助 | [作者代码](https://github.com/XuyangBai/TransFusion) |
| CMT多模态分支 | 跨模态query / token融合 | 与本节前面的CMT-C形成单模态/融合对照 | [作者代码](https://github.com/junjie18/CMT) |
| FocalFormer3D / -F | LiDAR / Camera+LiDAR，困难实例挖掘 | Virtual对难例和召回的作用是否跨模态存在 | [作者代码](https://github.com/NVlabs/FocalFormer3D) |
| RaCFormer，CVPR 2025 | Radar+Camera | 研究含径向速度信息时的检测与运动收益 | [作者代码](https://github.com/cxmomo/RaCFormer) |

必须先检查对应Virtual传感器是否真实存在，坐标、时间、点强度、多sweep、radar Doppler与标签是否可用且一致。只有OCC体素时不能直接假定它等价于真实传感器点云。也不能用GT场景的真实点云与不同位姿/时刻的Virtual RGB任意配对。

若只想分离“合成图像外观”影响，可另做同一真实场景、同一时刻、同一点云的真实RGB/重生成RGB实验；这与GT+Virtual增加新视角和新轨迹的数据扩充是不同问题，应单独报告。TransFusion官方不发布预训练模型的政策也说明，代码公开并不保证所有实验都可通过下载权重立即评测。[发布说明](https://github.com/XuyangBai/TransFusion)

## 14. 扩展后的推荐组合

### 14.1 八模型主Benchmark

推荐不是只跑原来的四个，而是以下八个，每个都做GT-only与GT+Virtual：

| 模型 | 覆盖的研究维度 | 本项目优先配置 |
| --- | --- | --- |
| BEVDepth | 深度引导稠密BEV | 保留现有适配与接受结果 |
| BEVFormer V1 | 时空注意力稠密BEV | 保留现有适配与接受结果 |
| AeDet | 方位等变几何 | R50，先单帧/双关键帧中冻结一种 |
| PolarFormer | 极坐标BEV | 作者可复现骨干，或单独资格验证的R50适配 |
| MV2D | 2D对象先验与3D query | R50，S/T中先选一种，不混合不同预训练 |
| UVTR-C | 保留高度的voxel表示 | R50 camera-only，排除teacher / fusion |
| SparseBEV | 自适应多帧稀疏采样 | 明确历史窗口和初始化 |
| StreamPETR | 对象级递归记忆 | ImageNet R50，明确固定窗口或原生流式 |

八模型包含16个模型/数据域组合。它们不是16种架构，也不要求所有模型同一绝对步数；同一模型内两组预算和选模规则必须匹配。已有结果如果历史/监督定义不同，应保留原表，不能因新增模型而无说明合并成同协议。

### 14.2 十二模型增强Benchmark

在上述八个基础上加入**Sparse4D v3、BEVFormer v2、SimMOD和单帧PETR**，形成12模型、24个GT/Mixed组合。它们补充递归实例建模、更强BEV模型、ImageNet单目先验路线和单帧位置编码查询。若每个组合3个seed，共72个run；这是规模计算，不是资源或启动承诺。

### 14.3 近期方法和项目特色专项

- 近期几何：StereoMV2D、GaussianLSS-3D，与各自MV2D / SparseBEV基线配对，分析额外模块贡献。
- OCC特色：CoP，独立做RGB-only与RGB+OCC辅助对照；必须计入训练监督差异。
- 跨相机配置：CoIn3D，评估内参、外参和相机布局泛化，避免将“图像域差异”与“标定变化”混为一谈。
- 效率：ToC3D / SEPatch3D只在决定升级ViT后引入；当前R50下优先做数据读取、算子和多卡瓶颈定位。
- 历史监督：HoP；强预训练：BEVDistill / GeoMIM / DD3D，均单独建组，不混入ImageNet-only结果。

**本轮新增候选中的优先顺序：AeDet、MV2D、PolarFormer、UVTR-C、SimMOD；近期探索优先CoP和GaussianLSS-3D。** 这一顺序综合架构差异、现有数据特性、公开实现和适配风险，不以官方分数高低排序。所有候选本轮均未实际启动或改变当前实验。
