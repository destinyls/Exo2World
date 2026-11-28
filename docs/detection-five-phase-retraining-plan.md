# BEVDepth / BEVFormer 五相位全覆盖重训计划

更新：2026-10-18。用户授权四组从头各训练200k，同模型GT-only与GT+Virtual占两个8卡节点同步运行，先BEVDepth、后BEVFormer。原始数据集不变，仅生成infos；每个2Hz相位中的中间10Hz帧按非标注传感器数据组织。BEVDepth两组已完成训练、选模和测试；清理完成实验的冗余中间权重后，BEVFormer两组已于10月18日在`.162`/`.164`各8卡同步启动。GT-only BEVDepth后期失稳诊断见分析记录 (local-only artifact, not distributed)。

## 1. 实验目标与四组设置

检验在同一模型、相同更新次数与全局 batch 下，以 Virtual 替换一半 GT 抽样是否改善三维目标检测。数据读取采用完整10Hz标注的五个交错2Hz相位，训练候选帧、验证帧和测试帧均完整覆盖。两模型的三时刻历史方案已经完成短程资格验证，但并未通过测试集证明其精度优于其他历史配置。

| 实验 | 初始化 | 最大更新次数 | 全局 batch | 每步 GT / Virtual | 首轮 seed |
| --- | --- | ---: | ---: | --- | ---: |
| BEVDepth GT-only | ImageNet R50 + 同 seed 随机检测头 | 200,000 | 8 | 8 / 0 | 0 |
| BEVDepth GT+Virtual | 与对应 GT-only 相同 | 200,000 | 8 | 4 / 4 | 0 |
| BEVFormer GT-only | ImageNet R50 + 同 seed 随机检测头 | 200,000 | 8 | 8 / 0 | 0 |
| BEVFormer GT+Virtual | 与对应 GT-only 相同 | 200,000 | 8 | 4 / 4 | 0 |

四组均重置 optimizer、步数、采样状态和完整预算的学习率计划，不继承旧12k/18k/22k检测权重，也不使用DiffusionDrive或SparseDrive任务权重。相同初始化的约束在同一模型的两组之间成立，不要求不同架构的检测头参数相同。旧权重、日志和结果全部保留。

本轮明确为seed0四组；seed1/2属于后续重复实验，不自动增加任务。主要结论来自各模型内部的等预算比较；两个架构即使同为200k，也不意味着相同FLOPs或墙钟耗时。

## 2. 五相位数据组织

源数据只读使用现有`gt_vehicle_nuscenes_1280x704`和`virtual_vehicle_nuscenes_rgb`，保持已冻结的recording-aware场景划分。先决定原场景所属划分，再展开相位，禁止同一源场景的相位跨越train/val/test。既有泄漏排除结果沿用，源版本变化时才重新确认相关划分。

| 相位 | 原始帧索引 | 原始时间示例 | 81帧序列中的数量 |
| --- | --- | --- | ---: |
| 0 | 0, 5, 10, ..., 80 | 0.0, 0.5, 1.0, ..., 8.0秒 | 17 |
| 1 | 1, 6, 11, ..., 76 | 0.1, 0.6, 1.1, ..., 7.6秒 | 16 |
| 2 | 2, 7, 12, ..., 77 | 0.2, 0.7, 1.2, ..., 7.7秒 | 16 |
| 3 | 3, 8, 13, ..., 78 | 0.3, 0.8, 1.3, ..., 7.8秒 | 16 |
| 4 | 4, 9, 14, ..., 79 | 0.4, 0.9, 1.4, ..., 7.9秒 | 16 |

相位是模型读取索引，不是新增独立场景或复制图片。原始sample token、source_scene_token、source_timestamp与文件路径保留，时序状态另用唯一的source_scene_token+phase标识。原始相邻帧为0.1秒，同相位间隔为0.5秒；没有跨域或跨相位伪造时间差。

### 只生成infos：关键帧与非关键帧分层

不改动源RGB、LiDAR、标注、标定、ego pose或nuScenes JSON表，不移动文件到新的samples/sweeps目录，也不重建一份实体数据集。只在独立infos目录创建模型读取视图，路径仍指向现有源文件。源表中的is_key_frame不能全局改写，因为同一个物理帧在五个视图中的角色不同。

在相位p中，只有原始索引满足index % 5 == p的帧是2Hz监督关键帧；其余帧作为10Hz非关键帧传感器记录。某帧在相位0里没有检测监督，不妨碍它在相位1里成为合法监督关键帧。合并五个相位后，每个物理帧恰好作为一次监督anchor，不是每个相位都监督全部81帧。

以相位0的0.5秒anchor为例：

| 时间 | 当前视图中的角色 | 用途 |
| --- | --- | --- |
| 0.0秒 | 前一个2Hz关键帧 | 可作为历史输入；本次更新不对它另算检测损失 |
| 0.1、0.2、0.3、0.4秒 | 非关键帧 | 仅提供图像/点云、位姿、标定、真实时间差及关联；不提供检测框或类别监督 |
| 0.5秒 | 当前2Hz关键帧 | 图像/点云输入及当前帧检测监督 |
| 0.6秒及以后 | 未来数据 | 不进入当前anchor的历史输入 |

逻辑infos分为传感器与监督两层，统一保存为JSONL及当前标签的随机访问索引。两个模型通过adapter读取同一份infos，无需各自复制一份PKL或图片：

- 关键帧层：source token、source scene、phase、真实timestamp、四相机、当前LiDAR、当前gt_boxes/gt_names/gt_velocity，以及同相位prev/next关键帧关联和历史sensor记录引用。
- 非关键帧层：source sensor token、通道、文件路径、真实timestamp、ego pose、内外参、相位内is_key_frame=False及可恢复的时序关联；不复制gt_boxes、gt_names、gt_velocity或标注token。监督信息仅由关键帧路径加载。
- 非关键帧不能用“空gt_boxes的普通训练样本”表示，否则会被误当成真实负样本；它们不进入监督sampler、AP评测或训练anchor计数。
- 记录同传感器的原始时间链，保留同相位2Hz关键帧链。历史输入严格使用timestamp小于当前anchor的记录，不依赖排序用的合成时间计算时间差或运动补偿。边界没有足够历史时显式标记缺失或采用模型既有补齐规则，不借用未来帧或其他源场景。

这种组织遵循nuScenes中sample为2Hz标注关键帧、sample_data包含非关键帧传感器记录的分层思路。官方sample_data的非关键帧可关联时间上最近的后续sample；infos的sweeps/history则按当前预测时刻收集过去数据，二者不能混淆为允许读取未来图像。这里只生成读取适配层，不声称创建了新的、可直接交给原生NuScenes类加载的完整数据库。参考：[nuScenes官方schema](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md)。

| 数据划分 | 源序列数 | 时序相位单元数 | 新anchor数 | 旧anchor数 |
| --- | ---: | ---: | ---: | ---: |
| GT train | 128 | 640 | 10,368 | 10,368 |
| Virtual train | 531 | 2,655 | 43,011 | 43,011 |
| GT val | 20 | 100 | 1,620 | 340 |
| GT test | 34 | 170 | 2,754 | 578 |

训练索引原本已覆盖81帧，本轮不是找回被删除的训练帧；变化在于保证采样轮遍，以及补全四个遗漏的评测相位。验证/测试数量增加不代表独立场景数量增加。检测继续保留空标注帧，不使用规划任务的未来轨迹完整性过滤。

### 历史输入与标签

- BEVFormer旧适配器的三帧队列仅包含2Hz关键帧；新方案需显式区分2Hz监督间隔和历史输入间隔。历史可以包含中间10Hz非关键帧，但不得读取未来帧或跨源场景读取。边界补齐与有效历史标记必须显式定义，不丢弃早期监督anchor。
- 相位切换必须重置BEV状态。批次并行、验证分片和容器切换均不能让不同相位共享历史缓存。物理历史帧允许由不同相位按各自视图引用，但其标签和缓存不能跨相位传递。
- 已运行的BEVDepth是单帧四相机配置，其loader不会消费中间10Hz sweeps；BEVFormer旧loader也只消费过去2Hz关键帧。这是现有适配器限制，不是模型必须要求历史标注。新方案复用官方时序路径，明确历史选择、特征融合及评测状态规则；仅增加infos字段不等于网络已使用历史。
- 保留物理标定、真实ego pose与当前坐标变换。本轮速度标签按本相位关键帧的同实例前后标注和真实时间差生成，典型单边0.5秒、中心差分1.0秒；缺失同实例或边界时显式标记不可用，新runner声明以zero回退，不能跨场景差分。中间非关键帧的检测标注不参与速度标签构建。旧BEVDepth准备脚本仍使用原始密集标注链，新`common.prepare`已实现相位内计算；这是标签定义变化，mAVE不能与旧结果直接当作同协议比较。
- 这是与2Hz关键帧时间尺度对齐的自定义四相机配方，不声称完整复刻上游的所有历史采样、增强和训练细节。

### 两模型共用数据规则，分别适配历史路径

官方BEVDepth的loader分别提供key_idxes与sweep_idxes，2key配方默认使用过去关键帧，不自动加入中间camera sweeps。官方BEVFormer从data_infos中的过去记录组成队列；历史图像通过obtain_history_bev在no_grad下更新BEV，只有最后的当前帧进入检测损失。其官方数据pipeline仍读取/过滤历史标注，因此不能把无标签帧直接伪装为空标注关键帧。参考：[BEVDepth loader](https://github.com/Megvii-BaseDetection/BEVDepth/blob/main/bevdepth/datasets/nusc_det_dataset.py)、[BEVFormer dataset](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/datasets/nuscenes_dataset.py)、[BEVFormer detector](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/detectors/bevformer.py)。

建议资格验证从共同的三时刻输入开始：当前关键帧t、上一同相位关键帧t-0.5秒、最近非关键帧t-0.1秒。不把三帧都改成紧邻0.1秒间隔，保留0.5秒的运动观察跨度；也不默认消耗全部中间帧。此选择是新实验建议，不是官方固定默认或已证明最佳配置。资格验证检查正确性、显存和吞吐，不使用最终测试指标调节历史选择；正式启动前写入两组各自相同的manifest。

| 项目 | BEVDepth | BEVFormer |
| --- | --- | --- |
| 建议物理输入时刻 | t、t-0.5、t-0.1秒；当前帧固定在模型输入第0位 | 按时间递增：t-0.5、t-0.1、t |
| 历史利用 | 历史图像生成BEV特征，按真实位姿对齐到当前参考系后融合；检测头输入通道匹配实际时刻数 | 两张历史图像依次更新prev_bev，当前图像通过时序注意力融合 |
| 标签路径 | 仅当前关键帧检测标签；保持当前帧LiDAR深度监督，不额外引入历史检测标签 | 单独history pipeline只读图像与metadata，绕过LoadAnnotations和filter_empty_gt；只有当前帧的检测标签进入loss |
| 必须适配 | 官方循环会给每个key追加指定sweeps，不能简单同时设置key_idxes和sweep_idxes就假定得到上述恰好三帧；按明确history refs组装并核验顺序/对齐/通道 | 不再用监督infos相邻下标代表全部历史；从明确history refs读取，按实际相邻时刻计算can_bus位姿增量 |

共享history refs按真实timestamp解析，不能机械复制官方sweep下标。源序列开始缺少t-0.5或t-0.1时，不跨源场景补帧、不把未来帧当历史；复制最早可用观测仅用于张量补齐，记录重复/缺失mask，在BEVFormer中重置对应历史状态，不能报告为真实独立历史。两组使用完全相同的补齐规则。

建议主评测先采用固定窗口：每个监督anchor重新构造与训练同定义的历史窗口，BEVFormer在窗口开始prev_bev=None，窗口内递推，anchor结束后不继承跨窗口缓存。测试不从infos加载框标签，只有评测器读取当前anchor真值。避免训练用10Hz历史、测试仍只按2Hz关键帧推进缓存，或把同一物理帧作为多个相位的缓存重复累计。八rank可分配独立窗口，仍保留scene/phase分组便于溯源，合并结果只包含唯一监督anchor。

官方连续video_test_mode缓存策略与上述固定窗口策略不同。若另做10Hz流式评测，必须独立记录每个传感器时刻的BEV更新、相位隔离及仅关键帧计分规则，并单独报告，不能与固定窗口结果混用；本轮不默认增加流式评测任务。

验收需要真实输入证据：抽查各anchor加载的token、角色、timestamp及四相机路径；历史移除/替换后中间BEV特征应响应；禁止历史annotation访问；修改历史框不得改变输入筛选或loss目标；训练、验证、测试的窗口定义一致，切换场景/相位/批次不残留状态。历史帧曝光和监督anchor曝光分开统计。

## 3. 无遗漏训练采样

2026-10-17实现进度：新增[`common`](../tasks/detection_3d/common/README.md)通用接口，包含独立传感器/五相位anchor/标注索引、按真实时间选历史、按需读取当前标签及相位内速度计算。两个模型新增opt-in `temporal_adapter.py`；BEVDepth支持三时刻矩阵和head通道，BEVFormer支持无标注历史pipeline与独立固定窗口推理。新入口为`python -m tasks.detection_3d.common.benchmark`，已接入无放回采样、12k选模门槛、当前监督曝光计数及模型/optimizer/rank RNG恢复。原始数据与旧runner入口未变。69项针对性本地测试通过，但不能替代真实GPU资格验证。

每个数据域独立生成由seed、域和cycle确定的随机排列；所有rank共同消费一个全局排列，遍历完该域全部anchor后才生成下一轮。不能让每个rank各自随机抽样，也不能按较短域的长度重置较长域。尾部不足一个全局batch时跨cycle继续消费，不丢弃尾部；跨cycle的边界batch可以出现上轮末尾与新轮开头相同的anchor。

Mixed仍精确每步4GT+4Virtual，不改成按数据集大小比例抽样。增强随机状态、模型随机状态和采样索引分开管理；预取未消费批次不计入曝光。覆盖记录只统计完成更新的当前监督anchor，不把反复读取的历史帧算成监督覆盖。

| 实验 | GT总曝光 | Virtual总曝光 | GT等效遍数 | Virtual等效遍数 |
| --- | ---: | ---: | ---: | ---: |
| BEVDepth GT-only 200k | 1,600,000 | 0 | 154.32 | 不适用 |
| BEVDepth GT+Virtual 200k | 800,000 | 800,000 | 77.16 | 18.60 |
| BEVFormer GT-only 200k | 1,600,000 | 0 | 154.32 | 不适用 |
| BEVFormer GT+Virtual 200k | 800,000 | 800,000 | 77.16 | 18.60 |

GT-only完整遍历GT需要1,296步；Mixed完整遍历GT需要2,592步，完整遍历Virtual需要10,753步。每域分别记录总曝光、已见唯一anchor、未见anchor、完成cycle数、最小/最大曝光次数。完整cycle内不重复，最终每域各帧曝光次数之差至多1。相同更新预算并不意味着相同GT曝光量；Mixed仍检验替换一半GT抽样的效果。

## 4. 验证选模：保证选中权重也见过全部候选帧

新增建议规则：四组统一从12,000步开始参与正式验证选模。原因是Mixed在10,753步前尚未完成第一轮Virtual覆盖；即使最终训练覆盖完整，也不能保证一个2k或4k的早期最佳权重见过全部数据。

| 模型 | full-state保存 | 可参与正式选模的checkpoint | 候选数量 |
| --- | --- | --- | ---: |
| BEVFormer 200k | 每2,000步，2k至200k | 12k、14k、...、200k | 95 |
| BEVDepth 200k | 每2,000步，2k至200k | 12k、14k、...、200k | 95 |

12k前的checkpoint保留用于恢复和训练分析，不参与本轮正式选模；初始loss与覆盖率可正常查看。两组同一模型共享相同的12k门槛和候选列表，GT-only不能额外利用更早候选获得更多选模机会。首次候选实际覆盖必须满足所有使用域`unseen=0`，不能只凭理论步数判断。新入口已强制检查候选列表与实际曝光计数，并在启动manifest中固定规则，不根据结果临时改变。

每个合格候选评完整1,620个GT验证anchor，按十类mAP最大值选择，并列取较早步。选定后只评一次共同2,754个GT测试anchor；测试不参与超参数、提前停止或选模。按预算完成训练，不因单次验证下降而临时延长或改schedule。

评测合并所有相位的预测再计算AP/TP指标，不能算五个相位mAP的简单平均。按上述固定窗口建议，每个anchor的历史独立构造，BEVFormer不沿用旧runner的跨anchor缓存；分片不能遗漏所需历史文件。若采用流式模式则必须按完整scene/phase分给单个rank并另立协议。八rank合并后监督token和index必须完整且无重复，历史context不单独重复计分。每相位指标只作附表，不替代总体指标。

主指标保持十类mAP及逐类AP；辅助报告mATE、mASE、mAOE、mAVE、各类GT数量及缺失类别。保持既有valid_flag和类别距离过滤，不额外根据placeholder点数删框。缺少属性标签时不输出mAAE/NDS，结果不是官方nuScenes榜单。

旧phase0结果保留并明确标注。可以从新选中权重的完整测试预测中提取phase0子集附表，但该附表不参与选模，也不抹去速度标签等协议差异。旧、新结果的差别包含历史输入、评测状态、评测覆盖、采样策略、速度标签构建和BEVDepth schedule变化，不能归因于某一个因素。新结论仍以同模型、同历史规则的GT-only与Mixed比较为主。

## 5. 模型设置和效率

两模型都保持四路物理相机、1280x704源图像、800x440等比缩放和底部padding至800x448。每组8卡、每卡batch1、全局batch8、FP32，先保留已验证的两worker/rank、有限预取和线程限制；不为提高利用率改变batch或监督内容。

2026-10-17在灵初`.162`独立容器完成两模型的8卡Mixed资格验证，各运行20步，第2步保存后以新进程恢复。八rank的optimizer/RNG恢复、恢复后的样本顺序和LR检查通过；GT/Virtual各累计80个监督anchor，历史图像变化确实影响BEV特征，当前图像保持不变。每模型16个GT验证anchor的八rank预测合并无重复和遗漏，未使用GT test。完整证据在本地`outputs/detection-temporal/20261017/summary.json`及同目录日志。

| 短程观察 | BEVDepth | BEVFormer |
| --- | ---: | ---: |
| 最慢rank步时中位数 | 0.332秒 | 0.436秒 |
| 平均data wait | 0.00034秒 | 0.00388秒 |
| rank0峰值已分配显存 | 4.57GiB | 2.59GiB |

上述统计来自恢复后的18步、排除前5步，只有13个计时样本；不含初始化、保存、验证耗时，不代表全程稳定吞吐或正式训练ETA。显存是rank0的PyTorch分配峰值，不是全节点峰值。资格验证证明功能、状态恢复和输入合同，不证明长程收敛、模型精度或逐位等价。

- BEVDepth：R50，三时刻BEV融合并匹配head通道，保持当前关键帧的稀疏LiDAR深度监督；AdamW，基础LR2.5e-5、weight decay1e-7；500步warmup及从零设定的200k cosine，末端为基础LR的0.001；梯度裁剪35。不得使用旧单帧head的已训练参数强行兼容。
- BEVFormer：Tiny V1/R50、50x50 BEV、900 queries、3层encoder、6层decoder，三帧队列使用显式关键帧/非关键帧历史；保留原AdamW配方，基础LR2e-4、backbone倍率0.1、500步warmup和完整200k cosine。历史标签不进入预取路径。

资格测试通过才使用优化后的输入路径。只报告实测最慢rank的稳定步时、data wait、吞吐和显存；保存、初始化和评测时间单列。不得用设备显存驻留或容器running代替有效训练利用率。

## 6. 执行顺序与算力安排

默认两个独立8卡节点、共16卡，分两轮完成四组。这样每轮同一模型的GT-only与Mixed并行，其他已运行实验不受影响。候选节点沿用曾运行检测实验的`.162`和`.164`，但这不是当前空闲声明；启动前只核对候选节点设备进程、容器归属、可用内存及存储。被其他任务占用时不抢占、不杀进程，记录阻塞或选择已授权空闲节点。

| 阶段 | 工作 | 完成条件 |
| --- | --- | --- |
| A：协议与代码 | 两模型接入分层infos、显式历史读取/融合与相位内速度标签；BEVFormer独立history pipeline和固定窗口评测，补齐采样覆盖/恢复；两模型接入12k选模门槛 | 针对性CPU测试通过，四组配置固定；10Hz历史实际进入网络且无检测标签依赖 |
| B：新数据索引 | 只在独立infos目录构建两模型读取格式，共享相同token集合与source lineage；不改源文件 | 10368/43011/1620/2754监督计数、非关键帧无检测监督、仅过去历史、物理时间差、split隔离通过 |
| C：真实8卡资格验证 | 两模型分别用真实GT/Virtual做有限更新，保存恢复，固定窗口跨相位验证及吞吐测量 | loss/梯度有限、下一步样本/LR/optimizer/RNG/曝光计数恢复一致；输入时刻可追踪、历史对特征有效、只有当前anchor参与检测损失 |
| D：BEVDepth两组 | 各从同一初始化独立训练200k，完整验证选模和测试 | 每组95候选及selected test成功、coverage无遗漏 |
| E：BEVFormer两组 | 第一轮两组完成且两节点确认空闲后，同步从头训练200k | 每组95候选及selected test成功、时序缓存隔离 |
| F：结果汇总 | 两模型各自GT-only与Mixed对照、效率与覆盖统计 | 完整指标表、loss/val曲线、逐类改善与退化、方法说明 |

资格验证使用独立输出，正式训练不继承smoke的更新。新任务使用新的代码快照、容器和输出根；数据、旧实验与依赖尽量只读复用。两模型共享源数据身份和抽样定义，但不相互导入对方的模型实现。

200k正式远端根：`$EXPERIMENTS_ROOT/detection_5phase_200k_20261017`。`infos/`只读复用已核验的`detection_5phase_retrain_20261017_v1/infos`，无需重生成数据；代码另建快照。其余为`qualification/`、`runs/<model>/<arm>/`、`logs/`与`control/`。`.162`固定GT-only、`.164`固定Mixed，各使用独立容器，仅新根可写，旧实验/环境/数据只读。四组独立初始化，资格验证权重不进入正式训练。

`code/temp/detection-temporal/campaign_200k.py`在节点持久运行，不依赖本地SSH持续连接。每轮两组先完成空闲检查，再共同释放启动屏障；独占启动凭证阻止重复提交。第二轮只在第一轮两组exit0、200k完整checkpoint、95候选、合法选模和2754帧测试全部通过后启动。异常时标记blocked，不自动清理、重启或终止另一组；节点被其他任务占用则不抢占。状态为`campaign_status.json`，各组日志与`.exit.json`独立保存。

四个节点同时跑四组需要32卡，不作为本计划默认资源承诺。任务间没有共享optimizer或DDP通信组。

## 7. 时间和存储预估

历史BEVDepth单帧续训约0.237-0.239秒/步，对应100k纯更新约6.6小时；BEVFormer旧关键帧队列优化短程约0.441秒/步，对应40k约4.9小时。这些数值仅保留作旧配置参考，不能作为新历史融合方案的ETA。BEVDepth增加历史编码和head通道、BEVFormer更改读取路径与固定窗口评测后，需在阶段C重新测量训练/评测吞吐、显存和数据等待；两组并行但不同模型不预设同速。

每组95个候选共153,900个GT验证anchor，另有选中权重2,754个测试anchor。全相位计分数量不等于独立场景数量，也不包含历史图像前向成本；最终时间必须包含全部保存与评测，而不只把200k乘短程步时。

2026-10-17新三时刻资格验证的完整checkpoint实测：BEVDepth约931.2MB、BEVFormer约404.4MB。四组各保留100个checkpoint约249GiB；按16帧短测预测文件外推，checkpoint加评测约325GiB，预测框数量变化会改变此估算。部署时共享存储剩余约953GiB，第一轮启动门槛500GiB，第二轮250GiB；保持写入余量，不自动清理旧产物。标准用户quota客户端不可用，不能将文件系统剩余量当作独立用户quota的保证；新根真实资格验证已写入并恢复成功。源RGB、LiDAR和旧权重不整份复制。

## 8. 失败恢复和交付

每2k原子提交full-state，保留model、optimizer、schedule参数、rank RNG、采样绝对位置、实际覆盖计数和数据/代码身份。异常退出只诊断该任务，确认原因后从该新协议的最后完整checkpoint恢复；不自动改batch、模型配置、数据或初始化。计划内中断和真实失败分开记录，禁止重复启动同组任务。

完成判据不是进程结束：要求总预算完成、末尾checkpoint完整、最终覆盖无遗漏、全部合格验证候选成功、selected checkpoint合法、最终测试完整且成功退出。交付两模型的GT-only/Mixed详细指标、逐类AP、选中步数、数据曝光、训练与评测耗时、恢复/失败说明。只报告seed0离线结果，不宣称统计显著或闭环收益。

## 9. 当前准备状态

- 已完成：通用分层infos构建器、两模型三时刻适配、相位内速度、标签隔离、固定窗口预测、独立训练/评测入口、无放回采样、曝光计数、full-state恢复及12k选模门槛；69项针对性CPU测试通过。
- 已生成：远端独立`infos/`，GT train/val/test为10368/1620/2754，Virtual train为43011；源表hash与冻结划分匹配，源数据未改。
- 已通过：BEVDepth `qualification/bevdepth_8rank_attempt2`、BEVFormer `qualification/bevformer_8rank_attempt1`，各8卡20步、full-state恢复和16帧固定窗口验证，成功退出。BEVDepth首次启动因容器hostname无法解析而主动结束，尚未训练；后改用本机回环地址的静态rendezvous，原日志保留。正式入口仍要求同模型/数据/代码/协议的匹配资格凭证。
- 200k协议补充验证：新根`detection_5phase_200k_20261017`中，BEVDepth在`.162`、BEVFormer在`.164`各8卡20步，均在step2保存后恢复，start/resume全部exit0；每rank optimizer/RNG、恢复后的样本顺序、200k LR、历史特征响应和16帧验证合并通过。证据为`outputs/detection-temporal/20261017_200k/qualification_summary.json`。短程步时中位数0.331/0.440秒，仅用于功能与容量参考。69项模型回归和4项调度门槛测试通过。
- 正式启动：2026-10-17 12:39 UTC+8核验BEVDepth GT-only `.162`为120/200000、loss977.0471；Mixed `.164`为110/200000、loss1458.0162。两组各8个rank和8张设备均有对应训练进程；step1/2实际输入分别为8GT与4GT+4Virtual，协议除arm/mixed外一致，无resume或smoke权重继承，loss与梯度有限。尚无正式验证mAP；BEVFormer的两组均在第二轮等待，不是已开始训练。启动证据：`startup.json` (local-only artifact, not distributed)。初始loss处于warmup，两个不同step的值不用于优劣比较。旧实验不变，未推送代码。
