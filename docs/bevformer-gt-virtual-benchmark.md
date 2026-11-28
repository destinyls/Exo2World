# BEVFormer: Virtual RGB 的三维检测实验

本实验将 Virtual RGB 的下游价值从轨迹规划扩展到相机三维目标检测。比较问题是：在同一 GT 测试集上、相同模型和优化预算下，以 Virtual 数据替换部分 GT 抽样能否改善检测性能。

## 数据与模型

复用 `diffusiondrive_gt_virtual_1280_20261011_v2/infos` 的冻结划分和坐标转换，不重新划分场景。GT train 为 10,368 个 anchor，Virtual train 为 43,011 个，GT val/test 分别为 340/578 个。检测不要求未来轨迹完整，因此不沿用规划评测的 220/374 样本过滤。训练时使用现有 10 Hz 数据的五个交错 2 Hz phase，每个时序队列只能来自同一场景和 phase。

首轮采用官方 BEVFormer-Tiny V1：ResNet-50、50×50 BEV、900 queries、3 层 encoder、6 层 decoder、长度为 3 的历史队列。四相机顺序固定为 FRONT、RIGHT、LEFT、BACK。1280×704 图像等比例缩放为 800×440，再向下 padding 到 800×448；内参和投影矩阵同步缩放，不裁剪图像、不二次改写源标定。时序旋转中心明确设为 25,25。

ImageNet ResNet-50 为各组共同 backbone 初始化，检测头独立随机初始化。DiffusionDrive 的 Stage1 权重不能用于 BEVFormer。真实 ego pose 用于历史 BEV 位姿变换；源数据没有测量 CAN bus，18 维向量中未提供的动力学项为零，不把这些零值宣称为真实 CAN 数据。

## 检测指标

采用 nuScenes-devkit 的中心距离匹配和 AP/TP 误差计算，报告十类 mAP、各类别 AP、类别标注数量，以及可计算的 mATE、mASE、mAOE、mAVE。固定类别集，不能根据结果临时删掉低分或缺失类别；额外的有标注类别均值须与十类均值区别展示。

这里不是官方 nuScenes leaderboard 协议。GT 的点数元数据全部为零，不能使用 `num_pts > 0` 删除这些有效框。评测保留 `valid_flag` 有效标注，使用官方类别距离范围，不应用点数过滤或 bicycle-rack 过滤。GT、Virtual 均没有属性标签，不计算 mAAE 或 NDS。速度为数据转换链路派生值，不等同于独立测量速度。不同模型的指标只有在同一适配协议下才可直接比较。

## 执行阶段

首先开展独立的短程资格测试：GT 和 Virtual 均完成真实前向、有限 loss、反向和参数更新；保存并严格恢复模型和 optimizer；在按时间排序的 GT val 子集完成时序预测；使用完美预测检查匹配、坐标和指标链路。短程随机检测头的 AP 不能用作正式结果，也不能据此判断 Virtual 收益。

按用户最新决定，正式实验仅保留 GT+Virtual 40k、GT-only 40k，先执行 seed0。每卡 batch 1、八卡全局 batch 8，Mixed 每步 4 GT + 4 Virtual；这与 DiffusionDrive 的 batch 48 不同，不能跨模型按步数解释等样本曝光。两组各有 20 个候选 checkpoint，每 2,000 步保存，仅按 GT val 的十类 mAP 最大值选模，并列取更早 step，最终评测共同 GT test。AdamW 基础学习率 2e-4、backbone 倍率 0.1、500 步 warmup、按完整 40,000 步预算设置 cosine schedule。

GT-only 40k 抽样 32 万 GT；Mixed 40k 为 16 万 GT + 16 万 Virtual。等预算结论是替换一半 GT 抽样的效果，不是保持 GT 曝光不变额外加入 Virtual。多卡时序评测按整条 scene/phase 分片，不能跨 rank 交错同一序列的历史 BEV。每个候选保存模型、optimizer、步数和各 rank 的随机数/采样状态，支持原预算内 full-state 恢复。

## 实现与环境

实现位于 `reproductions/bevformer/`。官方 BEVFormer 固定为 `66b65f3a1f58caf0507cb2a971b9c0e7f842376c`；MMDetection3D v1.0.0rc6 固定为 `47285b3f1e9dba358e98fcd12e523cfd0769c876`。为匹配现有 HCU 编译环境，将 MMDetection3D 的 MMCV 版本上限从 1.7.0 放宽到 1.7.2；V1 注册入口跳过无关 V2/DD3D 导入。

另有一项空标注兼容修复：旧 MMDetection sampler 在无正样本时返回 `(0,4)` 的二维空框，不能直接赋给 BEVFormer 的 `(0,9)` 三维回归目标。`BEVFormerHead._get_target_single` 现在仅在正样本非空时赋值。空场景仍参与背景分类训练，不删样本、不重采样，正常非空框路径不变；两组共用此修复。`check_empty_targets.py` 使用实际检测 head 检查空框和非空框的目标维度、loss 与反向梯度。

新的依赖、缓存、输出放在独立实验目录，已有环境及数据只读挂载。资格测试使用独立运行目录，不能覆盖既有结果。

```bash
export BEVFORMER_ROOT=/path/to/experiments/bevformer_gt_virtual
bash "$BEVFORMER_ROOT/code/runtime.sh" "$BEVFORMER_ROOT/code/qualify.py" \
  --infos /path/to/accepted_planning_experiment/infos \
  --pretrained "$BEVFORMER_ROOT/weights/resnet50-0676ba61.pth" \
  --output "$BEVFORMER_ROOT/qualification/attempt1" --steps 6 --seed 0
```

## 当前结果（2026-10-15）

单卡资格测试已完成：GT/Virtual 各 3 次参数更新，全部 loss 和梯度有限；模型及 optimizer 严格恢复成功；6 个 GT val 帧的时序检测完成，完美预测的有标注类别 mAP 为 1.0。八卡测试完成 2 次混合训练更新及 16 个 GT val 帧的分布式评测，成功退出。初次八卡启动的容器主机名解析问题通过显式 IPv4 loopback rendezvous 解决，未修改服务器 DNS。

实验共用根目录由 `BEVFORMER_ROOT` 指定。两组采用双节点并行：GT+Virtual 40k 与 GT-only 40k 各使用一个独立节点和容器。每组仍是八卡全局 batch 8，共用同一镜像、冻结代码和初始化，不把两组组成一个 16-rank 训练任务。已有环境与源数据只读；新依赖放在独立 `python_deps`。具体部署地址保存在本地配置中，不随源码发布；整理源码不会变更已有运行任务。

`campaign_protocol_40k_only.json` 保留原研究协议，附加执行分配在 `parallel/assignment.json`。GT-only 的独立入口为 `parallel/launch_parallel.py`，启动时核对冻结代码哈希，并拒绝覆盖或重复运行。两组真实进度均查 `runs/<arm>_seed0/status.json`；Mixed 的退出凭证为 `logs/gt_virtual_40k_seed0.exit.json`，GT-only 则为 `logs/parallel_gt_only_40k_seed0.exit.json`，其 coordinator 状态为 `parallel/status_gt_only_40k_seed0.json`。

为保留 Mixed 当前进程及其正常退出凭证，原顺序 coordinator 不被杀掉。`logs/gt_only_40k_seed0.log` 现在是明确的 delegation guard，不是真实训练日志；该占位会阻止旧 coordinator 再次启动 GT-only。Mixed 完成后，旧 coordinator 因 guard 遇到的 FileExistsError 是计划内交接，不是模型训练失败，不能据此重启任何一组。是否完成以对应训练/评测状态及实际退出凭证为准；不能把旧 `campaign_status.json` 的排队列表当成当前并行分配。

GT-only 10k 已按用户要求取消，停止前最后记录为 420 步、total loss 10.9362，相关进程确认退出。这是计划调整，不是训练失败；原日志、已有产物、`campaign_protocol.json` 及旧启动快照均保留，不作为正式对照结果。取消凭证为 `campaign_change_40k_only.json`，旧启动器备份于 `revision_backups/launch.three_arm.py`。两组 40k 从共同 ImageNet 初始化独立训练，不继承已取消 10k 组的参数或 optimizer。启动器在开始前检查两组输出和日志均不存在，拒绝重复启动或覆盖结果。

首次 Mixed 40k 尝试在记录到 30 步后触发上述空标注维度错误，尚未保存 checkpoint。修复后真实检测 head 的空框/非空框目标计算、有限 loss 和反向均通过，凭证为 `empty_gt_regression.json`。该尝试的日志、退出凭证、运行目录和代码协议完整归档于 `failed_attempts/gt_virtual_40k_seed0_empty_targets/`，`retry_empty_gt_fix.json` 记录位置映射；随后按原 seed0 和原初始化从零重新启动，不延长或修改 40k 预算。

历史启动快照（2026-10-15 22:46，UTC+8）：GT+Virtual 40k seed0 达到 100/40000，total loss 15.9988、gradient norm 12.6755，8 个 rank 实际运行，已越过此前出错位置。当时 GT-only 尚在排队，此执行安排已被双节点并行替代。历史证据保留在 `outputs/bevformer-benchmark/20261015_qualification/two_arm_startup_verified.json`，不能作为实时状态。

并行启动验证（2026-10-15 23:00，UTC+8）：GT-only 在 `.164` 达到 30/40000，loss 16.7298；Mixed 在 `.136` 持续推进至 640/40000，loss 9.7925。两组均有8个真实训练rank、梯度有限，初始化/数据划分/预算/batch的manifest一致，Mixed原8个进程PID未改变。证据为 `outputs/bevformer-benchmark/20261015_qualification/parallel_startup_verified.json`。两组所在步数不同，不能用此时的loss大小判断哪组性能更好。

数据凭证的 `scenes` 统计 scene/phase 时序单元，因此 GT train 为 640 个时序单元，对应 128 个源场景，不是增加了训练场景。

这些短程结果只证明链路可执行，不构成检测性能或 Virtual 增益结论。正式结果尚未产生，须等待各组完整训练、20 个验证候选选模和共同 GT test 评测。

## CPU 输入线程优化

2026-10-15 实测原 OpenCV 默认每个 rank 使用128个线程，两组容器各约1200个线程；训练近期约1.5秒/步。独立CPU输入测试比较128/1/2/4线程，在GT和Virtual各6个固定anchor上，单线程与原路径的图像、标注、元数据及处理后Python/NumPy/Torch随机状态指纹一致。单线程输入处理中位耗时分别为0.645/0.703秒，原128线程为0.892/0.958秒；这是输入阶段的微基准，不是整步训练加速率。

`profile_input.py` 保存上述性能与等价性凭证；`benchmark_thread_cap.py` 仅设置 `cv2.setNumThreads(1)`、记录输入耗时，并调用远端未修改的冻结 `code/benchmark.py`。不改变精度、模型、图像尺寸、历史队列、batch、1:1抽样、学习率或验证选模规则，不新增预取或改写随机增强。

`switch_thread_cap.py` 为每组独立等待完整 `checkpoint_002000`，核对full-state、8份rank RNG及原进程身份后，才向该组原torchrun发送SIGTERM，待其所有rank退出，再从同一checkpoint恢复。原配置、manifest、状态和日志保留，冻结协议不覆盖。门控不通过不启动替代任务，也不自动重试失败训练。

切换阶段查 `parallel/thread_cap_<arm>/status.json`；计划内停止凭证为该目录 `handoff.json`。恢复后的真实日志/最终退出凭证为 `logs/thread_cap_<arm>_seed0.log` 和同名 `.exit.json`。旧两组进程的退出码1源于本次计划内SIGTERM交接，不是模型训练失败；原delegation guard继续保留，禁止按旧coordinator状态重复启动。

两组均已从完整2000步恢复，8个rank首步均为2001，首个采样索引与各rank保存的sampler状态逐一吻合；训练manifest未变，后续LR符合原cosine公式，记录中的loss/梯度均有限。验收快照为GT-only 2180步、Mixed 2970步，各8个新rank，原rank全部退出。没有丢弃已保存checkpoint或重新初始化实验。

| 组别 | 原每步均值 | 优化后每步均值 | 吞吐提升 | 对照窗口 |
| --- | ---: | ---: | ---: | --- |
| GT-only40k | 1.476秒 | 1.164秒 | 26.8% | 原1710-2000，后2010-2180 |
| GT+Virtual40k | 1.496秒 | 1.114秒 | 34.4% | 原1710-2000，后2680-2970 |

表中是每10步输出一次的训练记录均值，不包含checkpoint保存与最终评测耗时，窗口分别为30/18及30/30条记录，不是重复同一batch的受控微基准。每组容器线程数由约1200降至189/190，实际每rank23线程。显存没有刻意填满，batch和精度均保持不变。10项本地回归通过，实测证据在 `outputs/bevformer-benchmark/20261015_qualification/thread_cap_verified.json`；该性能优化不构成检测精度改善结论。

## 验证集引导的 Mixed 续训

2026-10-16 已确认上一轮两组 seed0 完成。Mixed 的最高 GT val 十类 mAP 为
16.1694%，位于18k；40k末尾为14.8899%。因此新增实验从验证选中的18k完整状态分叉，
不是从末尾权重直接拉长原schedule，也不覆盖原40k公平对照结果。

本轮保留BEVFormer-Tiny、四相机、三帧历史、FP32、八卡batch8、每步4GT+4Virtual和冻结划分。
恢复模型及AdamW moments，新阶段学习率2e-5，backbone倍率0.1，最多新增10k更新，
cosine衰减到基础LR的1%。每1k步验证全部340个GT val anchor，连续3次未超过此前最优
0.01个百分点则早停。选模仍取实际mAP最高者，并列选较早步；原18k权重也作为候选，
防止新阶段退化后仍替换已接受的模型。选定后只进行一次共同578样本GT test评测。

输入优化采用每rank两个spawn CPU worker、每worker预取两个batch，限制OpenCV和worker
PyTorch线程为1。先以相同初始checkpoint、相同40步采样计划做同步/预取八卡对照，
逐rank核对前8步图像、框、标签、标定及元数据指纹；去掉前10步预热，按每步最慢rank计时。
吞吐改善至少5%才采用预取，否则保持同步。该速度不包含模型初始化、验证和保存时间。

为使worker调度和checkpoint恢复不改变样本，增强按seed/rank/step确定，独立于模型随机状态；
这是新一轮调优明确记录的RNG协议变化，不宣称与旧训练逐位等价。恢复时从已消费步数重新生成
预取计划，保留八份模型RNG、optimizer、schedule和验证历史。源数据、原环境、原实验只读，
新代码、缓存、日志和checkpoint使用独立目录。入口及命令见
[BEVFormer README](../tasks/detection_3d/bevformer/README.md#validation-guided-continuation)。

这轮结果只能作为继续调优后的性能，不能与GT-only40k再声称相同预算；是否提升须等待
验证选模与最终测试，不能用loss下降或运行速度代替精度结论。

2026-10-16八卡性能对照已通过：同步1.10697秒/步，双worker预取0.44085秒/步，
吞吐约2.51倍，步耗时减少60.2%。每rank前8步输入指纹一致，两次40步训练均成功退出、
loss/梯度有限。两次运行最大loss绝对差1.64e-4，不宣称GPU逐位一致。资格测试的40步更新
不会带入正式续训，正式任务重新从原18k完整状态初始化。
本地凭证：`outputs/bevformer-benchmark/20261016_mixed_continuation/prefetch_gate.json`。
