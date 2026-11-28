# 五模型 GT / GT+Virtual 正式实验

本轮以同一模型的 GT-only 与 GT+Virtual 为配对对照，共五批、十个 seed0 实验。上一批两组完成训练、验证选模和测试后，调度程序自动启动下一批。

| 批次 | 模型 | GT-only | GT+Virtual |
| --- | --- | --- | --- |
| 1 | PolarFormer | 总计 100k，8 HCU；预算调整续训 | 总计 100k，8 HCU；预算调整续训 |
| 2 | SparseBEV | 200k，8 HCU | 200k，8 HCU |
| 3 | StreamPETR | 200k，8 HCU | 200k，8 HCU |
| 4 | BEVDet4D | 200k，8 HCU | 200k，8 HCU |
| 5 | BEVFormer v2 | 200k，8 HCU | 200k，8 HCU |

## 训练与评测

以下为原始 200k 方案。PolarFormer 的后续 100k 预算调整见下一节；其他四模型仍沿用完整 200k 方案。

- 复用五相位 2 Hz infos，保留原始 10 Hz 帧及因果历史。GT train 10,368、Virtual train 43,011；共同 GT val 1,620、GT test 2,754。分组和源数据不变。
- 两组均从同一 ImageNet ResNet50 初始化独立从头训练，seed0、FP32、global batch 8、每 rank 一个样本、每 rank 两个 DataLoader workers。使用各模型已通过八卡恢复验证的原生配方。
- GT-only 每步 8 GT；Mixed 每步 4 GT + 4 Virtual。200k 对应分别抽取 160 万 GT，或 80 万 GT + 80 万 Virtual。比较的是相同步数和 batch 下的域组成，墙钟时间可能不同。
- 每组从起点使用完整 200k cosine schedule，500 步 warmup。资格验证的 checkpoint 只用于启动条件检查，不作为正式初始化。
- 每 2k 保存完整状态。训练结束后评测 12k 到 200k 的 95 个候选；候选须覆盖全部所用训练 anchors。按共同 GT 验证集十类 mAP 最大值选模，并列取较早 step，随后在共同 GT test 上评测所选权重一次。
- 评测使用八卡独立固定历史窗口，保留样本身份、合并和完整性凭证。测试集不用于选模。

## PolarFormer 100k 预算调整

用户选择两组从完整 checkpoint 续训至**总计 100,000 步**，不是追加 100k，也不是重新初始化。共同交接点为 `checkpoint_006000`：恢复模型、AdamW 状态、各 rank RNG 和已消费样本计数。第 6,001 步沿用第 6,000 步的学习率，之后以 cosine 平滑下降，在第 100,000 步到达原配方的最低学习率。前 6k 仍来自原 200k schedule，因此本轮应描述为“200k schedule 起步后调整为 100k 的 full-state continuation”，不能当成从零设定的 100k 实验。

两组的 FP32、seed0、global batch 8、数据划分、采样和原生 PolarFormer 计算路径不变；保留已实施的 NUMA affinity。最终累计抽取量为 GT-only 80 万 GT，Mixed 40 万 GT + 40 万 Virtual。每 2k 保存完整状态；验证候选改为 12k 至 100k 的 45 个，仍按共同 GT val 十类 mAP 选模，再对所选权重进行一次共同 GT test。候选间隔和选择规则不变，但候选数量少于原 200k 方案。

独立续训共享目录为：

```text
$EXPERIMENTS_ROOT/polarformer_100k_continuation_20261018/
```

节点本地产物位于 `/root/yanglei/experiments/polarformer_100k_continuation_20261018/runs/polarformer/<arm>/`。`transitions/` 保存父 checkpoint、原协议和源码标识，`handoff/` 保存交接记录；原实验目录、权重和日志保留。原调度器等待这两组完成训练和评测后，接续其余四模型的 200k 任务。

本次还在独立节点验证了参数组合并和日志同步优化：同批次短窗口步时由 0.7310 秒降至 0.6140 秒，但梯度对照超过预设数值容差，**未部署到正式训练**。上游模型源码保持原样，正式续训使用 `execution=legacy`；不能把该候选的 16.0% 测速收益算作已实现的训练加速。原始对照记录在旧 campaign 的 `performance/polarformer_operator_100k/comparison_acceptance.json`。

2026-10-18 23:02（UTC+8）已核实两组进入实际续训，首步均为 6,001，学习率均为 `0.00019955678792874562`。两组各八个 rank 均完成严格模型加载、optimizer step=6,000 和 RNG 恢复；保留原 677 个 optimizer 参数组与 643 个有效参数状态。旧任务停止前最后记录为 6,030 / 6,020，checkpoint 后的尾部更新不计入新分支。独立节点上的八卡恢复和 16 样本评测已通过，但不属于正式 mAP 结果。

本地续训快照：`polarformer-100k-continuation.json` (local-only artifact, not distributed)。其中包括交接、首步学习率、各 rank 恢复状态和最近训练窗口；后续状态仍以远端运行日志为准。

## 节点与存储

GT-only 使用 `node-136`，GT+Virtual 使用 `node-135`，同批通过双节点 ready/release 屏障启动。每批启动前检查两台节点均无设备进程；占用时等待，不影响已有任务。

共享目录：

```text
$EXPERIMENTS_ROOT/detection_five_200k_20261018/
  config.json                 # 节点、数据、环境、资格凭证、输出位置
  campaign_manifest.json      # 预算、划分、hash、评测和保留策略
  campaign_status.json        # 当前批次与运行/等待/阻塞状态
  code/                       # 来自已验证版本的独立源码快照
  control/                    # 两组 ready、release、进展、完成或失败记录
  logs/                       # 各组训练/评测日志及退出状态
```

checkpoint 和评测产物写入各自节点本地盘：

```text
/root/yanglei/experiments/detection_five_200k_20261018/runs/<model>/<arm>/
```

训练和 95 候选评测期间保留全部中间状态。每组全部评测完成后，保留所选最佳与最终 200k 的完整模型、optimizer 和各 rank 恢复状态，并保留全部指标、选模记录和预测。未选中候选的原始预测无损压缩为 `.json.gz`；本组未选中的中间 checkpoint 才释放，记录在 `retention.json`。原有实验产物不参与清理。

## 调度

实现位于 [`tasks/detection_3d/campaign.py`](../tasks/detection_3d/campaign.py)。只允许一次 coordinator claim；同一节点设独占 worker lock，并在实际开始计算前再次检查占用。任一组失败会阻断后续批次，另一组保留运行，不自动重提。

首次启动命令：

```bash
python3 $EXPERIMENTS_ROOT/detection_five_200k_20261018/code/tasks/detection_3d/campaign.py \
  launch --config $EXPERIMENTS_ROOT/detection_five_200k_20261018/config.json
```

coordinator 在远端独立进程中持续调度，不依赖本地窗口保持打开。重复执行启动命令会被独占 claim 拒绝。

## 启动记录

2026-10-18 21:50（UTC+8）核实，第一批已进入实际训练，其他四批等待自动接续：

| PolarFormer 组别 | 节点 | 已核实 step | Total loss | 每步耗时 |
| --- | --- | --- | --- | --- |
| GT-only | `.136`，8 HCU | 90 / 200000 | 15.6484 | 0.719 秒 |
| GT+Virtual | `.135`，8 HCU | 80 / 200000 | 17.3373 | 0.712 秒 |

两组近期取数等待约 5–9 毫秒。上表为启动快照，不能作为最终训练进度或性能对比。远端当前状态以 `campaign_status.json` 和 `control/*status.json` 为准。

## PolarFormer 运行效率

2026-10-18 22:19（UTC+8），在两组正在运行的进程上同时应用了按 HCU PCI / NUMA 拓扑分配的 CPU affinity。没有重启、回退 step 或修改冻结的模型源码、FP32、batch、seed、采样、LR、200k 预算和评测协议。HIP/RCCL 已限制 affinity 的辅助线程保持原绑定；每组 8 个 rank 及其 DataLoader 共 32 个进程的 272 个线程均有可恢复记录。

| 组别 | 优化前步时中位数 | 优化后步时中位数 | 步时缩短 | 优化后短时平均 HCU 利用率 |
| --- | --- | --- | --- | --- |
| GT-only | 0.7161 秒 | 0.6965 秒 | 2.7% | 37.3% |
| GT+Virtual | 0.7213 秒 | 0.6957 秒 | 3.6% | 39.6% |

优化前各取最近 40 条训练记录，优化后跳过最初 20 步，再分别取 20 / 21 条记录（每 10 步记录一次）。优化后的取数等待中位数为 5.1 / 5.5 ms。利用率分别来自优化前每卡 10 次、优化后每卡 24 次 SMI 瞬时采样，不是 profiler 核占用率；它会明显波动，不能以显存驻留或单次峰值替代。此为不同训练 step 的短窗口观察，不是同一批数据的严格配对回放或最终收敛比较。

当时两组已到 2500 / 2470 步，`checkpoint_002000` 均为 complete，八卡 affinity 无不匹配。按优化后步时外推，剩余纯训练约 38.2 小时，较原步时约省 1.1 / 1.4 小时；checkpoint 保存、95 候选验证与最终测试另计。没有通过扩大 batch 或降低精度来追求更高利用率，低利用率尚未根治。

工具为 [`runtime_affinity.py`](../tasks/detection_3d/runtime_affinity.py)，仅适用于八卡、独立 NUMA domain、无设备重映射的显式目标容器，不自动作用于后续模型或其他任务。应用失败会恢复原 affinity；恢复时检查线程身份与宿主机，避免操作复用的 PID。针对性测试共 9 项通过，相关文件 Ruff 通过。

本地结果：`polarformer-efficiency.json` (local-only artifact, not distributed)。远端原始采样、线程原绑定和应用结果在 campaign 的 `performance/polarformer_20261018/`；`.v2.before.json` 为实际应用前基线，`.after.json` 为稳定窗口，`.affinity.json` 为回退凭证。早期保护性预检因运行库已有线程绑定而拒绝应用，未改变训练；部署的 `runtime_affinity_v2.py` 保留这些绑定后成功应用。该文件名是工具修订号，与 BEVFormer v2 无关。

如需撤回，在对应节点执行，不需要停止训练：

```bash
python3 $EXPERIMENTS_ROOT/detection_five_200k_20261018/performance/polarformer_20261018/runtime_affinity_v2.py \
  --restore --receipt $EXPERIMENTS_ROOT/detection_five_200k_20261018/performance/polarformer_20261018/<arm>.affinity.json
```
