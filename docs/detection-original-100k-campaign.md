# 原始分辨率三模型100K对照

本轮模型为BEVFormer、BEVFormer v2、BEVDet4D，每个模型独立训练GT-only和GT+Virtual两组，共六个run。每组单节点8张HCU，六组并发。新建100K实验，从同一ImageNet ResNet50初始化，不延长旧200K schedule。SparseBEV不属于本轮。

| 模型 | GT-only | GT+Virtual |
|---|---|---|
| BEVFormer | node-162 | node-164 |
| BEVFormer v2 | node-125 | node-126 |
| BEVDet4D | node-135 | node-136 |

## 输入与协议

- 原始输入为本项目GT/Virtual数据集已存储的1280x704 RGB。四相机，scale=1，不再缩为800x440，也没有裁剪；1280x704本身满足32倍数要求。
- 相机内参与投影使用单位图像变换。BEVDet4D同步使用704x1280 view-transformer frustum和单位post-rotation；v2辅助目标与Instances边界使用704x1280。
- 沿用完整five-phase infos：原始10Hz帧划为五个交错2Hz锚点相位，历史只读传感器，只有当前锚点提供标签，数据与划分不变。不同模型保留其原来的历史窗口。
- seed0、FP32、per-rank batch1、global batch8、workers2。GT-only每步8GT；Mixed每步4GT+4Virtual。100K分别累计80万GT、40万GT+40万Virtual抽样。
- 从第一步设置100K cosine，500步warmup；保持各模型原有AdamW、学习率与梯度裁剪配置。
- 每2000步保存完整模型、optimizer、8rank RNG与已消费sampler状态；12000至100000每2000步验证，共45候选。验证集1620帧，测试集2754帧，共同GT评测、8rank固定历史窗口、无重复缺失检查。
- 按验证mAP最高选模，同分取较早step；选中checkpoint只在最终GT test评一次。保留val与test各自结果，可在论文中并列，不用test挑模型。缺少真实attribute标注，因此不报告官方NDS/mAAE。

## 启动与验收

三个模型先分别执行匹配100K/1280x704配置的8rank资格检查：2步保存、完整恢复至4步、16个GT样本评测、历史特征响应。资格检查的每rank输入凭证记录真实tensor尺寸。通过后，统一release时间启动六组正式训练；资格检查不属于100K正式run。

远端根目录：`$EXPERIMENTS_ROOT/detection_original_100k_20261019`。
冻结代码与本轮配置在该根目录，已有实验和原始输入以只读方式挂载。

- 总状态：`status.json`；总清单：`campaign_manifest.json`。
- 模型配置：`<model>/config.json`；共享训练日志：`<model>/logs/<model>_<arm>.log`。
- 节点本地训练目录：`/root/yanglei/experiments/detection_original_100k_20261019/runs/<model>/<arm>`，须登录表中对应节点读取。
- 小型状态同步：`<model>/control/<model>_<arm>.status.json`；退出、失败与最终验收凭证同属该模型目录。
- 资格检查：`qualification/<model>`及`logs/qualification_<model>_*`。

启动验收要求六组都记录首步有限loss/梯度、真实1280x704 tensor、8个rank以及固定100K协议。运行不代表完成训练或取得正式mAP。失败保留现场，不自动无限重试。全部训练、选模和最终测试成功后，按既有策略保留最佳与最终完整状态，并无损压缩未选中候选的预测。

同预算同输入的两组用于分析Virtual抽样替换一半GT的作用。跨模型步数相同不代表计算量相同；本轮与旧800x448实验的差异同时包含输入分辨率和训练预算，不能全部归因于Virtual。
