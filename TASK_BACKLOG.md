# TASK_BACKLOG.md

> 用途：给 Codex 作为任务池使用。  
> 原则：按优先级推进，每次只挑一个边界清晰、可验证的小任务执行。  
> 默认顺序：**先阶段一主链路，再阶段二旁路升级**。  
> 状态建议：`TODO / DOING / BLOCKED / DONE`

---

## 0. 使用说明

### 任务状态建议
- `TODO`：尚未开始
- `DOING`：正在进行
- `BLOCKED`：被数据、接口、依赖或决策阻塞
- `DONE`：已经完成并通过基本验收

### 优先级说明
- `P0`：必须先做，阻塞后续主线
- `P1`：强依赖主线闭环，尽快做
- `P2`：提升质量、效率、部署能力
- `P3`：阶段二升级或长期优化项

### 验收原则
每个任务完成时，都应至少给出：
1. 修改了什么
2. 修改了哪些文件
3. 运行了哪些命令
4. 哪些通过 / 哪些失败
5. 是否更新了文档
6. 是否影响了阶段一 / 阶段二边界

---

# 一、阶段一主链路（量产主线）

---

## A. 数据层与标签空间

### [P0][TODO] A1. 建立统一标签空间与 remap 常量表
**目标**  
建立统一地表标签空间，并把 RUGD / RELLIS-3D / RSCD 的 remap 表固化到代码和文档中。

**要求**
- 建立统一标签 ID 与名称定义
- 实现 `label_map.py` 或等价模块
- 固化 RUGD / RELLIS / RSCD -> unified 映射
- 未知类 / 未知颜色 fallback 到 `ignore`
- 提供映射单元测试

**交付物**
- `datasets/label_map.py`
- `datasets/remap_rules.py`
- `tests/test_label_maps.py`

**验收**
- remap 单测通过
- 文档与代码中的标签空间一致

---

### [P0][TODO] A2. 实现 RUGD 数据解析与 RGB mask 解码
**目标**  
支持 RUGD 的 color mask -> class id -> unified label 的完整链路。

**要求**
- 解析 `RUGD_annotation-colormap.txt`
- RGB mask 转单通道 class-id mask
- remap 到统一标签空间
- 未知颜色 warning + ignore fallback
- 提供可视化脚本

**交付物**
- `datasets/rugd_dataset.py`
- `tools/visualize_rugd_decode.py`
- `tests/test_rugd_decode.py`

**验收**
- 可视化脚本可运行
- class-id mask 生成正确
- remap 结果可人工抽检

---

### [P0][TODO] A3. 实现 RELLIS-3D 数据接入与 remap
**目标**  
支持 RELLIS-3D 的 segmentation label 读取与 unified remap。

**要求**
- 单独 adapter
- 单独 remap
- 保留 `source=rellis3d`
- 增加 per-source 调试可视化

**交付物**
- `datasets/rellis_dataset.py`
- `tests/test_rellis_remap.py`

**验收**
- 能正常构建样本索引
- remap 后类别分布合理

---

### [P0][TODO] A4. 实现 RSCD 接入（patch 级 surface/material supervision）
**目标**  
支持 RSCD 作为 surface/material 辅助监督使用。

**要求**
- 明确其不是完整像素级 scene segmentation 数据
- 支持 patch image + label 读取
- remap 到 unified surface labels
- 在 manifest 中标注任务类型为 `surface_aux`

**交付物**
- `datasets/rscd_dataset.py`
- `tests/test_rscd_adapter.py`

**验收**
- 可构建 train/val/test 索引
- label remap 正确
- 文档说明清晰

---

### [P0][TODO] A5. 设计并实现统一 manifest schema
**目标**  
定义统一 manifest，支撑检测、分割、传感器、后续融合。

**要求**
- 定义 schema
- 支持 image / det / seg / timestamp / sensor_ref / valid_tasks
- 支持不同 source 混合
- 提供 schema 验证脚本

**交付物**
- `tools/build_manifests.py`
- `tools/validate_manifest.py`
- `configs/data/*.yaml`

**验收**
- 可生成 train/val/test manifest
- manifest 验证通过

---

### [P0][TODO] A6. 数据统计与可视化工具
**目标**  
建立数据层 sanity-check 工具链。

**要求**
- 样本数量统计
- 每类像素占比统计
- per-source 分布统计
- 检测框尺寸分布
- overlay 可视化

**交付物**
- `tools/dataset_stats.py`
- `tools/visualize_sample.py`

**验收**
- 可生成统计报告
- 可快速人工抽查数据质量

---

## B. 检测 baseline（业务数据优先）

### [P0][TODO] B1. 接入现有 3000 张业务检测数据
**目标**  
把现有 Roboflow / YOLO 标注数据正式纳入训练管线。

**要求**
- 明确类别字典
- 支持 train/val/test 划分
- 保留原始标注与转换后格式
- 支持 COCO / YOLO 二选一统一加载

**交付物**
- `datasets/business_det_dataset.py`
- `tools/convert_roboflow_labels.py`

**验收**
- 数据可被 detection dataloader 正常读取
- 类别、框坐标、数量 sanity check 正常

---

### [P0][TODO] B2. 建立 detection-only baseline
**目标**  
基于 RTMDet / YOLO-style 参考起点建立检测单任务基线。

**要求**
- 支持 speed bump / bridge joint / pothole
- 配置训练脚本
- 配置评估脚本
- 支持可视化推理结果

**交付物**
- `models/detection_baseline.py`
- `engine/train_det.py`
- `engine/eval_det.py`
- `configs/train/detection_baseline.yaml`

**验收**
- 能完成 dry-run
- 能输出 mAP / Recall
- 能导出预测可视化

---

### [P1][TODO] B3. 增加 OBB 或几何辅助输出能力
**目标**  
如果需要 oriented box / 最近点 / 方向，先做检测分支扩展验证。

**要求**
- 不破坏 detection-only baseline
- 明确输出张量 shape
- 若暂时做不了 OBB，可先做 bbox + 关键点

**交付物**
- `models/heads/obb_head.py` 或等价实现
- `tests/test_det_head_shapes.py`

**验收**
- 输出结构与接口文档一致
- 可视化正确

---

## C. 分割 baseline（公开数据 + 自采补标）

### [P0][TODO] C1. 建立 segmentation-only baseline
**目标**  
基于 SegFormer-style / FPN-lite 方向建立地表分割单任务基线。

**要求**
- 支持 unified label space
- 可混合 RUGD / RELLIS / RSCD
- 输出 mIoU / per-class IoU
- 支持 confusion matrix

**交付物**
- `models/segmentation_baseline.py`
- `engine/train_seg.py`
- `engine/eval_seg.py`
- `configs/train/segmentation_baseline.yaml`

**验收**
- 训练 dry-run 正常
- 评估脚本正常
- 结果可视化正常

---

### [P1][TODO] C2. 实现混合源采样与 loss weighting
**目标**  
解决多数据源训练中的类别不平衡与 source 不平衡。

**要求**
- source-aware sampler
- class weighting
- optional focal / dice / ce 混合 loss
- per-source metrics

**交付物**
- `datasets/samplers.py`
- `losses/seg_losses.py`

**验收**
- 配置可控
- 可输出 per-source 指标

---

### [P1][TODO] C3. 追加自采地表分割小规模数据接入
**目标**  
把自采高价值样本纳入分割训练。

**要求**
- 独立 source 名称
- 与公开数据共同训练
- 支持优先采样

**交付物**
- `datasets/business_seg_dataset.py`
- 相关配置更新

**验收**
- 自采数据能够参与训练
- 可单独看 business-source 指标

---

## D. 统一视觉主干（阶段一核心）

### [P0][TODO] D1. 实现共享 Backbone + Neck
**目标**  
建立统一视觉主干，作为阶段一核心。

**要求**
- 参考 RTMDet + SegFormer-style
- 提供 P2 / P3 / P4 多尺度特征
- 明确 tensor shape
- 注释清楚各层输出用途

**交付物**
- `models/backbones/unified_backbone.py`
- `models/necks/unified_neck.py`
- `tests/test_backbone_shapes.py`

**验收**
- forward 可运行
- 各尺度 shape 与文档一致

---

### [P0][TODO] D2. 实现 OBB 检测头 + 分割头双头结构
**目标**  
共享主干，双任务输出。

**要求**
- 检测头输出 OBB / bbox + 几何辅助信息
- 分割头输出 surface logits
- 不引入黑盒风险头
- 明确 deployable outputs

**交付物**
- `models/unified_visual_model.py`
- `models/heads/det_head.py`
- `models/heads/seg_head.py`
- `tests/test_unified_model_forward.py`

**验收**
- 双头 forward 正常
- 输出张量 shape 明确
- 不越界到阶段二

---

### [P1][TODO] D3. 实现联合训练与任务权重机制
**目标**  
建立 detection + segmentation 的多任务训练能力。

**要求**
- 支持 joint loss
- 支持 task weighting
- 记录各任务 loss
- 支持单任务 / 双任务切换

**交付物**
- `engine/train_stage1_visual.py`
- `losses/multitask_losses.py`
- `configs/train/stage1_visual_multitask.yaml`

**验收**
- 训练可运行
- 单任务 / 双任务模式均可用

---

### [P1][TODO] D4. 部署版输出裁剪
**目标**  
部署版只保留必要输出。

**要求**
- 去除训练期辅助输出
- 保留 OBB / segmentation / 几何辅助 metadata
- 更新接口文档

**交付物**
- `models/unified_visual_model_deploy.py` 或 deploy mode
- 文档更新

**验收**
- 输出最小化
- 与 C++ 接口一致

---

## E. 时序传感器处理与 C++ 主链路

### [P0][TODO] E1. 定义时序传感器输入 schema
**目标**  
定义 IMU / wheel speed / speed / steering 的输入结构。

**要求**
- 明确时间窗
- 明确采样频率
- 明确字段名
- 明确归一化策略

**交付物**
- `docs/` 文档更新
- `schemas/sensor_schema.json` 或等价规范

**验收**
- Python / C++ 双侧字段一致

---

### [P0][TODO] E2. 实现时序传感器预处理模块
**目标**  
实现在线可用的时序滤波与 proxy 计算。

**要求**
- IMU 滤波
- 轮速滤波
- acc_z RMS
- jerk peak
- wheel_speed_delta
- slip proxy
- 不做黑盒 risk 回归

**交付物**
- `engine/sensor_preprocess.py`
- `tests/test_sensor_preprocess.py`

**验收**
- 输入输出稳定
- 可单独运行
- 结果可视化

---

### [P1][TODO] E3. 明确 C++ Late Fusion 输入输出接口
**目标**  
把视觉输出与传感器处理结果正式对接到 C++ 主链路。

**要求**
- OBB 输出结构
- segmentation 输出结构
- nearest point / direction / ROI metadata
- proxy 字段结构
- 规控接口字段定义

**交付物**
- `docs/cpp_integration_interface_table_v*.docx` 对应更新
- `schemas/*.json` 或接口头文件草案

**验收**
- Python / C++ 接口字段一一对应
- 联调文档清晰

---

### [P1][TODO] E4. 主链路 comparison / replay 模式
**目标**  
支持离线回放与联调。

**要求**
- 输入录像 + 传感器日志
- 输出 OBB / segmentation / proxy / late-fusion result
- 支持保存中间结果

**交付物**
- `tools/replay_stage1_pipeline.py`

**验收**
- 可离线 replay
- 便于调试规控逻辑

---

## F. 阶段一部署与导出

### [P1][TODO] F1. ONNX 导出
**目标**  
支持阶段一视觉模型导出。

**要求**
- 明确输入输出
- 不导出无用 head
- 动态 shape 策略清楚

**交付物**
- `tools/export_onnx_stage1.py`

**验收**
- 可导出
- ONNX 推理结果与 PyTorch 一致性基本可接受

---

### [P1][TODO] F2. TensorRT 推理验证
**目标**  
验证阶段一模型在目标平台上的基本可运行性。

**要求**
- FP16 优先
- 记录 latency / FPS
- 记录显存占用
- 标注不支持的算子

**交付物**
- `deploy/trt_benchmark.py`
- benchmark 报告

**验收**
- 有清晰的部署基线
- 问题可复现

---

### [P2][TODO] F3. INT8 / 裁剪 / 蒸馏策略预研
**目标**  
为量产优化做准备。

**要求**
- 不改变阶段一主链路逻辑
- 只做可选优化研究
- 输出单独报告

---

# 二、阶段二旁路升级（学习式 Sidecar）

---

## G. ROI 与数据闭环前置条件

### [P1][BLOCKED] G1. 定义轮迹 ROI 生成规则
**前置依赖**
- C++ 主链路已基本稳定
- 标定与轮迹几何规则已确认

**目标**
- 明确左 / 右轮迹 ROI 的图像生成方式
- 明确 ROI metadata 结构

---

### [P1][BLOCKED] G2. 定义图像帧 ↔ 未来轮迹响应窗口对齐策略
**目标**
- 明确用哪种方式配对图像与传感器响应
- 明确 Δt
- 明确用于训练的未来窗口定义

**备注**
这是阶段二的关键前置条件，未解决前不要实现 sidecar 训练。

---

### [P1][BLOCKED] G3. 定义物理 proxy 标签体系
**目标**
- 定义 acc_z RMS / jerk / wheel_speed_delta / slip_proxy 的计算方式
- 明确定义速度归一化 / 工况归一化
- 明确 soft label / bucket label / delta label

---

## H. 阶段二模型模块

### [P2][TODO] H1. 实现 ROI metadata -> GPU-side crop 接口
**目标**
- ROI 坐标作为动态输入
- 特征尽量留在 GPU
- 避免 CPU/GPU Ping-Pong

**要求**
- 先做占位实现也可以
- 后续可替换成 TensorRT Plugin

---

### [P2][TODO] H2. 实现多尺度 ROI 特征提取
**目标**
- 从 P2 / P3 / 可选 P4 提取 ROI 特征
- 避免只取 P4/P5 导致马赛克陷阱

**要求**
- 明确 tensor shape
- 支持多尺度拼接或融合

---

### [P2][TODO] H3. 实现时序 sensor token encoder
**目标**
- 将 IMU / wheel speed / speed / steering 等编码为 sensor tokens

**要求**
- 轻量
- 明确 token shape
- 支持 summary token 或少量多 token 形式

---

### [P2][TODO] H4. 实现局部 cross-attention refinement 模块
**目标**
- Query = sensor tokens
- Key / Value = ROI visual tokens
- 只在 wheel-track ROI 内运行

**要求**
- 不做全图 attention
- 支持低频 / 异步 sidecar
- 输出 delta / bucket / confidence

---

### [P2][TODO] H5. 实现 gating-compatible sidecar 输出接口
**目标**
- sidecar 输出必须可被 C++ 门控消费

**要求**
- consistency check 所需字段
- confidence 字段
- temporal stability 所需字段
- 可丢弃 / 可回退

---

## I. 阶段二训练与评估

### [P2][BLOCKED] I1. sidecar 训练数据构建
**前置依赖**
- G1 / G2 / G3 完成

**目标**
- 构建 ROI-level 训练样本
- 图像 / ROI / 传感器窗口 / proxy 标签统一打包

---

### [P2][TODO] I2. refinement 训练脚本
**目标**
- 训练局部 refinement sidecar

**要求**
- 优先学习 refinement delta 或风险分桶
- 不学绝对 score
- 支持 bucket / delta / confidence 多头配置

---

### [P2][TODO] I3. mainline vs sidecar comparison 模式
**目标**
- 对比主链路与 sidecar 的差异
- 记录 disagreement 样本
- 支持离线分析

---

### [P2][TODO] I4. 旁路 A/B 验证工具
**目标**
- sidecar 不影响主链路
- 统计通过率 / 丢弃率 / 提升样本占比
- 支持灰度验证

---

# 三、工程质量与文档维护

---

## J. 测试与文档

### [P0][TODO] J1. 补齐数据层单元测试
### [P1][TODO] J2. 补齐模型 shape 测试
### [P1][TODO] J3. 补齐 train / infer smoke tests
### [P1][TODO] J4. 文档联动更新自动检查
### [P2][TODO] J5. benchmark 报告模板与自动汇总

---

# 四、当前最推荐的执行顺序

---

## 第一批（立刻做）
1. A1 统一标签空间
2. A2 RUGD 接入
3. A3 RELLIS-3D 接入
4. A4 RSCD 接入
5. A5 统一 manifest
6. A6 数据统计与可视化

## 第二批
7. B1 业务检测数据接入
8. B2 detection-only baseline
9. C1 segmentation-only baseline
10. C2 混合源训练机制

## 第三批
11. D1 共享 backbone
12. D2 双头模型
13. D3 联合训练
14. D4 部署版输出裁剪

## 第四批
15. E1 传感器 schema
16. E2 传感器预处理
17. E3 C++ 接口
18. E4 replay / comparison 模式

## 第五批
19. F1 ONNX 导出
20. F2 TensorRT 验证
21. F3 INT8 / 裁剪预研

## 第六批（阶段二前置定义）
22. G1 ROI 规则
23. G2 时序对齐策略
24. G3 proxy 标签体系

## 第七批（阶段二实现）
25. H1 GPU-side ROI crop 接口
26. H2 多尺度 ROI 特征
27. H3 sensor token encoder
28. H4 local cross-attention refinement
29. H5 gating-compatible output

## 第八批（阶段二验证）
30. I1 sidecar 训练数据构建
31. I2 refinement 训练脚本
32. I3 comparison 模式
33. I4 旁路 A/B 验证工具

---

# 五、推荐给 Codex 的执行规则

1. 每次只从 backlog 里挑 **一个任务**
2. 每个任务都要配合：
   - `TASK_TEMPLATE.md`
   - `CODEX_START_PROMPT.md`
   - `AGENTS.md`
3. 对于 `BLOCKED` 任务，不要擅自实现，先收敛定义
4. 阶段一未稳定前，不要开启阶段二模型实现
5. 任何实现都必须可运行、可验证、可 review、可回退
