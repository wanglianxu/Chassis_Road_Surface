# AGENTS.md

请先阅读本文件，再开始任何实现工作。

## 1. 项目目标

本仓库用于实现一个面向汽车底盘路面感知的系统，目标包括：

- 识别减速带、桥接缝、坑洼等结构异常
- 理解前方地表语义（asphalt / concrete / gravel / dirt / mud / grass / sand / snow / ice / water）
- 结合 IMU、轮速、车速、转角等信号进行显式后融合
- 输出可直接服务规控的结果，例如：
  - OBB 检测结果
  - 地表语义分割
  - 左右轮迹风险
  - terrain cost map
  - slow-down zone
  - 控制 / 规划接口输出

项目分为两个阶段：

- **阶段一：可量产主线**
  - 统一视觉主干
  - OBB 检测头
  - 地表语义分割头
  - 在线时序传感器处理
  - **C++ 显式 Late Fusion**
  - 面向规控的接口输出

- **阶段二：受控学习式升级**
  - 只在 wheel-track ROI 内做局部学习式融合
  - 作为旁路增强，不接管主链路
  - 必须受 C++ 门控
  - 必须可开关、可回退、可灰度验证

---

## 2. 总体原则

默认实现倾向必须满足以下原则：

1. **先做稳，再做强**
2. **先做阶段一，再做阶段二**
3. **先保证可解释性，再考虑学习式增强**
4. **优先保证量产可落地，而不是端到端炫技**
5. **优先选择更简单、更明确、更易测试、更易和 C++ 集成的方案**

当存在多个实现方案时，默认优先选择：
- 更易部署
- 更易调试
- 更易验证
- 更少黑盒
- 更少跨模块耦合

---

## 3. 阶段边界（必须严格遵守）

### 3.1 阶段一允许做什么

阶段一允许实现：

- 统一视觉 Backbone + Neck
- OBB 检测头
- 地表语义分割头
- 在线时序传感器处理模块
- 物理 proxy 计算
- C++ 显式 Late Fusion
- 规控接口输出
- 数据管线、训练脚本、验证脚本、可视化脚本
- 离线工具链（例如 DA-V2 用于数据清洗、难例筛选）

### 3.2 阶段一禁止做什么

阶段一**禁止**实现以下内容，除非用户明确改 scope：

- 黑盒风险头
- 通用 `severity` 回归
- 通用 `roughness score` 回归
- 通用 `danger score` 回归
- 全图多模态融合
- 全图 Cross-Attention
- 端到端黑盒控制风险回归
- 在线重型深度主干
- 在线部署 Depth Anything V2 作为主分支
- 用学习式模块直接替代 C++ 主链路

阶段一网络输出必须限制在：
- OBB / oriented detection outputs
- 类别
- 分割 logits / masks
- 可选关键点 / 最近点 / 目标方向等几何辅助输出

危险度、减速建议、轮迹风险等，必须在 **C++ 层显式计算**。

### 3.3 阶段二允许做什么

阶段二只允许做**受控旁路升级**，包括：

- wheel-track ROI 生成
- GPU 侧 RoIAlign / crop plugin
- 多尺度 ROI 特征提取
- 局部 cross-attention / refinement 模块
- 输出 `delta / hint / bucket / confidence`
- 旁路评估与门控
- A/B 测试
- disagreement 日志与数据闭环

### 3.4 阶段二禁止做什么

阶段二默认禁止：

- 全图广播 sensor embedding
- 全图视觉 token + sensor token 大一统融合
- 全图 transformer 式多模态交叉注意力
- 学习式模块直接接管主链路
- 输出万能 `severity score`
- 输出不可解释的统一 risk score
- 绕过 C++ 门控直接影响规控

阶段二的学习式模块只能：
- 抬高上限
- 不能降低下限
- 所有异常情况必须由主链路兜底

---

## 4. 视觉主线参考方向

统一视觉主干默认参考：

- **RTMDet + SegFormer-style**

含义如下：

- 使用 RTMDet / YOLO 风格 backbone + neck 思想，支持检测友好的多尺度特征
- 使用轻量分割头，参考 SegFormer-style / FPN-lite 的设计思想
- 共享 backbone，为 OBB 检测头和地表分割头服务

注意：
- 这是**参考方向**，不是要求逐字照搬外部开源仓库
- 可以根据部署需要做轻量化调整
- 最终必须服务本项目任务边界，而不是服务通用学术 benchmark

---

## 5. 在线 / 离线职责划分

### 5.1 在线（车端）允许模块

车端在线允许模块：

- 统一视觉主干
- OBB 检测头
- 地表语义分割头
- 时序传感器处理模块
- C++ Late Fusion
- 规控接口输出
- 阶段二旁路升级模块（在用户明确允许、且阶段一稳定后）

### 5.2 离线（云端）允许模块

离线工具链允许：

- Depth Anything V2
- 难例挖掘
- 标签质检
- 数据清洗
- 伪标签辅助
- 自动分析
- 数据闭环
- 样本优先级排序

### 5.3 离线默认禁止事项

默认禁止把以下内容直接做成在线主链路：

- DA-V2 在线主干
- 重型全图深度网络
- 纯为了“看起来更强”而增加的云端级模型

---

## 6. 数据规则

### 6.1 支持的数据源

默认支持以下公开数据用于地表语义分割预训练或辅助训练：

- RUGD
- RELLIS-3D
- RSCD

以及你自己的业务数据：
- Roboflow 标注的 3000 张左右检测数据
- 后续自采地表分割数据
- IMU / 轮速 / 车速 / 转角等日志

### 6.2 统一标签空间

所有数据集必须 remap 到统一标签空间。默认统一标签空间：

- ignore
- asphalt
- concrete
- dirt
- mud
- gravel
- sand
- grass
- snow
- ice
- water

禁止：
- 静默修改 remap 规则
- 未更新文档就修改标签空间
- 未知标签直接丢弃而不记录

所有未知颜色 / 未知类别必须安全 fallback 到 `ignore`，并记录日志或 warning。

### 6.3 RUGD 规则

RUGD 必须：
- 显式解析 `RUGD_annotation-colormap.txt`
- 把 RGB color mask 转成单通道 class-id mask
- 再 remap 到统一标签空间
- 提供可视化脚本验证 remap 是否正确

### 6.4 RELLIS-3D 规则

RELLIS-3D 必须：
- 单独实现 dataset adapter
- 单独定义 remap
- 不要和 RUGD / RSCD 逻辑混写在一起
- 保留 source 字段，便于 per-source 评估

### 6.5 RSCD 规则

RSCD 默认视为：
- surface/material supervision
- patch 级辅助监督
- 不作为主像素级分割真值的唯一来源
- 不作为阶段一在线深度监督主来源

禁止把 RSCD 当作“完整像素级路面分割主数据集”直接使用而不说明限制。

---

## 7. Manifest 与数据接口要求

所有数据源最终必须汇总到统一 manifest。

Manifest 至少应包含以下字段：

- `sample_id`
- `source`
- `split`
- `image_path`
- `det_label_path`（如果有）
- `seg_label_path`（如果有）
- `timestamp`（如果有）
- `sensor_ref`（如果有）
- `valid_tasks`
- `original_size`
- `meta`

必要时可扩展：
- `ego_pose`
- `camera_id`
- `route_id`
- `sequence_id`
- `wheel_track_meta`

禁止：
- 让核心数据字段只存在于代码里、不写入 manifest
- 静默依赖某个外部目录结构而不在 manifest 中体现

---

## 8. 标签与监督定义规则

必须区分三层监督，不允许混在一起：

### 8.1 检测层
- speed bump
- bridge joint
- pothole
- 可选其他异常类

### 8.2 分割层
- asphalt
- concrete
- dirt
- mud
- gravel
- sand
- grass
- snow
- ice
- water
- ignore

### 8.3 风险 / 控制层
阶段一不允许把它们直接定义成黑盒网络回归目标。

阶段二如果做学习式增强，优先学习：
- refinement delta
- correction hint
- bucketized risk
- refinement confidence

优先使用：
- 物理 proxy
- 归一化后的 IMU / wheel-speed 派生量
- disagreement 驱动的软标签
- 风险分桶标签

不建议直接学习：
- 绝对 risk score
- 绝对 severity
- 没有严格物理定义的主观分值

---

## 9. 训练顺序（必须优先遵守）

默认任务推进顺序：

1. 数据层
2. detection-only baseline
3. segmentation-only baseline
4. shared visual backbone + dual heads
5. Stage 1 deployable inference outputs
6. C++ 接口打通
7. Stage 2 sidecar upgrade
8. gating / A-B validation
9. deployment optimization

禁止跳过前置阶段直接做阶段二旁路升级。

---

## 10. 阶段一训练策略

阶段一建议按如下顺序训练：

1. detection-only baseline
2. segmentation-only baseline
3. shared backbone joint training
4. deployable stage-1 model pruning / export

要求：
- 先知道单任务上限
- 再评估多任务互扰
- 最后形成可部署版本

阶段一训练完成后，部署版必须只保留必要输出，不保留无用 debug 头。

---

## 11. 阶段二训练策略

阶段二只能在下列条件满足后启动：

- Stage 1 OBB 稳定
- Stage 1 segmentation 稳定
- C++ 主链路已打通
- 图像与传感器时序对齐策略已经定义清楚
- ROI 生成逻辑稳定
- 物理 proxy 标签定义已经评审通过

阶段二默认约束：

- 只在 wheel-track ROI 内做局部融合
- 传感器侧先编码成 sensor tokens 或轻量状态向量
- 视觉侧先编码成 local ROI tokens
- 优先做低频 / 异步 / 可延迟 sidecar
- 输出形式优先：
  - `refinement_delta`
  - `correction_hint`
  - `risk_bucket`
  - `refinement_confidence`

不允许一开始直接做绝对 risk 回归。

---

## 12. 张量与接口设计要求

所有核心模块必须明确写出 tensor shape，不允许隐含。

### 12.1 阶段一视觉模块需要标明

至少要说明：

- 输入图像张量 shape
- backbone 多尺度特征 shape
- OBB head 输出 shape
- segmentation logits shape
- 可选关键点 / 最近点 / 方向输出 shape

### 12.2 阶段二 sidecar 模块需要标明

至少要说明：

- ROI metadata shape
- ROI feature tensor shape
- P2 / P3 / P4 feature shape
- sensor token shape
- visual token shape
- cross-attention 输入输出 shape
- refinement 输出 shape

禁止核心接口只写“见代码”。

---

## 13. CPU / GPU 交互规则

本项目对延迟、显存带宽、同步开销非常敏感。

必须遵守：

1. 避免 CPU / GPU 对大张量来回拷贝
2. 如果 C++ 计算 ROI，只允许回传**小尺寸 ROI 元数据**
3. Feature map 尽量留在 GPU
4. 阶段二优先考虑 GPU 侧 crop / RoIAlign plugin
5. 不要随意插入同步点
6. 如果实现里引入新的 CPU/GPU 往返，必须在交付说明里明确写出来

---

## 14. C++ 接口规则

所有给 C++ 主链路使用的输出，都必须：

- 明确
- 文档化
- 可版本化
- 易解析
- 稳定

推荐输出字段包括：

- `boxes`
- `obb`
- `scores`
- `class_ids`
- `mask_logits`
- `mask_ids`
- `nearest_point`
- `heading_direction`
- `wheel_track_meta`
- `refinement_delta`
- `refinement_confidence`

禁止输出不可解释的大 blob 而不写规范。

---

## 15. 测试与验证要求

每个非 trivial 任务都必须给出可运行验证方式。

最低要求包括：

- remap 单元测试
- shape 测试
- 至少一个可跑的 train / dry-run 命令
- 至少一个可跑的 inference / visualization 命令
- relevant metrics 日志输出

阶段二额外要求：

- mainline vs sidecar comparison mode
- disagreement logging
- gating pass/fail 统计
- “sidecar 失败不影响主链路”的验证

---

## 16. 交付要求

完成一个任务时，必须说明：

1. 改了什么
2. 改了哪些文件
3. 跑了哪些命令
4. 什么通过了 / 什么没通过
5. 这次实现的假设是什么
6. 还有哪些风险或后续建议

优先提交：
- 小步
- 可 review
- 可回滚
- 可验证

禁止：
- 顺手重构不相关模块
- 未更新文档就改接口
- 一次性改动大量核心逻辑却不给验证命令

---

## 17. 文档联动更新规则

如果你修改了以下内容之一，必须同步更新文档：

- 标签空间
- remap 规则
- manifest schema
- 训练阶段定义
- 模型输入输出
- C++ 联调接口
- 阶段一 / 阶段二边界

应同步更新的文档通常包括：

- 算法设计说明
- 数据与标注规范
- C++ 联调接口表
- 研发实施手册

---

## 18. 计划先行规则

对于明显超过“小修补”的任务，先写一个短计划，再开始编码。

计划至少包括：

- 本次任务目标
- 计划修改的文件
- 主要假设
- 验证步骤
- 回退或安全策略（如果适用）

---

## 19. 默认实现偏好

当没有额外说明时，默认偏好如下：

- 明确 > 隐式
- 简单 > 炫技
- 可解释 > 黑盒
- 可部署 > 学术最优
- 小步验证 > 一步到位
- 规控可接入 > 模型看起来高级

---

## 20. 完成定义（Definition of Done）

一个任务只有在满足以下条件时才算完成：

- 代码已实现
- 命令可运行
- 输出接口已明确
- obvious edge cases 已处理
- 如果接口变更，文档已更新
- 没有破坏阶段一 / 阶段二边界
- 结果可 review、可测试、可回退



## 21. Python 运行环境（必须遵守）

本项目使用固定本地虚拟环境：

- Python 解释器路径：`/home/allen/yolortxenv/bin/python`

所有 Python 相关命令都必须显式使用该解释器。

禁止：
- 使用系统 Python
- 使用未指定路径的 `python`
- 使用其他虚拟环境
- 依赖 `source activate` 作为默认执行方式

执行规则：

- 运行脚本：
  ```bash
  /home/allen/yolortxenv/bin/python xxx.py

- 运行 pytest：
  /home/allen/yolortxenv/bin/python -m pytest

- 安装依赖：
  /home/allen/yolortxenv/bin/python -m pip install -r requirements.txt

- 查看已安装包：
 /home/allen/yolortxenv/bin/python -m pip list


说明：

- 每次执行命令时，都必须显式使用该解释器路径
- 不依赖 shell 的 activate，因为任务执行环境可能是新的 shell
- 除非用户明确要求，否则不要创建新的虚拟环境，也不要切换 Python 环境
- 如需手动调试，可执行：
 source /home/allen/yolortxenv/bin/activate
