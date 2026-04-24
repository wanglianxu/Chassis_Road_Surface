# TASK_TEMPLATE.md

> 用法：把下面模板复制给 Codex，每次只做一个边界清晰、可验证的小任务。

---

## 任务名称
请给本次任务写一个简短标题。

示例：
- 实现 RUGD 数据解析与 remap
- 实现 detection-only baseline
- 实现统一视觉主干双头 forward
- 实现阶段二 ROI sidecar 原型

---

## 1. 先读文档
开始前请先阅读：

- `AGENTS.md`
- `docs/` 目录下相关文档
- 本次任务涉及的接口规范 / 数据规范 / 算法说明

要求：
- 严格遵守阶段一 / 阶段二边界
- 严格遵守禁止事项
- 严格遵守 C++ 主链路保底原则

---

## 2. 本次目标
请清楚写出本次任务目标。

模板：
- 实现什么功能
- 解决什么问题
- 本次不做什么

示例：
本次目标是实现 RUGD 的 RGB mask 解析与 unified label remap，并生成 manifest。
本次不涉及模型代码、不涉及 engine/、不涉及 C++ 接口修改。

---

## 3. 修改范围
请只修改以下目录 / 文件：

- `datasets/`
- `tools/`
- `configs/data/`

禁止修改以下目录 / 文件：

- `models/`
- `engine/`
- `cpp/`
- `deploy/`

> 每次任务都要明确“允许改什么”和“禁止改什么”。

---

## 4. 详细要求
请按条列出必须完成的点。

模板示例：

1. 实现数据集 adapter
2. 实现 remap 规则
3. 实现 manifest builder
4. 实现可视化脚本
5. 添加单元测试
6. 更新相关文档

如果涉及模型任务，可写：

1. 实现 backbone + dual heads
2. 写清楚 tensor shape
3. 添加 forward shape 测试
4. 添加最小训练配置
5. 添加最小推理脚本

如果涉及阶段二，可写：

1. 仅限 wheel-track ROI
2. 不做全图广播
3. 不输出黑盒 severity score
4. sidecar 输出只能是 delta / bucket / confidence
5. gating 接口必须保留

---

## 5. 验收标准
必须明确什么叫“完成”。

推荐格式：

### 命令验收
- `python tools/build_manifests.py --config configs/data/stage1_surface.yaml`
- `python tools/visualize_rugd_decode.py ...`
- `pytest tests/test_rugd_remap.py`

### 结果验收
- 命令成功运行
- 输出文件生成成功
- shape 正确
- metrics / logs 正常
- 不破坏现有功能

### 架构验收
- 不越过阶段边界
- 不引入黑盒风险头
- 不修改不相关模块
- 接口文档已更新

---

## 6. 输出要求
完成后请按这个格式汇报：

1. 修改了什么
2. 修改了哪些文件
3. 跑了哪些命令
4. 哪些通过了，哪些没通过
5. 当前假设和限制
6. 后续建议

---

## 7. 推荐任务粒度
建议每次只做以下一种：

- 一个数据集接入
- 一个 baseline
- 一个 forward 模块
- 一个 sidecar 小模块
- 一个推理接口
- 一个测试补全
- 一个部署导出环节

不要一次性做：
- 数据 + 模型 + 训练 + 部署 + C++ 对接

---

## 8. 常用任务模板

### 模板 A：数据层任务
```text
Read AGENTS.md and relevant docs first.

Task:
Implement the data layer for [dataset / task name].

Scope:
Only modify:
- datasets/
- tools/
- configs/data/
Do not modify:
- models/
- engine/
- cpp/

Requirements:
1. Implement dataset parsing
2. Implement unified remap rules
3. Build manifest generator
4. Add visualization/debug script
5. Add unit tests
6. Update docs if schema changes

Acceptance:
- [command 1]
- [command 2]
- tests pass
- outputs are documented
```

### 模板 B：视觉 baseline 任务
```text
Read AGENTS.md and relevant docs first.

Task:
Implement the [detection-only / segmentation-only] baseline.

Scope:
Only modify:
- models/
- engine/
- configs/
- tools/
Do not modify:
- cpp/
- deploy/

Requirements:
1. Build the baseline model
2. Add training config
3. Add evaluation script
4. Add visualization script
5. Document tensor shapes
6. Add minimal tests

Acceptance:
- training dry-run works
- inference works
- metrics script works
- no Stage-2 logic added
```

### 模板 C：统一视觉主干任务
```text
Read AGENTS.md and relevant docs first.

Task:
Implement the shared visual backbone with OBB head + segmentation head.

Scope:
Only modify:
- models/
- engine/
- configs/model/
- tests/
Do not modify:
- cpp/
- stage2 sidecar code

Requirements:
1. Shared backbone + neck
2. OBB head
3. Segmentation head
4. Explicit tensor shape comments
5. Minimal joint-training support
6. Shape and smoke tests

Acceptance:
- forward pass works
- tensor shapes match docs
- no black-box risk outputs
- Stage-1 deployable outputs only
```

### 模板 D：阶段二 sidecar 任务
```text
Read AGENTS.md and relevant docs first.

Task:
Implement a Stage-2 sidecar prototype for local ROI refinement.

Scope:
Only modify:
- models/stage2/
- engine/stage2/
- tests/
Do not modify:
- Stage-1 mainline outputs
- cpp mainline logic

Requirements:
1. Wheel-track ROI only
2. GPU-side ROI crop or placeholder interface
3. Sensor tokens + local visual tokens
4. Local cross-attention refinement
5. Output only delta / bucket / confidence
6. Add gating-compatible interface
7. Add comparison mode logging

Acceptance:
- sidecar runs independently
- mainline still runs independently
- no full-image fusion
- no universal severity score
```
