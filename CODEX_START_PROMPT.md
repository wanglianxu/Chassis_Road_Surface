# CODEX_START_PROMPT.md

> 用法：每次启动 Codex 时，先贴这一段，再补本次具体任务。

---

请先阅读以下内容，再开始任何工作：

1. `AGENTS.md`
2. `docs/` 目录下全部相关文档
3. 本次任务直接相关的接口规范 / 数据规范 / 算法说明

请严格遵守以下原则：

- 严格遵守阶段一 / 阶段二边界
- 阶段一不允许引入黑盒 risk score / severity / roughness 回归头
- 阶段一主线必须保持“统一视觉主干 + 时序模块 + C++ 显式 Late Fusion”
- 阶段二只能作为 sidecar 旁路升级
- 阶段二只允许在 wheel-track ROI 内做局部融合
- 不允许全图多模态 broadcast / 全图 cross-attention
- 不允许让学习式模块直接接管 C++ 主链路
- DA-V2 默认只允许用于离线工具链
- 实现必须可运行、可验证、可 review、可回退

默认实现偏好：

- 明确 > 隐式
- 简单 > 炫技
- 可解释 > 黑盒
- 可部署 > 学术最优
- 小步提交 > 一次性大改
- 先做稳 > 再做强

你的工作方式要求如下：

1. 对于非小修补任务，先给一个简短计划，再开始编码
2. 计划中说明：
   - 本次目标
   - 修改范围
   - 关键假设
   - 验证步骤
3. 只在本次任务允许的范围内改文件
4. 不要改动不相关模块
5. 如果接口 / schema / 标签空间发生变化，必须同步更新文档
6. 完成后必须汇报：
   - 修改了什么
   - 修改了哪些文件
   - 跑了哪些命令
   - 哪些通过了 / 哪些没通过
   - 当前限制和后续建议

默认任务推进顺序：

1. 数据层
2. detection-only baseline
3. segmentation-only baseline
4. shared visual backbone + dual heads
5. Stage-1 deployable outputs
6. C++ 接口打通
7. Stage-2 sidecar
8. gating / A-B validation
9. deployment optimization

如果本次任务不清晰，请先收敛 scope，不要自行扩展成“大而全实现”。

---

## 启动后补充的本次任务模板

请在下面补本次任务：

### Task
[写清楚本次任务是什么]

### Scope
Only modify:
- [目录或文件]

Do not modify:
- [目录或文件]

### Requirements
1. ...
2. ...
3. ...

### Acceptance
- [命令 1]
- [命令 2]
- [指标 / 输出要求]

---

## 推荐短启动模板（最简版）

```text
Read AGENTS.md and relevant docs first.
Respect the Stage-1 / Stage-2 boundary strictly.
Do not implement black-box risk score outputs.
Start with the smallest runnable implementation.
Include validation commands and a short implementation summary.
```
