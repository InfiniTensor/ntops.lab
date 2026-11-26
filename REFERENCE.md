# 参考资源说明（REFERENCE.md）

> 对应 `HONOR_CODE.md` 情况 2：本次提交参考了外部开源代码及相关资源，以下逐条如实披露。
> GitHub ID：`lexing-2026`；赛题：2026 秋季推理赛题 1-2（九齿编译器优化）。

---

## 参考资源 1

1. **参考开源项目/资源名称**：NineToothed（九齿）编译器

2. **参考资源链接**：<https://github.com/InfiniTensor/ninetoothed>（本地基线提交 `4295e9c`）

3. **参考的具体内容**：
   - `src/ninetoothed/compiler/passes.py`：`Pass` / `Registry` / `Pipeline` / `Context` 的接口与 pass 注册机制（`Pass` 基类第 90 行附近、`Registry.register` 第 132 行附近、`create_default_registry` 第 776 行附近、`Canonicalize` 第 289 行附近）；默认流水线顺序 `_default_pass_names` 第 1072 行附近。
   - `src/ninetoothed/compiler/canonicalize.py`：`canonicalize_dtype_expressions` 的 SSA 块/操作遍历与 `dataclasses.replace` 重写风格（全文约 70 行）。
   - `src/ninetoothed/ir/ssa.py`：`Program` / `Block` / `Operation` / `Value` / `Type` 数据结构及 `verify_program` 契约（第 17–110 行）。
   - `src/ninetoothed/backends/triton_reductions.py`：opt-in pass 的注册方式与拒绝原因记录（第 1–97 行）；本次**未采用**其方案，仅参考注册形式。
   - `src/ninetoothed/compiler/benchmark.py`：`benchmark_kernel` 计时工具，用于所有性能测试。
   - 生成的 Triton kernel 缓存（`~/.ninetoothed/artifacts/.../ntops_lab_log_softmax.triton.py`）：用于瓶颈定位，非代码复用。

4. **本人对参考内容的修改与优化说明**：
   - 独立设计并新增 `src/ninetoothed/compiler/cse.py`，实现硬件无关的公共子表达式消除 pass `ssa.eliminate_common_subexpressions`：前向扫描 SSA 块、构造结构键 `(opcode, 操作数, attrs, 结果类型)`、重定向重复纯操作的所有使用点（操作数、attrs 中的 SSA 名、Program outputs）、递归处理 region、显式排除副作用/随机/带 region 操作。
   - 在 `src/ninetoothed/compiler/passes.py` 新增 `EliminateCommonSubexpressions` 类并注册进默认流水线（`ssa.canonicalize` 之后、`ssa.analyze_effects` 之前），使全部后端受益。
   - 新增 `tests/test_cse.py`（10 个单元测试）与 `benchmarks/cse_measure.py` / `cse_results.json`（可复现基准）。
   - 未复制上述仓库的任何代码片段到新增源文件；仅调用其公开 API 并参考其代码风格。

5. **开源协议类型**：Apache-2.0（随原仓库保留，未移除或篡改原许可证）。

6. **其他需要补充说明的信息**：本次赛题的编译器优化改动位于 ninetoothed 仓库；该 pass 通过消除 `log_softmax` 中重复的 `value - m` 计算，使生成的 Triton kernel 由嵌套 O(dim²) 循环变为两个顺序循环，实测加速 12–27x，数值误差保持 9.54e-07。

---

## 参考资源 2

1. **参考开源项目/资源名称**：ntops.lab 算子集合

2. **参考资源链接**：<https://github.com/InfiniTensor/ntops.lab>（本地基线提交 `17b1dbd`）

3. **参考的具体内容**：
   - `src/ntops_lab/kernels/reduction/log_softmax.py`（全文 23 行）：瓶颈算子源码，`application` 中 `m = max(value)`、`e = exp(value - m)`、`out = value - m - log(sum(e))` 的重复计算模式是本次优化定位的关键。
   - `src/ntops_lab/kernels/reduction/softmax.py`（全文 23 行）：对照算子，确认其无重复计算、无嵌套循环。
   - `src/ntops_lab/testing/specs/` 下的算子 spec：`make_inputs` / `run` / `run_pytorch` / `check` 接口，用于正确性与性能测试。
   - `src/ntops_lab/catalog.py`：`list_operators()` / `get_operator()` 公开 API。
   - `src/ntops_lab/operator_manifest.json`：算子清单（1124 个算子）。

4. **本人对参考内容的修改与优化说明**：
   - **未修改**任何 ntops.lab 算子源码；本次优化完全在编译器层实现，算子源码保持不变即可获得加速，体现编译器优化的通用性。
   - 使用上述 spec 接口编写了本地基线脚本 `bench/baseline.py`（13 算子 × 3 形状）、通用性探针 `bench/generality_probe.py`（12 个归约算子）与诊断记录 `bench/FINDINGS.md`。这些脚本位于本地工作区，未随 PR 提交。

5. **开源协议类型**：Apache-2.0（随原仓库保留）。

6. **其他需要补充说明的信息**：优化前后 39 组正确性检查全部通过；13 算子 × 3 形状回归中，除 `log_softmax` 外其余 36 组性能变化均在 ±2% 噪声范围内。

---

## 参考资源 3

1. **参考资源名称**：PyTorch 官方文档与参考实现

2. **参考资源链接**：<https://pytorch.org/docs/stable/>

3. **参考的具体内容**：`torch.log_softmax` / `torch.softmax` 的归约语义；`torch.allclose`、`torch.randn`、`torch.cuda.synchronize` 的 API 语义。用于构造正确性参考实现和输入数据。

4. **本人对参考内容的修改与优化说明**：仅作为正确性比对的参考实现调用，未修改或复制其实现代码。

5. **开源协议类型**：BSD-3-Clause（PyTorch，随依赖保留）。

6. **其他需要补充说明的信息**：无。

---

## 参考资源 4

1. **参考资源名称**：Triton 官方文档

2. **参考资源链接**：<https://triton-lang.org/>

3. **参考的具体内容**：`tl.sum` / `tl.max` / `@triton.jit` / `num_warps` / `num_stages` 的语义，用于理解生成的归约循环与计时配置。

4. **本人对参考内容的修改与优化说明**：仅用于阅读生成代码与理解语义，未复制其代码。

5. **开源协议类型**：MIT（Triton，随依赖保留）。

6. **其他需要补充说明的信息**：无。

---

## 参考资源 5

1. **参考资源名称**：2026 秋季人工智能大赛推理赛题 1-2 题目描述、诚信守则与参考资源模板

2. **参考资源链接**：赛题材料（本地存档 `九齿优化赛/2026秋季推理赛题-九齿优化.md`）；诚信守则模板 <https://oss.infinitensor.com/prod/courses/spring2026/HONOR_CODE.md>

3. **参考的具体内容**：赛题要求、分支与 PR 命名规范、PR 描述必须包含的六项内容、目标平台清单；诚信守则与 REFERENCE.md 的填写要求。

4. **本人对参考内容的修改与优化说明**：按模板结构填写本文件与 `HONOR_CODE.md`，将"春季"字样适配为"秋季"，并填入本人 GitHub ID 与签署日期。

5. **开源协议类型**：不适用（赛事官方材料）。

6. **其他需要补充说明的信息**：本地无昇腾、天数智芯、沐曦、摩尔线程、海光硬件，未声称这些平台的实测性能数据；通用性通过 SSA 层后端无关性、五个后端 `default_spec()` 注册与实际 `compile_kernel()` 验证。

---

## 声明

本人确认以上内容真实、完整。本次提交中未使用任何未声明的外部代码资源，未接受任何第三方的技术指导或代码支持；所有性能数据均来自本地 RTX 3090 的真实运行，脚本与原始数据可复现。
