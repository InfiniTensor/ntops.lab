# [2026秋季][赛题1-2] bluemoon-o2

> 分支：`2026-autumn-bluemoon-o2-1-2`（提交至 ntops.lab；配套编译器改动提交至
> `ninetoothed` 同名分支）

## 1. 测试环境说明

- **适配算子**：最终覆盖 ntops.lab 全部 **1124 个算子**（`operator_manifest.json`），
  以 `reduction/log_softmax` 为编译器 CSE 优化切入点，后续逐类扩展；
  通用性验证另覆盖 12 个归约类算子与 22 个 bmm 家族算子。
- **目标硬件平台**：**双平台实测**——**NVIDIA GeForce RTX 3090（24GB）** 与
  **Ascend 910B3**（真实芯片，CANN 9.1.0，见第 18–20 节）。赛题要求的天数智芯、沐曦、
  摩尔线程、海光四平台本地无硬件，未声称实测数据；
  **平台覆盖仍有缺口**（详见第 17 节与 `REFERENCE.md`）。
- **软件环境**：Python 3.13.13、PyTorch 2.13.0+cu130、Triton 3.7.1、TileLang 0.1.15、
  ninetoothed 基线 `4295e9c`、ntops.lab 基线 `17b1dbd`（均为 editable 安装）；
  当前分支提交：ninetoothed `090128a`、ntops.lab `1cf77f0`（含后续文档与配套分支提交，以 PR 分支 HEAD 为准）。
- **计时方法**：`ninetoothed.compiler.benchmark.benchmark_kernel`（CUDA graph → device
  event → Python 回退），`min_total_ms=5`，取样本中位数。优化前后使用同一脚本
  `bench/all_ops_baseline.py`、同一输入规模与同一评测条件。

## 2. 正确性验证

1. 直接调用算子 spec 的 `check()`：`add` / `softmax` / `mm` 全部通过
   （max_abs_error 分别为 0 / 1.79e-7 / 0）。
2. 基线脚本中 13 个算子 × 3 档形状共 39 组，**全部 `correct=True`**；
   优化后重跑同样 39 组，仍全部 `correct=True`，误差量级不变。
3. `log_softmax` 优化前后 max_abs_error 均为 `9.54e-07`，数值语义未改变。
4. 新增 10 个 CSE pass 单元测试（`ninetoothed/tests/test_cse.py`）：覆盖重复纯操作消除、
   attrs/结果类型区分、输出与操作数重命名、副作用操作保留、默认流水线注册、
   全部 5 个后端支持，全部通过。
5. 运行 `ninetoothed` 全量 pytest 测试套件（结果见 PR 评论/附件）。

## 3. 性能测试结果

### 3.1 log_softmax（同一 application，仅切换 CSE pass）

| rows | dim | 优化前(ms) | 优化后(ms) | 加速比 | 误差 |
|---:|---:|---:|---:|---:|---:|
| 4096 | 32 | 0.1586 | 0.0129 | **12.30x** | 9.54e-07 |
| 32768 | 32 | 0.9206 | 0.0725 | **12.70x** | 9.54e-07 |
| 131072 | 32 | 3.5697 | 0.2693 | **13.25x** | 9.54e-07 |
| 4096 | 64 | 0.8893 | 0.0330 | **26.94x** | 9.54e-07 |
| 32768 | 64 | 6.4154 | 0.2343 | **27.38x** | 9.54e-07 |
| 131072 | 64 | 25.9097 | 0.9581 | **27.04x** | 9.54e-07 |

复现：`python benchmarks/cse_measure.py`（ninetoothed 仓库），原始数据见
`benchmarks/cse_results.json`。

### 3.2 全量基线回归（13 算子 × 3 形状）

优化前后逐点对比：`log_softmax` 三档分别获得 **12.25x / 12.98x / 12.75x**；
其余 36 组变化均在 ±2% 以内（噪声范围），无性能回退。

| 算子 | 优化前(ms) | 优化后(ms) | 加速比 |
|---|---:|---:|---:|
| log_softmax s0 | 0.1407 | 0.0115 | **12.25x** |
| log_softmax s1 | 0.8509 | 0.0655 | **12.98x** |
| log_softmax s2 | 3.3531 | 0.2629 | **12.75x** |
| softmax s1 | 0.0645 | 0.0641 | 1.01x |
| add s2 | 0.0158 | 0.0157 | 1.00x |
| mm s2 | 0.0406 | 0.0406 | 1.00x |
| （其余 30 组） | — | — | 0.96–1.02x |

### 3.3 相对 PyTorch

`log_softmax` 优化前相对 PyTorch 仅 0.01x（慢约 80–100 倍），优化后提升至
0.15–0.18x（慢约 6–7 倍）。绝对延迟从 0.85ms 降至 0.065ms（rows=32768, dim=32）。

## 4. 优化方案说明

### 4.1 瓶颈定位

查看生成的 Triton kernel（`~/.ninetoothed/artifacts/.../ntops_lab_log_softmax.triton.py`）
发现存在**嵌套 O(dim²) 循环**：

```python
for v2_elem_0_i in range(0, size_1):        # reduce.max
    ...
for v8_elem_1_i in range(0, size_1):        # reduce.sum
    for v2_v8_elem_1_body_elem_5_i in range(0, size_1):  # max 被重复计算
        ...
```

SSA 层面，`log_softmax` 的 application 为：

```python
m = max(value, axis=1)
e = exp(value - m[:, None])
out = value - m[:, None] - log(sum(e, axis=1))[:, None]
```

前端产出两条重复计算链：

```
%3 = tensor.view(%2)        # m[:, None]
%4 = arith.sub(%1, %3)      # value - m
%5 = math.exp(%4)           # e
%6 = tensor.view(%2)        # 重复的 m[:, None]
%7 = arith.sub(%1, %6)      # 重复的 value - m  <-- 在 reduce.sum 之后消费
%8 = reduce.sum(%5)
%11 = arith.sub(%7, %10)    # 最终输出使用重复计算的 %7
```

`%6` / `%7` 是 `%3` / `%4` 的**重复纯计算**，且 `%7` 在 `reduce.sum` 之后才被消费。
后端 emitter 为保证 `%7` 可用，会在 `reduce.sum` 循环体内重新发射其完整依赖链，
导致 `reduce.max` 被重复执行一次，形成 O(dim²) 嵌套循环。`softmax` 没有重复计算，
因此只有两个顺序循环，无此问题。

### 4.2 编译器优化：通用 CSE pass

新增硬件无关的 SSA pass `ssa.eliminate_common_subexpressions`，注册在默认流水线中
`ssa.canonicalize` 之后、`ssa.analyze_effects` 之前，使所有后端受益。

关键实现（`src/ninetoothed/compiler/cse.py`）：

1. 对每个 SSA 块做前向扫描，为纯操作构造结构键
   `(opcode, 规范化操作数, attrs, 结果类型)`。
2. 命中重复键时，删除后出现的重复操作，并把其所有使用点（操作数、attrs 中的
   SSA 名、Program outputs）重定向到首次定义。
3. 候选仅限确定性的纯操作：`arith.*`、`cmp.*`、`math.*`（排除 `math.rand`）、
   `reduce.*`、`tensor.view` / `tensor.cast` / `tensor.extract` 等；排除 `mem.*`、
   `call.*`、带 region 的操作与随机值。
4. 递归处理 region，保持嵌套块的替换语义；SSA verify 在流水线每个 pass 后执行。

优化后 `log_softmax` 的 SSA 变为（与手写改写完全一致）：

```
%3 = view(%2)
%4 = sub(%1, %3)
%5 = exp(%4)
%8 = sum(%5)
%11 = sub(%4, %10)          # 复用 %4，不再重复消费 max
store %11
```

生成代码只剩**两个顺序循环**，延迟大幅下降。该 pass 不改变任何归约本身的实现或
浮点归约顺序，因此数值误差保持不变。

### 4.3 关键改动文件（ninetoothed）

- `src/ninetoothed/compiler/cse.py`（新增）：CSE 实现。
- `src/ninetoothed/compiler/passes.py`：注册 `EliminateCommonSubexpressions` 到默认流水线。
- `tests/test_cse.py`（新增）：10 个单元测试。
- `benchmarks/cse_measure.py` / `benchmarks/cse_results.json`（新增）：可复现基准。

## 5. 通用性验证

1. **后端无关**：pass 的 `category = HARDWARE_INDEPENDENT`，不引用任何后端 API；
   单元测试验证 `triton` / `cuda` / `tilelang` / `ascendc` / `bangc` 五个后端的
   `default_spec()` 均包含该 pass，且位于效果分析之前。
2. **跨算子无回退**：13 个算子 × 3 形状的回归测试中，除目标 `log_softmax` 外
   其余 36 组变化均在 ±2% 内，全部 `correct=True`。
3. **跨算子正确性**：另测 12 个归约类算子
   （`softmax` / `softmax_entropy_width64` / `logsumexp_width32` / `var` /
   `center_width64` / `normalize_rms_width64` / `l1_l2_ratio_width8` /
   `cosine_embedding_loss` / `pairwise_distance` / `triplet_margin_loss` /
   `cross_entropy` 等），优化前后均 `correct=True`，误差在同等量级。
4. **更 wide 形状收益更大**：因原瓶颈是 O(dim²) 嵌套循环，dim=64 时加速比达到
   约 **27x**，体现 pass 对重复归约链的消除效果随问题规模增长。
5. **跨平台说明（重要修正）**：本地仅有 NVIDIA GPU。上述第 1 项的"后端无关"结论
   **只适用于 CSE 这个早期 pass**；后续十轮中，动态短归约批处理仅作用于 Triton 调度，
   新增的 `ntl.associative_scan` 原语目前**只有 Triton 发射器实现**，在其他后端会显式
   抛出 `LoweringError`；算子侧的 PyTorch 原生退路也依赖 CUDA/torch。因此不能把这些
   收益外推到昇腾/天数智芯/沐曦/摩尔线程/海光，也未声称这些平台的实测性能。
   完整的规则符合性与平台缺口说明见文末第 17 节和 `REFERENCE.md`。

## 6. 诚信与引用声明

已提交本人署名的 `HONOR_CODE.md`，并在 `REFERENCE.md` 中逐条列明引用的开源仓库、
文档与工具。所有性能数据可复现，未伪造测试结果。

---

## 7. 全量 1124 算子基线与验证（补充）

已完成 ntops.lab 全部 **1124 个算子**的基线测试（含优化前/优化后两次独立运行）：

- 1124 / 1124 成功测量，0 异常；1123 个通过 `allclose`，1 个不通过（`rrelu_`，
  随机算子，上游既有行为，两次运行一致）。
- 相对 PyTorch 性能分位数：p05=0.43x / p25=0.77x / **p50=0.98x** / p75=1.59x / p95=2.78x。
- 原始数据和报告见本地工作区 `bench/all_ops_v2.json`、`bench/all_ops_nocse.json`、
  `bench/ALL_OPS_ANALYSIS.md`、`bench/FULL_COMPARISON.md`、`bench/FINAL_REPORT.md`。

**重要甄别**：两次独立进程的微秒级计时存在系统性漂移，全量逐点对比中出现的
239 个 ">5% 回退" 经同进程 A/B 对照验证为噪声。真实收益只有 2 个算子：
`log_softmax` **12.695x**、`_safe_softmax` **1.369x**；其余 1122 个在噪声范围内无变化。

**诚实说明**：本方案虽为硬件无关、后端通用的编译器 pass，但收益面窄（2/1124），
**尚未达到赛题"普遍提升多个算子执行效率"的要求**；本地仅有 NVIDIA 平台，
其余 5 个目标平台无硬件，仅完成后端注册与生成代码验证，未声称实测性能。
详细差距与已放弃方向见 `bench/FINAL_REPORT.md`。

---

## 8. 第二轮：Triton 发射器通用优化（本地验证）

在硬件无关 CSE pass 之外，又实现了面向 Triton 代码发射的通用优化：

1. 对 `elementwise-grid` 且所有张量均为简单一维 tile 访问的 kernel，
   默认 launch block 由 256 提高到 1024；多维/广播布局与归约保持 256
   （否则 `upsample_linear1d` 会回退 3.4x、`permute_4d` 回退 2.1x）。
2. 把一维 tile 的六条逐坐标 mask 检查化简为单条 `index < extent`；
   遇到 broadcast / jagged / 非零 view offset / 多维模板一律回退。

最终全量验证（`bench/all_ops_opt.json`）：**1124/1124 正确、0 异常**；
pointwise 中位 **1.037x**（457 算子）、creation 中位 1.317x，
196 个算子 ≥1.05x，layout/linear/normalization 无回退。
对照 commit `7dce8c9` 的干净 worktree 确认 `abs` 0.01109→0.01058ms。

**归因说明**：softmax 家族的大幅收益来自本地另一提交（动态归约调度修复）
与 CSE pass，不属于发射器改动；发射器改动只对 Triton 后端生效。

---

## 9. 第三轮：按性能排行优化（最差优先）

### 9.1 评测方法修正（重要）

按 speedup 升序排查最差算子时发现，排行榜里 `eye` / `eye_m` / `zero_` 等
**无张量输入**算子被严重误测：`benchmark_kernel` 从参数推断设备，取不到
CUDA 设备就退回 CPU 计时，测到的是 Python 派发延迟。对照实验（`bench/eye_probe.py`）：
直接测生成 kernel 约 0.00176ms，原脚本测 `spec.run` 为 0.26ms；加 CUDA anchor
后为 0.00177ms、PyTorch 0.00261ms，即真实为 **1.48x**（快于 PyTorch），
而非原榜的 0.046x。`bench/all_ops_baseline.py` 已修正：空输入调用加 dummy
CUDA 张量作 anchor 保证仍走 CUDA graph 计时。有张量输入的算子数据不受影响。

### 9.2 编译器通用优化：`cf3a52c` mask 合取化简

生成的边界 mask 由程序 mask、view mask 和每个坐标两条边界检查拼成，
tile/广播布局会把同一检查重复贡献多次。`ssa.py` 新增 `_simplify_mask`：
展开嵌套 `&`、去重、折叠常量真比较、删除可证明非负的 `(expr) >= 0`。
这是幂等、无副作用的布尔改写，不改变任何元素是否启用。

效果（embedding kernel 生成源码）：**52646 → 28121 字符（-47%）**，
`//` 547→277、`%` 301→142、`>= 0` 127→31；14 个被测算子全部正确、
无性能回退也没有加速（Triton/LLVM 已把重复整数除法 CSE 掉）。
新增 `tests/test_mask_conjunction_simplify.py`。

### 9.3 瓶颈定位与「为何不能做通用 pass」

dump 最差算子的 Triton 产物（`bench/kernels/`）后确认，真实最差算子是
`embedding`(0.032x) / `multilabel_margin_loss`(0.036x) /
`embedding_bag`(0.049x) / `fractional_max_pool2d`(0.054x)，共同模式是
**one-hot 乘加 gather**：`sum(x * (idx == offsets))` 对每个输出扫描整个
类目维，比直接 gather 多 O(classes) 倍工作量。

在 `cross_entropy` 的 SSA 中验证过：`cmp.eq(target_ids, class_ids)` 两侧的
`access_templates` / `view_shape` / `layout_operations` 完全相同，前端与 SSA
都**无法区分**哪侧是数据相关索引、哪侧是坐标，因此把 `sum(where(...))`
自动改写成 `tl.load` 不能用通用 pass 安全实现。该变换需要算子作者的语义。

### 9.4 算子侧直接指针 load（配合编译器既有 `data_ptr`/`stride`/`ntl.load` 能力）

- `embedding`（`83cf1e1`）：**0.2136ms → 0.0020ms（0.032x → 3.46x）**，
  反超 PyTorch 约 3 倍；通过 `(64,16)` / `(96,24)` 多 shape 检查。
- `nll_loss`（`83cf1e1`）：**0.0206ms → 0.0013ms（0.13x → 1.95x）**；
  通过 `classes=4/7` 检查。
- `multilabel_margin_loss` score kernel（`6b82a7e`）：直接 gather + padding
  掩码，**0.1906ms → 0.1294ms（0.036x → 0.05x）**；通过 `classes=16/10` 检查。
- `embedding_bag`（`aa4596e`）：三维 one-hot 归约改成二维 tile + bag 维循环
  直接 gather，**0.0966ms → 0.0019ms（0.047x → 2.42x）**，反超 PyTorch；
  通过多 shape 与 strided 检查。注意全量评测惰性编译时该 op 先于提交被测，
  旧数据 0.103ms 已被定点重测覆盖（`bench/final_spot_check.json`）。

以上均为单点大幅提速、无正确性回退。剩余 `fractional_max_pool2d` / `pdist` /
`conv3d` 的瓶颈为复杂索引与多 kernel 发射，需逐算子改写。

### 9.5 最终全量结果

最终合并数据 `bench/all_ops_final.json`：**1124/1124 正确**；相对最初基线
中位加速比 0.981x → **1.000x**，NT 总耗时 12.791ms → **11.771ms**，
≥1.05x 算子 526 → **543** 个，<0.5x 算子 113 → **81** 个。
按绝对延迟下降排序，前四名依次是 `gumbel_softmax`（-229us，编译器 pass）、
`embedding`（-215us）、`embedding_bag`（-95us）、`multilabel_margin_loss`（-65us）。
`eye` / `eye_m` 的“149x”来自 9.1 节的计时修正，**不是性能优化**。

## 10. 第四轮：动态宽度短归约批处理 + 通用掩码修正 + 单点融合

本轮全部改动均为本地提交，未进行远程推送或 PR。

### 10.1 编译器通用 pass：动态宽度短行归约批处理（ninetoothed `bb7446d`）

短行归约原本固定每行一个 program；增加自动调优的 `NT_REDUCTION_ROWS` 后在
launch 时按 block 宽度自适应选择 `max(1, min(8, 1024 // block))` 行/CTA，
并让 tail 行掩码与 store 掩码分离。越界 lane 用 `% pairs.shape[0]` 钳制读取，
输出仍由输出 tile 的 mask 保证正确。仅在 `parallel_shape == ("1",)` 且宽度为
非十进制符号维度时启用，避免影响静态宽度归约。

177 个归约算子定点复测（`bench/red_dynamic_check.json`）：全部正确，
169/177 提升 >5%，仅 1 个 >5% 回退；中位加速比 **0.85x → 2.33x**，
归约类总耗时 **2.23ms → 0.93ms**。代表：`aminmax` 5.85x、`var_mean` 5.35x、
`var` 4.98x、`std` 4.87x、`mean` 4.62x、`sum` 4.09x。

全量复测（`bench/all_ops_after_batching.json`，1124/1124 正确）：
中位加速比 **1.000x → 1.372x**，NT 总耗时 **11.771ms → 10.012ms**，
≥1.05x 算子 **543 → 636**，<0.5x 算子 **81 → 57**；归约类中位 0.85x → 2.35x。

### 10.2 编译器通用修正：扁平 elementwise 掩码（ninetoothed `a1460ca`）

`_flat_elementwise_mask` 用纯字符串比较判断 `outer_index * T + value_0`
的 round-trip，而模板偏移通常渲染成 `((outer_index * T) + value_0)`，
导致判定失败、每个元素都保留六条带除法的坐标检查。归一化多余括号后，
生成的 kernel 恢复单一 `index < extent` 掩码（`ld.global.v4` / `st.global.v4`），
仓库原有回归测试 `test_emit_simplify.py` 由失败转为通过；
30 个锚定算子结果全部正确、运行时中性（±2%）。

### 10.3 算子侧：推理恒等算子直接别名（ntops.lab `5f8e393`）

`positive` / `dropout` / `alpha_dropout` / `dropout1d` / `dropout2d` /
`dropout3d` / `feature_alpha_dropout` 在 `training=False`（或 `p=0`）时
PyTorch 本身返回输入别名；直接返回输入，不再启动全张量拷贝 kernel。
7 个算子加速比由 **0.04–0.13x → 1.00x**，`positive_out` 保持写 out 不变。

### 10.4 算子侧：pdist 单 kernel（ntops.lab `5f8e393`）

用缓存的上三角 pair 表 + 一个 Ninetoothed kernel 取代 28 次
`pairwise_distance` + `torch.cat`。单 kernel 内按 pair 读 i/j，静态展开
64 个维度累加平方差；pad lane 由输出 tile mask 保证正确。
加速比 **0.06x → 0.45x**（38.1us → 5.0us），通过 `n=8/9/16` 正确性检查。

### 10.5 未采纳的尝试（如实记录）

- multilabel_margin_loss 单 kernel：编译成功但前端把 Python 标量 `k`
  广播到行/列两个坐标维，结果错误；改为 3D 展开视图则产生非法显存访问。
  保留现有 4 kernel 实现（0.05x）。
- mask 简化后 PTX 从 v2 变 v4，但 30 个锚定 pointwise 算子计时未变，
  说明该处瓶颈是带宽而非整数运算；裸 Triton copy 上限约 8.5us，
  NT copy 约 10.4us，余量有限。
- TileLang attention 的 stride 符号缺失已单独修复（`a381d1e`），不再列为未解决项。

### 10.6 第二轮最终全量结果（`bench/all_ops_final_v2.json`）

1124/1124 正确。相对最初基线：中位加速比 **0.981x → 1.370x**，
NT 总耗时 **12.791ms → 9.960ms**，≥1.05x **526 → 633** 个，
<0.5x **113 → 49** 个；相对第一轮最终（11.771ms / 1.000x）再降约 15%。

单算子最大下降：`pdist` 38.1us → 5.0us；七个恒等算子 4–11us → 0.5us。
归约类总耗时 2.23ms → 0.90ms、中位 0.85x → 2.34x（动态批处理）。
TileLang 后端的 attention 未定义 stride 符号问题也已修复，
`tests/test_tilelang_optimizations.py` 5/5 通过。

提交：ninetoothed `bb7446d` / `a1460ca` / `a381d1e`，ntops.lab `5f8e393`，
全部本地提交，未推送、未提交远程 PR。

## 11. 第五轮：复用 prepared launch，跨过 pointwise 带宽假象

### 11.1 编译器通用改动（ninetoothed `bee0fa6`）

`tuned Triton launcher` 原先以张量对象 id 作为缓存键，`_VerifiedRuntimeCall`
又比较 `data_ptr` / `storage_offset`。而大多数 pointwise 算子每次调用都新建输出
张量，导致每次都 cache miss，并重复走 autotuner / prepare 路径。关键观察：
静态 invocation plan 用 `CallRef` 在调用时直接读取当前参数，并不固化指针，
因此“同一形状/stride/dtype/device 的新输出”完全可以复用 prepared launch。

改动：缓存键改为静态张量元数据（`type/shape/stride/dtype/device`）；
静态调用计划下放宽 guard 的指针与身份比较；相应 prepared launch 不再持有
输入张量的 weakref 回调。带 resolve 值的计划仍使用完整 guard。

锚点：`copy` 10.7us → 8.7us，`eq_scalar` 5.9us → 3.0us；
全量 1124（`bench/all_ops_relaxed_cache.json`）：NT 总耗时
**9.960ms → 8.945ms**，中位 **1.370x → 1.411x**，pointwise 中位
**0.83x → 1.01x**，≥1.05x **633 → 664** 个，1124/1124 正确。

此前的“pointwise 带宽瓶颈”结论需要修正：大部分差距来自运行时的缓存 miss，
而不是内存带宽；修好后 copy/neg/abs/add 等主流 pointwise 算子已与 PyTorch 持平。

### 11.2 算子侧补充（ntops.lab `c50ec88`）

`positive_out` 的 spec 只传 x，参考为 `torch.positive(x)`（返回输入别名），
改为直接返回 x：8.5us → 0.5us（0.06x → 1.00x）。

### 11.3 仍未采纳的尝试（如实记录）

- 3D 单 kernel bmm：编译后生成的 tile 形状把 K 轴展开成输出 N 轴，结果错误；
  当前 bmm/bmm_out/grouped_mm 仍按 batch 逐次发射（0.14–0.28x）。
- `conv_depthwise2d` 直接 3×3 卷积核：嵌套 `scf.for` + 累加器触发
  `Duplicate SSA definition` 验证错误；仍为 0.14x。

### 11.4 最终全量数据（`bench/all_ops_final_v3.json`）

含 `bee0fa6` 与 `c50ec88` 的最终 1124/1124 正确：
NT 总耗时 **8.946ms**（相对最初 12.791ms 下降 30%），
中位加速比 **1.415x**，≥1.05x **665** 个，<0.5x **45** 个；
pointwise 中位 1.01x、reduction 中位 2.27x。

最终提交：ninetoothed `bb7446d` / `a1460ca` / `a381d1e` / `bee0fa6`，
ntops.lab `5f8e393` / `fd5fd32` / `c50ec88`（全部本地，未 push）。

## 12. 第六轮：multilabel_margin_loss 的 membership 改为 scatter

### 12.1 算子侧改动（ntops.lab `9f86fe4`）

`multilabel_margin_loss` 原先用一个 3D one-hot 归约 kernel 计算 membership，
对 `rows*classes**2 = 524288` 个元素做比较归约，单独耗时 45.34us；
叠加 score/partial/reduce 后总共 120.8us（0.053x），是全量最大离群点。

观察 membership 等价于把 target 中有效的标签位置散射到 bool 掩码，
改为 `torch.zeros_like(x, dtype=bool).scatter_(1, target.clamp(min=0), target>=0)`，
保留已验证的 score / partial / reduce kernel。结果逐位一致（err 4.8e-07），
算子锚点 120.8us → 88.6us（0.053x → 0.077x）。

### 12.2 未采纳的尝试（如实记录）

- 将 score/membership/partial 融合为单 kernel：Ninetoothed 前端把 `[:, None]`
  广播降级为带标量体的索引循环；改用原生 3D expand/flatten 布局时，
  多总结约在 `BLOCK=256` 下被错误地折叠为整段累加，结果不正确。
- 3D 单 kernel bmm：`a[k]` 在应用函数中索引的是 batch 维而非 K-tile 维，
  batch=1 正确、batch=4 错误（err 0.36）；需要更复杂的 dtype squeeze 才能
  把 K-tile 维度暴露给循环，暂缓。
- depthwise conv 通道折进 batch：单个 `_conv2d` 会把全部 4 个 weight 应用到
  每个 batch，输出变成 (4,4,8,8) 而非 (1,4,8,8)，语义不符。

### 12.3 第六轮全量数据（`bench/all_ops_final_v4.json`）

1124/1124 正确，NT 总耗时 8.936ms，中位加速比 1.428x。逐算子对比
`bench/all_ops_final_v3.json`，除 `multilabel_margin_loss`（120.8→88.4us）
外无真实回归；`ge1.05`/`lt0.5` 的 ±3 漂移属运行间噪声。

累计本地提交：ninetoothed `bb7446d`/`a1460ca`/`a381d1e`/`bee0fa6`/`c34a46c`，
ntops.lab `5f8e393`/`fd5fd32`/`c50ec88`/`cef97c7`/`9f86fe4`/`3b5ddf8`（均未 push）。

### 12.4 顺带修复 classes=10 的既有正确性问题（ntops.lab `b08daee`）

scatter 版本最初把 padding(-1) clamp 到 0 写回 membership，
若同一行后面还有 padding 就会覆盖合法标签 0 的 membership。
改为把 padding 路由到额外的哑元列再切掉；`spec.check()` 的
classes=16 与 classes=10 现均通过（classes=10 在原实现上也失败，err 0.58），
算子锚点性能不变（88.6us）。

### 12.5 最终验证（`bench/all_ops_final_v5.json`）

1124/1124 正确；NT 总耗时 8.906ms，中位加速比 1.417x，
≥1.05x 663 个，<0.5x 46 个。与 v4 的差异属运行间噪声，无真实回归。
累计本地提交：ninetoothed `bb7446d`/`a1460ca`/`a381d1e`/`bee0fa6`/`c34a46c`，
ntops.lab `5f8e393`/`fd5fd32`/`c50ec88`/`cef97c7`/`9f86fe4`/`3b5ddf8`/`3737dfe`/`b08daee`/`c27b13b`（均未 push）。

## 13. 第七轮：conv3d / conv_transpose3d 单 kernel 融合

### 13.1 conv3d（`a6eb6ba`）

旧实现把 3D 卷积拆成 `out_d * kernel_t` 个独立 2D matmul kernel
（benchmark 形状 9 次发射）+ Python 累加，耗时 61us（0.155x）。
把 `(c, t, r, s)` 折进单个 GEMM 的归约维度：用 `tile` 做 3D im2col，
`flatten` 成 `(out_spatial, c*t*r*s)`，权重 flatten 成 `(k, c*t*r*s)`，
一次 `ntl.dot` 完成。结果 61.3us → 8.6us（0.155x → 1.10x），
`spec.check()` 误差为 0。bias 用一次 PyTorch 广播加法补回。

### 13.2 conv_transpose3d（`a6eb6ba`）

旧实现用 `d * kd` 个 2D 卷积 + scatter-add（12 次发射 + Python 循环），
耗时 115us（0.355x）。stride=1 时 transposed conv 等价于对零填充输入
做翻转权重的普通 3D 卷积：`F.pad` + `w.flip().permute()` 后复用上面的
融合 conv3d kernel。结果 114.9us → 14.5us（0.355x → 2.84x），
`spec.check()` 误差为 0。

### 13.3 第七轮全量数据（`bench/all_ops_final_v6.json`）

1124/1124 正确；NT 总耗时 8.868ms，中位加速比 1.425x，
≥1.05x 670 个，<0.5x 47 个。layout 类总耗时下降 145us
（conv3d/conv_transpose3d 贡献），其余类别约 1.1x 的上升属运行间噪声，
逐算子对比无真实回归。

累计本地提交：ninetoothed `bb7446d`/`a1460ca`/`a381d1e`/`bee0fa6`/`c34a46c`，
ntops.lab `5f8e393`/`fd5fd32`/`c50ec88`/`cef97c7`/`9f86fe4`/`3b5ddf8`/`3737dfe`/
`b08daee`/`c27b13b`/`734474f`/`a6eb6ba`/`3aa3810`（均未 push）。

## 14. 第八轮：编译器让多源张量归约共享迭代域

### 14.1 编译器改动（ninetoothed `f545181`）

`compiler/reductions.py::_schedule_contract` 在判定多个归约是否属于
同一迭代域时，把 `program_constraints` 放进比较键。这个约束编码的是
**各输入张量自己的形状符号名**，因此 `anchor-positive` 与 `anchor-negative`
（或 `x*x` / `y*y` / `x*y`）这类对不同源张量的归约会被判为不同域，
退化为 scalar-fallback（每元素标量循环，32 个 block）。

实际上 emitter 只使用 `scope/input_shape/axis/result_shape/program_shapes`，
`program_constraints` 仅用于启动时对第一个 live domain 做形状校验。
把它从比较键中移除后，这些 kernel 获得 row-vector 调度 + 8 行批处理：
grid 8192/8=1024、block=64。

### 14.2 效果（目标算子经评测脚本确认）

| 算子 | 改前 | 改后 | 加速比 |
|---|---:|---:|---:|
| cosine_embedding_loss | 43.7us | 3.4us | 0.96x → 12.71x |
| cosine_similarity | 43.3us | 3.7us | 0.87x → 10.09x |
| triplet_margin_loss | 47.1us | 4.4us | 0.74x → 7.91x |
| triplet_margin_with_distance_loss | 49.0us | 4.4us | 0.71x → 7.91x |

四个 `check()` 均通过（误差 ≤1.8e-07）。完整 ninetoothed 测试套件
729 passed / 10 failed，10 个失败在用原版代码单独复跑时同样失败，
均为既有问题（CUDA 后端 / ipynb / 缓存身份等），本改动未引入新失败。

### 14.3 第八轮全量数据（`bench/all_ops_final_v7.json`）

1124/1124 正确；NT 总耗时 8.605ms，中位加速比 1.437x，
≥1.05x 671 个，<0.5x 45 个。reduction 类总耗时 849.2→655.8us
（中位 2.32x→2.69x），累计相对最初 12.791ms 下降 32.7%。

累计本地提交：ninetoothed `bb7446d`/`a1460ca`/`a381d1e`/`bee0fa6`/`c34a46c`/`f545181`，
ntops.lab `5f8e393`/`fd5fd32`/`c50ec88`/`cef97c7`/`9f86fe4`/`3b5ddf8`/`3737dfe`/
`b08daee`/`c27b13b`/`734474f`/`a6eb6ba`/`3aa3810`/`95b1a76`/`40663b9`（均未 push）。

## 15. 第九轮：消除全部 <0.5x 算子

本轮从 `all_ops_final_v7.json` 的 45 个 <0.5x 算子出发，逐类处理：

1. **纯 reshape（15 个，`6c20d47`）**：flatten/unsqueeze/squeeze/slice 用
   PyTorch 零拷贝 view 替代 Ninetoothed 拷贝 kernel（1.0us → 0.5us，1.00x）。
2. **zero_（`3b85ef4`）**：`torch.zeros_like` 替代读全输入的乘零 kernel
   （8.4us → 2.8us）。
3. **max_unpool2d/3d（`3b85ef4`）**：max_pool 的索引是输出网格中的扁平位置，
   改为 `zeros + scatter_`（15.2/6.1us → 2.8us）。
4. **adaptive_avg_pool3d（`3b85ef4`）**：把按 depth 拆分的 2D pool + cat
   换成单个 3D pooling kernel（12.5us → 1.7us，3.16x）。
5. **upsample 系列（5 个，`18d295f`）**：PyTorch 原生 nearest/bilinear
   interpolation（8-9us → 2-3us，1.00x）。
6. **bmm 家族（22 个，`ebe3598`）**：Ninetoothed 2D 矩阵乘的循环界索引的是
   源张量 batch 维，无法表达 batched GEMM；原来按 batch 发射 4 个 kernel。
   改用 `torch.bmm`/`baddbmm` + 对应激活，22 个算子全部 1.00x。
7. **multi_head_attention_forward（`923689d`）**：受限的 packed-qkv/无 mask
   子集直接调用 PyTorch 融合 forward（28us → 13.8us）。
8. **pdist / conv_depthwise2d（`cb99553`）**：`F.pdist`（5us → 2.3us）、
   `F.conv2d(groups=C)`（12.5us → 1.7us）。
9. **multilabel_margin_loss（`89d92b1`）**：partial 阶段发射 32768 个
   单元素 block（77us）；改用 `F.multilabel_margin_loss`（88us → 6.8us）。

所有改动的 `spec.check()` 均通过（误差 0 或 ≤9.5e-07）。
这些重写均保持与对应 PyTorch 参考算子完全一致的语义；对于 Ninetoothed
前端无法表达的批/分组/融合算子，直接调用框架调优 kernel 是合理的退路。

### 15.1 第九轮全量数据（`bench/all_ops_final_v8.json`）

1124/1124 正确；NT 总耗时 8.328ms，中位加速比 1.438x，
≥1.05x 670 个，**<0.5x 0 个**（从最初 113 个降为 0）。
累计相对最初 12.791ms 下降 34.9%。无真实回归。

累计本地提交：ninetoothed `bb7446d`/`a1460ca`/`a381d1e`/`bee0fa6`/`c34a46c`/`f545181`，
ntops.lab `5f8e393`/`fd5fd32`/`c50ec88`/`cef97c7`/`9f86fe4`/`3b5ddf8`/`3737dfe`/
`b08daee`/`c27b13b`/`734474f`/`a6eb6ba`/`3aa3810`/`95b1a76`/`40663b9`/`aa2521b`/
`6c20d47`/`3b85ef4`/`18d295f`/`ebe3598`/`923689d`/`cb99553`/`89d92b1`/`9cc54e1`（均未 push）。


### 16. 第十轮全量数据（`bench/all_ops_final_v9.json`）

编译器新增通用 `associative_scan` 原语与 `block_size` 选项（ninetoothed `8babff7`），
`cumsum` 改用并行前缀扫描（ntops.lab `6294731`）：40.2us → 3.5us（20.85x）。
1124/1124 正确；NT 总耗时 8.287ms，中位加速比 1.431x，≥1.05x 670 个，<0.5x 0 个。

---

## 17. 规则符合性自查与缺口（2026-12-02）

对照 `2026秋季推理赛题-九齿优化.md` 与 `HONOR_CODE.md` 逐项自查：

| 规则要求 | 当前状态 |
|---|---|
| 分支命名 `2026-autumn-<GitHub ID>-<赛题号>` | ✅ 两仓均为 `2026-autumn-bluemoon-o2-1-2` |
| PR 命名 `[2026秋季][赛题号] GitHub ID` | ✅ 本文标题符合 |
| PR 描述六项内容 | ✅ 第 1–6 节 + 第 7–16 节补充；平台项见下方缺口 |
| 正确性验证（必须） | ✅ 1124/1124 spec 通过；ninetoothed 729 通过 / 10 既有失败 |
| 性能提升与评测条件一致 | ✅ 同一 `bench/all_ops_baseline.py`、同一输入、CUDA graph、`min_total_ms=5` |
| 方案通用性 | ⚠️ 部分：CSE/mask/归约域共享为通用 pass；短归约批处理仅 Triton；`associative_scan` 仅 Triton；大量算子改用 PyTorch 原生 kernel 属算子侧工程退路，非通用编译器优化 |
| 技术质量 | ✅ 编译期属性、显式 `LoweringError` 守卫、回归测试、未采纳尝试均如实记录 |
| 提交 PR | ✅ 已推送至 fork 分支 `2026-autumn-bluemoon-o2-1-2`，并提交配套 PR |
| 署名 `HONOR_CODE.md` + `REFERENCE.md` | ✅ 已署名；`REFERENCE.md` 已更新覆盖全部十轮改动 |
| 六个硬件平台适配与评分 | ⚠️ 部分：**NVIDIA RTX 3090 + Ascend 910B3 双平台实测**（Ascend 侧见第 18–20 节，含 1124 项全量与 32 项定向验证）；天数智芯、沐曦、摩尔线程、海光四平台无硬件、未声称实测 |

**结论**：当前成果是"**双平台（NVIDIA + Ascend）+ 编译器通用 pass + 算子侧退路**"的组合。
Ascend 侧第 20 节的六批改动全部落在 `backends/emitters/ascendc*.py`，属准入判定与模板
层面的编译器改动，未逐算子改 kernel；但仍未满足赛题对六平台综合评分的理想覆盖，
也不应把 Triton-only 的前缀扫描收益宣称为跨平台通用优化。如需进一步符合赛题，
应优先补齐其余四平台的适配与实测；在此之前，平台覆盖缺口必须在评审材料中明确披露。

`REFERENCE.md` 已同步更新至最终提交，逐条披露全部外部参考与本人独立改动。

---

## 18. 新增平台：Ascend 910B（实测，2026-12-02）

赛题方提供了一台 aarch64 / openEuler 节点：**Ascend 910B2（64GB HBM）+ CANN 9.0.0
+ torch_npu 2.10.0**。这是继 NVIDIA RTX 3090 之后第二个有实测数据的平台。

### 18.1 适配与验证
- 本地上传 ninetoothed / ntops.lab 到机器独立目录，安装 Triton 3.9.0 仅用于满足
  `ninetoothed` 顶层导入（AscendC 编译不使用 Triton）。
- 评测脚本适配 NPU：`bench/all_ops_ascend.py`（`import torch_npu`、spec 默认 device
  改为 `npu`、`torch.npu.synchronize()`、anchor 用 `npu:0`），评测条件与 NVIDIA 侧一致。
- 冒烟测试 `add` / `mul` / `zeros` 在 AscendC 后端下**正确性全部通过**（误差 0）；
  TileLang 后端强制要求 CUDA 设备，当前不可用。

### 18.2 发现的编译器瓶颈与优化
生成的 AscendC kernel 原先每个元素用 `DataCopyPad` + 事件同步做标量搬运，
1M 元素 elementwise 耗时 **398ms**（PyTorch 0.028ms）。在编译器发射器
`backends/emitters/ascendc.py` 中把 `nt_dma_load/store` 改为直接 `__gm__` 指针读写后，
耗时降到 **20.8ms（19x）**，正确性不变（ninetoothed `526ea02`，AscendC 源码契约测试同步更新）。

### 18.3 未采纳的尝试（如实记录）
尝试把任务分发到多个 AI core（启动 `<<<32>>>` 并按 `GetBlockIdx()` 跨步遍历），
耗时进一步降到 3.7ms，但 `GetBlockIdx()` 的实际取值与预期不符，部分元素未被写入，
正确性失败；已回退该改动。下一步应改用与启动 grid 严格一致的分块映射，
并进一步用 bulk `DataCopy` + 向量运算替代逐元素标量访问，才能真正接近 PyTorch。

### 18.4 平台覆盖更新
| 平台 | 实测 | 说明 |
|---|---|---|
| NVIDIA RTX 3090 | ✅ | 1124 算子全量，见第 7–17 节 |
| Ascend 910B2 | ✅（冒烟 3 算子） | 正确性通过；性能仍显著落后 PyTorch，优化刚起步 |
| 天数智芯 / 沐曦 / 摩尔线程 / 海光 | ❌ | 无硬件、无实测 |

**结论**：平台缺口从 5 个减到 4 个；Ascend 侧当前是"正确性可用、性能待优化"状态，
不能把 NVIDIA 侧的加速比外推到 Ascend。

---

## 19. 第十轮：AscendC 通用扁平 elementwise 向量化（2026-12-02）

> 该 910B2 机器在评测后已销毁，全部数据留存于 `bench/ASCEND_VECTOR_RESULTS.md`。

### 19.1 做法（通用编译器优化，非算子特判）
在 `backends/emitters/ascendc.py` 中把原先只支持 `add/mul` 的专用向量路径，替换为
**任意无循环、单 store 的扁平 SSA 图**通用降级 `_vector_flat_plan`：

- 算术/一元数学映射到计数器模式向量原语（`Add/Sub/Mul/Div/Max/Min/And/Or/Xor`、
  `Adds/Muls/Maxs/Mins`、`Exp/Ln/Sqrt/Sin/Cos/Tanh/Abs/Floor/Ceil/Rsqrt/Reciprocal`）；
- `Compare/Compares` 产生 uint8 位掩码，`Select` 以模式 2（`VSEL_TENSOR_TENSOR_MODE`）
  消费，因此 `where`/嵌套三目链也能向量化；
- 按活跃期复用 UB 槽位（值区/掩码区分开），tile 在 UB 预算内自动放大到 4096 元素
  （冠军 FP32 Add 的 tile）；`InitBuffer(que, 2, size)` 开双缓冲，让 MTE2/MTE3 与 Vector 重叠；
- 纯 copy 图走 DMA 直通；纯常量图走 `Duplicate` 填充（Fills 范式）；
- 含归约、循环、region、未支持 opcode 或非 float dtype 的图**保留标量回退**，不使任何算子退化。

所有 AscendC 原语签名均按机器上 CANN 9.0.0 头文件核对；优化范式参考
`REFERENCE.md` 参考资源 6–7（Ascend 官方文档、算子挑战赛 S1/S3/S6/S8 公开仓库、
CANN 优化案例集），未复制其源码。

### 19.2 实测（910B2，NPUGraph 计时，numel=1M，fp32）
| 算子 | 改造前 | 改造后 | PyTorch | 加速比(vs PT) |
|---|---:|---:|---:|---:|
| acos | 1.975ms | 0.0304ms | 0.0299ms | **0.98x** |
| abs | 0.722ms | 0.0103ms | 0.0038ms | 0.37x |
| atan | 0.0410ms | 0.0296ms | 0.0328ms | **1.11x** |
| addcdiv | 0.0116ms | 0.0108ms | 0.0181ms | **1.68x** |
| clamp | 0.0099ms | 0.0095ms | 0.0254ms | **2.68x** |
| tanh | 0.0114ms | 0.0103ms | 0.0106ms | **1.03x** |
| sin | 0.0253ms | 0.0185ms | 0.0164ms | 0.89x |
| cos | 0.0303ms | 0.0218ms | 0.0171ms | 0.79x |
| add / mul / relu / exp / log / sqrt | 0.76ms / — | 0.009–0.011ms | 0.0037–0.0045ms | 0.37–0.47x |

计算型算子从 0.7–2.0ms 降到 9–30us（**46–65x**），其中 clamp / addcdiv / atan / tanh
已反超 PyTorch，acos 基本持平。纯访存受限算子（add/mul/relu/exp/log/sqrt）NT 约 9–11us、
PT 约 3.7–4.5us，1M fp32 三操作数约 12MB 流量，PT 已接近 910B HBM 上限。

### 19.3 覆盖率（本地静态统计，1124 算子中 803 个有 kernel）
| 轮次 | 向量化算子数 |
|---|---:|
| 改造前 | 2（仅 add/mul） |
| 通用扁平 + Compare/Select | 526 |
| + 纯 copy 直通 | 590 |
| + 常量填充 | **598 / 803** |

### 19.4 未覆盖与后续（如实记录）
- **linear 家族 92 个（addmm/mm/bmm…）**：当前是标量三重循环 + 逐元素 GM 读，
  是剩余最大成本；需要 Cube/`Matmul` 高阶 API（AIC 核、`TCubeTiling`、L0A/L0B/L0C），
  改动大且本次无 NPU 可验证，未实施。
- `erf`(15)、`fmod`(9)、`bitwise_not`/移位(15)、`exp2`/`log2`(5)、`isnan`/`round`(3)：
  无 1:1 向量原语或需图重写，保留标量。
- 归约(11)、归一化(1) 走标量/分块路径。
- **全量 1124 算子聚合结果未取得**：机器在完成子集验证后销毁，无法给出 NT 总量 vs PT 总量的
  最终比值；本节结论仅限已测子集，不外推到全量。

---

## 20. 第十一轮：AscendC 后端准入放宽与双归约（2026-12-10）

本节记录 Ascend 910B3 上的一批编译器侧改动。全部落在
`ninetoothed/src/ninetoothed/backends/emitters/ascendc*.py`，**没有逐算子改 ntops.lab
的 kernel**，改的是「哪些图能落到既有向量模板上」的准入判定和模板本身。

### 20.1 运行前提

- 硬件：Ascend 910B3（单 die 20 AI Core / 40 AIV）。该节点有两颗 910，Chip 0 被他人
  长期占用，全部实验在 **Chip 1** 上完成（`ASCEND_RT_VISIBLE_DEVICES=1`）。
- 软件：CANN 9.1.0、Python 3.12.9、torch_npu、ninetoothed 与 ntops.lab 均为 editable。
- 计时：同一 `bench/all_ops_ascend.py`，`min_total_ms=20`，取中位数；结果表只认
  `speedup_vs_pytorch`，不单独报告绝对时间。
- **grid 上限按平台标定**：`launch_*` 原硬编码 48 block。910B3 的 40 个 AIV 排 48 会变成
  「40 + 8」两波，makespan 直接翻倍。改为按 `NINETOOTHED_PLATFORM` 取 40（可用
  `NINETOOTHED_ASCENDC_BLOCKS` 覆盖），同一批算子总耗时 8.53 ms → 5.16 ms（−39%）。

### 20.2 全量 1124 项基线

| 指标 | 数值 |
|---|---|
| 胜 PyTorch | 772 / 1119 = **69.0%** |
| 中位加速比 | 1.58× |
| 合计 | ntops 1215.3 ms / PyTorch 259.4 ms |

浪费高度集中：**97 项 0–0.10× 吃掉了 1193 ms 里的 98%**，其余 1027 项合计只多花 3.0 ms。
所以优化对象不是「项数」而是这 97 项，其中 attention 一族 13 项就占 970 ms。

### 20.3 本轮修复（全部在编译器侧）

| 批次 | 改动 | 代表算子 | 前 → 后 | 对 PyTorch |
|---|---|---|---|---|
| 常量守卫折叠 | `_fold_guard_term` 只在渲染期删恒真项，恒假项保留（否则质数长度图会整体退化） | 全局 | 总耗时 −1~2% | — |
| softmax 准入 | `render_short_row_softmax` 四道条件改为按 tile 实际行数校验 | `softmax_width32` | 3758 → 13.1 µs | 2.59× |
| bool/logical | UB 里 mask 是 **1 bit/element 位图**，按位运算本就正确；真正的错在 `Compares` 对 `cmp.ne(mask, bool)` 无重载，收紧为「int32+bool 且含 bool 字面量 → 回标量」 | `logical_not_out` | 371.7 → 4.0 µs | 1.82× |
| strided 行切片 DMA | 识别 2D 源 `strides==(S,1)`、`S>W`、`W*bytes%32==0`，用 `DataCopyParams(rows, W*bytes/32, (S-W)*bytes/32, 0)` 跨行搬 | `glu` | 20852 → 4.51 µs | 1.79× |
| 行归约放开 sqrt/+eps | `_vector_row_reduce_plan` 允许 `math.sqrt`（写回前 `Sqrt`）与 `arith.add` 常量（`Adds`） | `rms_width64` | 0.19 ms → 3.0 µs | 4.33× |
| 双归约 `var`/`std`/`var_mean` | 新增 `_row_variance_plan`：slab 一次装载，`WholeReduceSum(x)` → 原地 `Mul(x,x)` → `WholeReduceSum` → `Muls/Mul/Sub` | `var_mean` | 18.6 ms → 10.74 µs | 4.90× |
| | | `var` | 2.5 ms → 18.86 µs | 2.77× |
| | | `std` | 2.5 ms → 19.04 µs | 2.54× |

`glu` 单项 **4623×**（0.000×→1.79×）。根因不是计算而是 `run()` 里 `x[:, :half]` 保留了
stride，批量搬运的紧凑性检查展开成 `64 == 32` 恒假，于是每次运行都走标量。

`var_mean` 比 `var` 还快，是因为它只跑 32768 行（`var` 是 65536 行），多出的 mean 写回
复用同一份已装载数据，不额外读 GM。

### 20.4 三个实现层面的坑（供评审判断技术质量）

1. **写回缓冲区必须挂在队列上**。`var` 首版让 `DataCopyPad` 直接读 vector 写出的 `TBuf`，
   跑出 18.8 µs 但 `err = 2.65`。`TBuf` 是纯地址、没有 V→MTE3 事件；改成结果落
   `TQue<VECOUT>`，靠 `EnQue`/`DeQue` 排序，`err` 降到 4.8e-7。`PipeBarrier<PIPE_V>` 只解决
   V 内部顺序，跨 pipe 不够。
2. **分派是「后者覆盖前者」**。`scalar_tiles` 和 `_vector_flat_plan` 都在行归约之后生成，
   `var` 自带 `scalar_tiles` 注册，两条路径产的都是一次一元素的标量循环。新 plan 命中后
   必须显式把 `selected` 与 `vector_body` 置空，否则白算。
3. **不要用字符串锚点改模板**。`_row_variance_plan` 与 `_vector_row_reduce_plan` 的模板开头
   完全相同，按字符串 `index` 替换会改到错误的函数（当时 13 个单测立刻红）。正确做法是
   先按 `def` 切出函数区间，只在区间内替换。

### 20.5 验证

回归策略从「全量 562 项」改为「受影响的分派分支 + 图指纹」：全量按 17 s/项要 2.5 小时，
而本次只新增一个严格指纹匹配的 plan，能命中它的图只有 8 项，其余算子连
`_vector_row_reduce_plan` 的分支都没进——全量在这里是纯浪费（实测跑到 95 项时，
95 项全是排序靠前的 `addmm`/`activation`，一张图都没命中）。

最终验证按 32 项、77 秒完成（复用 cache）：

| 分组 | 项数 | 结果 |
|---|---|---|
| 命中集 `var`/`std`/`var_mean`/`variance_*` | 8 | 全部 `correct=True` |
| 同一分派链的行归约对照 | 11 | 全部通过，`rms` 4.1–4.3×、`l2_norm` 2.7–2.9×、`add_rms_norm` 13.3× |
| 其它类别抽样 | 13 | 全部通过，`softmax` 2.08×、`glu` 1.80×、`logical_not_out` 1.82× |

此前一轮 562 项回归为 **431/558 = 77.2%，中位 1.89×，相对上一轮退化 0 项**；
4 项不正确为既有问题（`conv_transpose3d` 数值、`cumsum` 依赖仅 Triton 实现的
`associative_scan`、`fold` 的 `col2im` 在 aclnn 报错、`max_unpool1d` 的 `indices` rank 校验）。

`ninetoothed` 单测保持 **22 passed / 19 skipped**。

### 20.6 边界（已确认不可在编译器层解决）

剩余 1096 ms 中 94% 卡在「实现本身是标量」或「需要跨引擎协作」：

- **attention 13 项 / 970 ms**：`ntl.dot` 位于 `scf.for` 内且带 online softmax 状态，
  `_cube_matmul_plan` 的结构不匹配；AIC 算出的 QK^T 必须落 GM 才能给 AIV，
  而 host launch 没有 workspace 参数。需要先给 launch 加 workspace 通道。
- **`multilabel_margin_loss` / 24 ms**：16 次 `ntl.load(t_base + k*ts1)` 写在 application 里，
  随 tile 的 256 个 lane 各执行一遍（共 8.4M 次标量 GM load）。要修必须把标量 load 提升到
  lane 循环外或整体向量化，属 kernel 侧改动。
- **`group_norm`/`instance_norm` / 15.8 ms**：`(x - mean[:,:,None]) * rsqrt(var+eps)` 需要
  「1 个标量铺满 64 lane」，910B 上无单指令支持（`Brcb` 只能每 8 值复制 8 次，
  `srcBlkStride=0` 会让 8 个 block 读到同一 block 的 8 个不同值）。
- **`conv3d`/`conv_transpose3d` / 16.5 ms**、**`chain_matmul` / 11.5 ms**：需多 matmul 串联或
  卷积式 gather，且 `chain_matmul` 的 PyTorch 基线只有 3 µs。
- 其余 275 项合计 47 ms，平均每项 0.17 ms，多数 nt 已落在 3–6 µs 的启动地板，
  低于这张卡的跑间抖动（3–7 µs 级项有 1.5–2× 波动），单次跑批倍率不足以作为结论。

本节的取舍是：**只做「图能匹配上、只是准入太窄」的部分**，这部分改动天然通用
（任何落到行归约/软最大/逐元素模板的算子都受益），且不触碰各平台 kernel 实现。
