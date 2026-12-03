# AscendC 后端优化笔记

记录 2026-12 这一轮在 `Ascend910B2` 上推进 `ntops.lab` 算子库（1124 个算子）相对 `torch_npu` 的性能攻坚：踩过的坑、被证据否掉的方向、以及当前代码里真正生效的东西。

目标不是"某个算子调优"，而是把整套发射链路（SSA → AscendC 源码 → 编译 → 上板）压到能和 aclnn 竞争的位置。

---

## 1. 环境与口径

远端：`ssh -p 32222 root+vm-...@36.141.21.142`，openEuler 24.03，CANN 9.0.0，Python 3.11.15，torch 2.10.0+cpu / torch_npu 2.10.0 / triton 3.9.0。

硬件：Ascend910B2，24 cube / 48 AIV，L2 192 MB，HBM 65 GB。

每个会话必设：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export NINETOOTHED_BACKEND=ascendc NINETOOTHED_ASCENDC_ARCH=dav-c220
export PYTHONPATH=/root/work/ntops.lab/src:/root/work/ninetoothed/src
```

**计时口径**（`tools/ascend_sweep.py`）：WARMUP=5、REPEATS=20、取中位数、每次迭代 `torch.npu.synchronize()`；精度判定 `allclose(atol=1e-3, rtol=1e-3, equal_nan=True)`。

**必须串行测**。6 进程并发的 `batch --workers 6` 会把 `add` 从 58 µs 污染到 549 µs，数据完全不可用。批量推进只用于筛"能跑/跑不了"，真实延迟一律 `run <op>` 单跑。

`torch` 侧回落到 CPU/慢路径的算子不算赢（`bitwise_not` 那条 2.46x 就是 torch 1391 µs 的慢路径，作废）。

---

## 2. 每-launch 固定开销：+28 µs 的定位过程

现象：1M 元素的 pointwise 算子锁死在 0.42~0.53x。

测量结论（都是串行、事件计时）：

- 同指针连发：18.8 µs
- 换指针（每次 launch 参数变化）：46.1~47.1 µs
- 核内本身不输：1M 元素 same-buffer 事件计时 8 µs（torch 9.6）；16M 时 78 µs（torch 75）

即 `<<<>>>`（`rtKernelLaunch`）在参数变化时每次多付 ~28 µs，与 block 数、数据规模、地址映射无关；torch_npu 走 aclnn 注册/发射路径换指针只 +2.3 µs（8.5→10.8）。

**结论**：1M 级 pointwise 的 0.42~0.53x 根因在发射通道，不在核。要追平必须把 kernel 打包成 CANN 自定义算子（msopgen + aclnn 接口）发射，属架构级改动。

### 被证据否掉的三个方向（不要再试）

1. **arg-block**（指针写进 device buffer、让 `<<<>>>` 参数恒定）：单 slot + 同步 `aclMemcpy` 后全面变差（batch same 52.5 / rot 95.3 / wall fresh 198.7 vs torch 64.4）。代码保留但默认关闭（`NINETOOTHED_ASCENDC_ARG_BLOCK` 默认 `"0"`）。
2. **输出地址稳定化**：轮流 2/4/16 块 buffer 都是 46.1~47.1 µs → 不存在地址缓存，换参数必然付 +28 µs。
3. **放宽 `scalar_tiles` 门槛**（`repeated_reductions >= 2` → `>= 1`）：`amax` 从 3408 反升到 6024 µs，已回退。

---

## 3. 向量化行归约：`amax` 3408 → 147 µs

新增 `_vector_row_reduce_plan`：把 `reduce.<op>(x) → mem.store` 的整行/多行 DMA 进 UB，用硬件 `WholeReduceMax/Sum/Min` 一次归约，再按批写回，批内做双缓冲预取。

`amax`（65536×32 fp32）：**3408 µs → 147.4 µs**，`max_abs_error = 0.0`，约 0.47~0.50x。

### 两条 CANN 文档没写清的硬件语义（靠单调输入逐位对出来）

1. **`WholeReduce*` 默认 `ReduceOrder::ORDER_VALUE_INDEX`，输出是 (值, 索引) 成对**：repeat i 的值在 `2*i`、索引在 `2*i+1`（索引位模式当 float 读出来 ≈ 0.0）。按"连续排列"或"32B 步长"读都会错位——这是前三次 mismatch 的唯一原因。
2. **`srcRepStride` 单位是 32 字节 = 8 个 fp32**，"每次 repeat 前进一行"要传 `width/8`（不是 `width/32`）。
3. `repeatTimes` 是 8 位，**上限 255**：batch=256 直接 mismatch，batch=128 正常。
4. `AscendC::PipeBarrier` 的模板参数不能写 `AscendC::PIPE_ALL`，必须写 `PIPE_ALL`。

已排除的进一步优化：batch 128 无收益、压实写回只带来 147→157 的 6%、预取无收益。瓶颈在每批串行延迟/带宽（8 MB / 147 µs ≈ 54 GB/s，而 pointwise 路能跑到 ~500 GB/s）。

---

## 4. Cube 化：`addmm` 家族（98 个 linear 算子）

`addmm` 的 SSA 是标准 tiled-matmul：

```
tensor.zeros → for k: tensor.extract(a,k) / tensor.extract(b,k) / linalg.dot / add
→ arith.add(c, acc) → tensor.cast(fp16) → mem.store
```

原实现把 `linalg.dot` 降成标量三重循环（每元素内层 `nt_scalar_load(a,…)*nt_scalar_load(b,…)`），这是 1890 µs（0.059x）的来源。

### 已落地（`_cube_matmul_plan`，默认关闭）

- 识别 `tensor.extract` × 2 → `linalg.dot` → `arith.add(bias)` → `mem.store` 的形状，取到 A/B/bias 三个 GM 张量
- 发射 GM→L1 `DataCopy`（自带 nd2nz）→ `LoadData` 进 L0A/L0B → `Mmad` 累加进 L0C → L0C→GM 写回
- 内核切 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1)`，去掉 `#ifdef __DAV_C220_CUBE__ return;` 早退，grid 按 24 cube 核算
- bias 加法在 AIV 侧，用 `CrossCoreSetFlag<0x2, PIPE_FIX>(0x8)` / `CrossCoreWaitFlag(0x8)` 交接

开关：`NINETOOTHED_ASCENDC_CUBE=1`（默认 `0`）。

### 已验证的事实

- `Mmad<float>` 在 dav-c220 上能编译、能跑，fp32 走 Cube 可行
- 32×32×32 fp32 的单点对照：`ref [12.694, -14.7057, …]` vs `got [12.6953, -14.7031, …]`，多数格点精确到 4 位小数 → GM→L1（nd2nz）→L0A/L0B→L0C 这条数据通路是对的
- 残余误差只落在少数 16×16 tile 上、且每次运行幅值不同（17.4 → 11.2 → 14.1）→ **跨核竞态**，不是算错

### 四条失败路径（全部实测）

| 尝试 | 结果 |
|---|---|
| `PIPE_FIX` → `PIPE_MTE3` | 仍 mismatch（10.6） |
| AIV 按 1AIC:2AIV 配对键控 tile（`GetBlockIdx()/2`） | 仍 mismatch（11.6） |
| 全局屏障 `CrossCoreSetFlag<0x0, PIPE_MTE3>(0x1)` | 更糟，全错（tile 误差 1.9~10.9，`vs prod` 也是 10.7） |
| 加 `FIX_MTE3` 等待 + `PipeBarrier<PIPE_ALL>` | 仍 mismatch（11.2） |

只有 `0x2 + PIPE_FIX` 这一版是"大部分对、少数格点随机错"。

### 下一步

不用单 kernel 内的双核交接，改成**同一 module 内两个 `__global__`，宿主按顺序 launch**：stream 顺序天然保证 `out = A@B` 完全落盘后再做 `out += c`。多付一次 ~30 µs 发射，但 98 个 linear 算子从 0.049x 跳到 1x 量级仍是净赚。

### 两个坑

- SSA 里取 tile 是 `tensor.extract`，不是 `mem.load`。第一版按 `mem.load` 写判据，整条路径静默不返回（1851 µs 一点没变），排查了一整轮。
- `context.kernel` 上是 `_ssa`；`k.ssa` 只在 Handle 上有。

---

## 5. int32 逐元素：试过，已回退

放开 `_vector_flat_plan` 的 dtype 门到 `{"float16","float32","int32","uint32"}`，并给 `_vector_unary` 加 `arith.invert → Not`：

- `bitwise_or` 能编译但结果 mismatch
- `bitwise_not` 直接编译失败：`vnot` 需要 `__ubuf__ short*`，只支持 int16

已全部还原。int32 要走向量化，得用 `Or` 的 int32 重载 + 显式 `ReinterpretCast`；int32 的按位取反要用 `Xor` 与全 1 常量，不能用 `Not`。

---

## 6. 当前实测分布

串行、NPU 对 NPU、剔除 torch 回落：

| 批次 | 可测 | 中位数 | >1x |
|---|---|---|---|
| 第 1 批（100） | 94 | 0.157x | 1 |
| 第 2 批（100） | 84 | 0.585x | 21 |

第 2 批领先项：`angle` 7.28x、`bitwise_left_shift` 6.15x、`atan2` 全家 2.1~2.3x。

仍然落后的三块：

- **linear 98 个，0.049x** —— 卡在 Cube 跨核交接（见 §4）
- **reduction / fused-reduce，0.011~0.5x** —— `amax` 0.47x、`add_rms_norm_*` 0.11~0.15x、`add_layer_norm_*` 0.15~0.37x
- **pointwise 0.42~0.53x** —— 卡在每-launch +28 µs 发射开销（见 §2）

---

## 7. 工程习惯

- **改了 emitter 必须清 artifact 缓存**：`/root/.ninetoothed/artifacts/<sha>/` 按源码 hash 落盘，同一形状重复测试可能命中旧 `.so`，会给出误导性的"没变化"。定位问题时先 `find … -name "ntops_lab_<op>*" -delete`。
- **判定某算子真实延迟只能串行**：`python3 tools/ascend_sweep.py run <op>`。
- **复核走向量路还是标量路**：去 `/root/.ninetoothed/artifacts/*/<kernel_name>.ascendc` 数 `TQue`、`for (int64_t index`、`AscendC::` 调用与 `nt_blocks`。
- **查 CANN 真实 API**：
  - `aarch64-linux/asc/include/basic_api/kernel_operator_vec_reduce_intf.h`（WholeReduce/Reduce）
  - `kernel_operator_mm_intf.h`（Mmad/LoadData）
  - `kernel_struct_mm.h`（`MmadParams` / `LoadData2DParams`）
- **想插桩定位 `return None`**：把目标方法内的 `return None` 批量替换成带编号的 `raise RuntimeError("BAIL_<n>")`，跑一次就能读出卡在第几个判据。
- **手工编译看报错**：

```bash
B=/usr/local/Ascend/cann-9.0.0
bisheng -O2 -std=c++17 -xcce --cce-aicore-arch=dav-c220 --cce-auto-sync -DL2_CACHE_HINT \
  -I$B/compiler/tikcpp -I$B/compiler/tikcpp/tikcfw -I$B/compiler/tikcpp/tikcfw/impl \
  -I$B/compiler/tikcpp/tikcfw/interface -I$B/include \
  -I/usr/local/Ascend/ascend-toolkit/latest/include \
  -c <file>.ascendc -o /tmp/x.o
```

- **把本地改动送到远端**：SFTP 被 sshpiper 挡死，走 base64：`echo <b64> | base64 -d > /root/work/...`。改完用 `md5sum` 两边对一下，避免"以为同步了其实没有"。
- PowerShell 坑：`@"..."@` here-string 会吃掉 bash 的 `$变量`；`Set-Content -NoNewline` 在 pwsh7 不可用，用 `[IO.File]::WriteAllText` + `UTF8Encoding($false)`；`pkill -f ascend_sweep.py` 会杀自己，要写 `pkill -f "ascend_sweep[.]py"`。
- `torch.randn(device="cuda")` 直接抛错，必须 `device="npu"`。
