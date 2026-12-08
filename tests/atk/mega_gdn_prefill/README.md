# MegaGdnPrefill 单算子测试

从已安装的 wheel 导入 `fla_npu.ops.ascendc.mega_gdn_prefill`。ATK executor 在 NPU 节点调用公开入口，同精度和 FP64 节点在 CPU 上按 token 递推。返回结果按 attention_out、选中槽的三行卷积历史、选中槽的 FP32 SSM 状态分别比较。每次设备测量开始前恢复请求使用的 cache 槽。

## 精度与输入

仓库 CPU golden 与修正后的合并 QKVZ 标杆逐字节一致，SHA-256 为 `fdd9e11f5cc7c23b08c49e078c01ab72d031102592ca7845af5b9414a0e40ba8`。预测和更新均使用衰减后的状态。独立验收的暖状态反例令 d=β=0.5，k=q 为第一个基向量、v=0、旧状态 H[0,0]=1，正确的最终 H[0,0] 为 0.25，core 输出为 BF16 0.0220947265625。该例能区分预测前后衰减。[任务副本](mega_gdn_prefill_golden.py) · [独立 CPU 实现](reference.py) · [标杆回归](test_reference.py)

生成器的 x 和历史激活取 BF16 标准正态，SSM 初态和卷积参数取 0.1 倍正态，BF16 投影权重取 0.02 倍正态。INT8 权重来自整数 [−16,16]，每输出通道 scale 取 BF16 约 [0.002,0.003]。同一输入分别运行模型精度和全流程 FP64 计算，量化路径在两侧均保留。使用 ATK 原生 `cv_fused_double_benchmark`，最大相对误差比、平均相对误差比、均方根误差比的上限分别是 5、1.5、1.5；三个结果分别判定。未选 cache、已选卷积槽第 3 行之后的后缀均逐位检查。[模型输入](model_inputs.py) · [ATK 配置](mega_gdn_prefill.yaml)

| 配置 | 覆盖 |
|---|---|
| accuracy，22 例 | 三个模型、冷热请求、两种布局、每种布局下全部 8 种投影 mask、1/31/32/33、257 和 1025 行，以及 8193+33 的跨多个窗口 packed 请求 |
| accuracy_dc / memcheck，4 例 | 三模型、尾块、暖状态与冷状态，每例精度确定性循环 3 次 |
| performance_device，12 例 | 三模型的真实 cache 池，S 从 1024 到 32768，27B 分 BF16 O 与 INT8 O |
| 模型长序列双标杆，8 例 | 35B 的 4095、32768；27B 的 13440、32435（BF16 O）及 32435（INT8 O，单请求与六请求）；397B 的 19200、20362 |
| 公开入口边界 | 非法 dtype、shape、设备、布局、槽号、offsets、eps、块长与缺失输入。错误在 cache 修改之前抛出 |
| 物理 cache | 627×6、1255×7、1317×7、1805×6 的实际池；将有效请求置于池末端并核对未选区 |

## 分支与用例编号

| 路径 | 精度 case ID | 内存与确定性 case ID |
|---|---|---|
| 35B 的 interleaved 投影和分组 V head、BF16 O | 0、3、20 | 0、3 |
| 397B 全 BF16、两段请求 | 1、21 | 1 |
| 27B 的三投影 INT8 和每通道反量化 | 2 | 2 |
| QKVZ、BA、O 独立精度，mask 从 0 至 7 | 4 至 19，flat 为 4 + mask，interleaved 为 12 + mask | 0 至 3 包含全 BF16、部分及全 INT8 |
| 31/32/33 边界、冷热槽、部分尾块 | 1 至 19 | 1 至 3 |
| 多个窗口后切换请求并重新取初态 | 21，397B 的 [8193,33] | 另由 8 个长序列用例核对最终 cache |

A2/A3 共享一个可达 TilingKey 0，Host 在合法输入检查通过后调用 `SetTilingKey(0)`。QKVZ、BA、O 分别对应 3 位 mask 的低、中、高位。运行时的 mask、模型和 layout 写入 tiling data。性能配置 ID 0–4 对应 35B，5–8 对应 27B，9–11 对应 397B，完整配置保留在泛化性能表中。原始模型性能表使用独立的六个 case ID。

## 复现

构建机设置 CANN 环境，使用仓库支持的 PyTorch、torch_npu 及 ATK 环境。构建单算子 wheel 时设置 `FLA_NPU_OPS=mega_gdn_prefill` 和目标 `FLA_NPU_SOC=ascend910b` 或 `ascend910_93`，然后执行 `python setup.py bdist_wheel`。安装与机器匹配的 wheel。下面从当前测试目录运行，节点 YAML 的可用卡号按运行环境填写。双标杆节点的配置方式见 [ATK 总说明](../README.md)。

```bash
python test_reference.py
python scripts/public_checks.py decay --device npu:0
python scripts/public_checks.py invalid --device npu:0
python scripts/public_checks.py cache --device npu:0
atk task -n nodes.yaml -c atk_mega_gdn_prefill.json -p executor_mega_gdn_prefill.py \
  --task accuracy -bd cpu --syc_dataset --save_data output --single_process -mt 1
atk task -n dut.yaml -c atk_mega_gdn_prefill_mss.json -p executor_mega_gdn_prefill.py \
  --task accuracy_dc --dc_loop_nums 3 --single_process -mt 1
atk task -n dut.yaml -c atk_mega_gdn_prefill_perf.json -p executor_mega_gdn_prefill.py \
  --task performance_device --save_data profile -sp --single_process -mt 1
PYTORCH_NO_NPU_MEMORY_CACHING=1 mssanitizer --tool=memcheck --log-file "$PWD/sanitizer.log" -- \
  python scripts/run_memcheck.py task -n dut.yaml -c atk_mega_gdn_prefill_mss.json \
  -p executor_mega_gdn_prefill.py --task run --mssanitizer -msl "$PWD/sanitizer.log" --single_process -mt 1
python scripts/run_memcheck.py verify "$PWD/sanitizer.log" --cases 6
python scripts/long_accuracy.py 35B 32768 1 cpu --output work/long
python scripts/long_accuracy.py 35B 32768 1 npu --output work/long --device 0
python scripts/profile_model.py kernel32 0 1 2 3 4 5 6 7 8 9 10 11 --device 0 --output work/kernel
```

`scripts/profile_model.py vllm64` 在具有完整 FLA wheel 和附件使用的 `exact_vllm` 模块的独立环境运行。两条路径使用相同 seed、激活、合并 QKVZ、BA 和 O 的权重值、cache、热槽号和请求分段，每个场景预热 2 次后取 5 次 NPU event 中位数。另采一次单独调用的 profiler 记录核数。ATK 设备耗时使用每例 op_summary 中 MegaGdnPrefill 的 20 条 Task Duration 的中位数。历史模型段使用各组件的设备耗时之和，三个口径单独记录。
