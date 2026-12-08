# mega_gdn_prefill

归一化后的 packed BF16 激活从 QKVZ、BA 投影进入单个 A2/A3 MIX kernel，经过因果卷积、GDN、gated RMSNorm 和 O 投影，返回 BF16 的 attention_out，同时原位更新请求选中的两份 cache。入口 AddRMSNorm 和最终残差加法由调用方完成。

```python
from fla_npu.ops.ascendc import mega_gdn_prefill

attention_out = mega_gdn_prefill(
    x, qkvz_weight, qkvz_scale, ba_weight, ba_scale,
    conv_weight, a_log, dt_bias, gated_norm_weight, out_proj_weight,
    out_proj_scale, conv_cache, ssm_cache, state_indices, has_initial_state,
    query_start_loc, num_k_heads=K, num_v_heads=V, head_k_dim=128,
    head_v_dim=128, qkvz_layout="flat", eps=1e-6,
)
```

## 模型与数据

| 模型 | H | K | V | 常用布局 | 接口文档中的 S | 物理 cache 示例 (M,L) |
|---|---:|---:|---:|---|---|---|
| 35B | 2048 | 16 | 32 | interleaved | 4095、32768 | 627,6 |
| 27B | 5120 | 8 | 24 | flat | 13440、32435 | 1255,7 或 1317,7 |
| 397B | 4096 | 2 | 8 | flat | 19200、20362 | 1805,6 |

令 D=128，C=(2K+V)D，Z=VD，Q=C+Z，R=V/K。三组模型都支持两种布局、三个投影独立选择精度、单请求和多请求。所有公开 Tensor 采用同一 NPU 上的连续稠密存储，运行时同时接受表示普通稠密张量的 ND 和 NCHW 格式。

| 输入或输出 | 形状 | 类型与含义 |
|---|---|---|
| x、attention_out | [S,H] | BF16 |
| QKVZ、BA、O 权重 | (I,J) 分别为 (H,Q)、(H,2V)、(Z,H) | BF16 权重物理形状 [J,I]，INT8 权重 [I,J] |
| 三个 scale | [J] | INT8 权重必须提供 BF16 每输出通道 scale。BF16 权重路径忽略该参数，可传 None |
| conv_weight | [4,C] | BF16，按最旧至当前共四个 tap 排列，列顺序为 flat Q、K、V |
| a_log、dt_bias | [V] | FP32 |
| gated_norm_weight | [128] | BF16，每个 value head 共享 |
| conv_cache | [M,L,C] | BF16，L≥3；每个选中槽的前三行保存最后三个卷积输入 |
| ssm_cache | [M,V,128,128] | FP32，末两轴依次为 value、key |
| state_indices、has_initial_state | [N] | INT32 槽号，BOOL 热状态标志 |
| query_start_loc | [N+1] | INT32，严格递增，从 0 到 S |

flat 将全部 Q、K、V、Z 依次连排，BA 为全部 B 后接全部 A。interleaved 在每个 key head 内依次排列 Q、K、对应的 R 个 V 及 R 个 Z，BA 为该组的 R 个 B 后接 R 个 A。QKVZ 的通道 scale 与合并权重的输出通道顺序相同。

## 状态、量化与异常

每个请求从自身起点按 32 切块。热请求读取指定槽，冷请求以零卷积历史和零 SSM 状态开始。令 d=exp(g)，p=(dH)k，u=β(v−p)，新状态为 dH+ukᵀ，输出为新状态乘 q/√128。Q/K 归一化的平方和下限为 1e-12，β 经 sigmoid 后舍入到 BF16。未选槽和所有槽的卷积历史后缀保留原值。返回的 attention_out 是新增的稠密张量。

INT8 激活以整行绝对最大值的下限 1e-12 除以 127 得到 FP32 scale，按最近偶数舍入量化。输入端的 INT8 投影共享逐 token 激活。O 带量化时使用 gated RMSNorm 输出重新计算 scale。

每个请求至少一个 token，S≤2³¹−1，1≤N≤min(M,S)，各槽号互异且在 [0,M) 内，eps 必须有限且为正。公开入口会检查模型组合、维度、宽度、dtype、layout、设备、连续性、量化 scale、元数据和值域，并在修改 cache 前报出相关参数。块长在算子内部固定为 32。底层 ACLNN 的槽号和边界使用 Host IntArray，Python 入口按当前流读取 INT32 索引以校验并构造这些数组。
