[首页](../README.md) · [上一章](03-network.md) · [项目交接](../PROJECT.md)

# 19–22｜从模型配置推到 GPU、组网和存储

**目标**　提出一条能用实测推翻的硬件判断。先算逻辑载荷，再看引擎怎样分配、复制、搬运。拿同一条请求分别走一遍训练、prefill、decode，才能解释为什么某项改进只在部分场景兑现。

| 词 | 这里量的是什么 |
| :-- | :-- |
| HBM / DRAM / NVMe | GPU 显存、主机内存、固态存储，容量与访问延迟差异大 |
| FLOPs / bytes | 算术工作量 / 实际搬运量。二者的比值反映算术强度 |
| state slot / checkpoint | 状态存放单元 / 某段前缀末尾可恢复的快照 |
| TTFT / TPOT | 首词等待 / 生成阶段每个输出词元用时。需要注明统计口径 |
| P / D | 处理输入前缀的 worker / 继续生成的 worker |

<a name="l19" id="l19"></a>
## 19　先算内存，再看哪个池先满

**先读**　[SGLang 混合模型内存示例](https://docs.sglang.io/docs/advanced_features/hybrid_model_memory) 和 [前缀检查点](https://docs.sglang.io/docs/advanced_features/hybrid_cache_checkpoints)。一条请求的普通 KV 理论载荷可按层求和。$\ell$ 是层，$n_\ell$ 是实际保留的位置数，$h_\ell$ 是 KV 头数，$d$ 是每头宽度，$b$ 是每元素字节数。

$$
M_{\mathrm{KV}}=\sum_\ell n_\ell h_\ell(d_{k,\ell}b_{k,\ell}+d_{v,\ell}b_{v,\ell})
$$

常规全局层 $n=T$，仅需局部窗口的层可取 $n=\min(T,W)$。这是单请求、无副本、无共享、未计页对齐的载荷。MLA 要改成实际缓存字段。共享缓存只算一次，索引、量化尺度、卷积状态、检查点和预留页都要另加。

**练习 A · 用真实配置算理想值。** [MiMo-V2.6-Flash-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/raw/main/config.json) 中，9 层全局各 4 个 KV 头，39 层局部各 8 个，窗口 128，K 宽 192，V 宽 128。假设两者均用 BF16，$T=131072$，只保留每层继续单向生成所需的历史。

| 部分 | 代入 | 逻辑载荷 |
| :-- | :-- | --: |
| 全局 | $9\times131072\times4\times320\times2$ | 2,880 MiB |
| 局部 | $39\times128\times8\times320\times2$ | 24.375 MiB |
| 合计 | 不含权重、分片与实现开销 | 2,904.375 MiB |

**练习 B · 换一种表示。** [V4.1 Flash 内核文章](https://www.sglang.io/blog/deepseek-v4.1-flash-kernel-optimization) 给出主 KV 每条 288 B、索引键 68 B。三个来源每两个位置合一，第四个一对一。只算持久全局部分，每原始位置 $(288+68)\times(3/2+1)=890$ B。131,072 个位置合计 111.25 MiB。局部窗口、实际分配布局等另算。这两题的模型、精度与计入项目都不同，不能拿比值做速度预测。

**练习 C · 两个方向相反的现场。**

| 观察 | 先解释哪件事 | 验证点 |
| :-- | :-- | :-- |
| [官方示例](https://docs.sglang.io/docs/advanced_features/hybrid_model_memory) 有 5,890,560 个 KV token 额度，429 个状态槽，每请求用 5 槽 | 状态最多支持 85 条同时运行请求 | 槽数随检查点、重叠调度和草拟策略变化，5 不是通用常数 |
| [GLM-5.3-Flash 的 H200 试验](https://www.lmsys.org/blog/2026-11-01-glm53-h200-pd/) 初始 KV 近满，递归池只用约 5% | 长输入增加逐位置 KV，单条请求的递归状态不随 T 同步变大 | 固定并发扫长度，再固定长度扫并发。同步读两个池的峰值和可用空间 |

**自测**　D 端命中前 30,000 个 token 的 KV，可否直接从某条相似请求的最终递归状态继续？

<details><summary>参考答案</summary>

需要与这条请求的确切前缀、同一位置匹配的递归和卷积状态。没有快照时，从更早的有效边界重算或从 P 传入。上述 GLM 实现让 D 复用已有目标 KV，只收缺失部分，同时由 P 传递每个请求完整输入末尾的递归状态。池能否借用空间可再查 [Unified Memory](https://docs.sglang.io/docs/advanced_features/unified_memory)，检查点语义仍需满足。

</details>

<a name="l20" id="l20"></a>
## 20　在哪个维度切开，通信在哪里发生？

**先认轴**　[并行策略说明](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html) 适合查术语。[Kimi K3.1 Pro 工程文章图 4、5](https://www.sglang.io/blog/kimi-k3.1-pro-day0-support) 适合练习沿一层逐段追踪。中文补读 [训练与 Serving Infra 原站](https://marsggbo.github.io/blog/2026/20260902-kimi-k3-infra/) 或 [知乎同文](https://zhuanlan.zhihu.com/p/2083925603560984814)，重点看并行布局与跨卡数据。知乎可能需要登录。

| 选择 | 切什么 | 要付什么代价 |
| :-- | :-- | :-- |
| TP 张量并行 | 同一层矩阵的行、列或头 | 层内聚合。KV 头太少或潜向量共享时，某些实现会复制缓存 |
| PP 流水并行 | 深度上的一段层 | 阶段间传激活、等待最慢阶段。Loop 与跨层读取会改变边界 |
| DP Attention | 不同请求归不同注意力副本 | 减少 KV 重复，需均衡不同长度。训练中的普通 DP 还涉及梯度同步 |
| CP / PCP / DCP | 序列位置、输入段或 decode 的历史 | 交换 KV、索引候选或局部结果，再做正确归并 |
| EP 专家并行 | 不同专家放在不同 rank | token 分发和回收，常用 All-to-All，关注热点和跨节点比例 |
| P/D 分离 | 输入阶段和生成阶段 | 移交 KV、状态或重建信息。先看两边是否同布局，再估传输和重排 |

**案例一 · 8 张 H200 的两种角色。** [V4.1 Flash 分离部署](https://www.lmsys.org/blog/2026-11-05-deepseek-v41-h200-pd-optimization/) 中，P 用 4 张卡做 TP4 / CP4 / EP4，D 用另 4 张做 TP4 / DP4 / EP4。各并行组作用于不同算子，复用同一批卡。直接相乘会算错。再比较 [DeepInfer 生产问答](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md) 里的小 EP prefill 与宽 EP decode。EP 的数字是并行组规模，还需看一个 rank 分到几个专家，以及有没有冗余副本。

**案例二 · 稀疏选取也得跨卡。** Kimi K3.1 Pro 这条 DCP8 路径把位置 $p$ 的 KV 和索引键一同放到 $p\bmod8$ 对应的 GPU。每张卡先算本地候选，跨卡确定全局结果。若一味要求每卡只交 256 个候选，最相关的 2,048 项可能全在同一张卡上。文中的快速路径按阈值判断截断是否安全，不安全时退回更完整的合并。

**案例三 · 换个负载，排序翻转。** 同一篇 [Kimi 工程文章的 LoRA rollout 实验](https://www.sglang.io/blog/kimi-k3.1-pro-day0-support)，32 张 H200。这里比较的是每个 decode step 的时间，不是上一段 DCP8 的独立加速比。

| 同时运行的请求数 | 注意力 TP32 | 四组各 8 卡的 DP Attention | 哪个更快 |
| :-- | --: | --: | :-- |
| 64 | 110.5 ms | 136.0 ms | TP32 |
| 256 | 202.6 ms | 166.6 ms | 四组 DP |

**自测**　把 TP32 的注意力改为四组各 8 卡，哪些通信可能消失，哪些仍在？能直接把 256 当成公司的切换阈值吗？

<details><summary>参考答案</summary>

该实验把注意力归约限制在单节点内，也减少每卡重复的 KV。MoE 仍跨 32 卡。小负载下每组工作量变小，分组收益可能抵不过损失。两处采样点只能说明排序在这些条件下改变。要重测长度分布、批量、互联、并行组、精度和实现版本。

</details>

<a name="l21" id="l21"></a>
## 21　为什么 MiniMax M4 会把选块做在前两层？

**沿一条因果链读**　[M4 报告图 3](https://arxiv.org/html/2612.11484v1) → [MSA2 的 3.2.2 与 3.3](https://arxiv.org/html/2612.07395v1) → [MFlashKV 的系统设计和评估](https://arxiv.org/html/2612.09588v1)。先查选取器怎样学，再看索引何时可用，最后算一页能装几条记录。

```mermaid
flowchart TD
  P["第 n−2 层的中间表示"] --> I["为第 n 层打分与选块"]
  P --> W["继续运行主干"]
  I --> R{"块已在 HBM？"}
  R -->|命中| H["可用的 KV"]
  R -->|缺失| F["从存储取回所需页"]
  F --> H
  H --> A["第 n 层主注意力"]
  W --> A
```

1. **谁发起读取**　从第三层开始，索引分支可用第 n−2 层的中间结果。训练时就学习这条路径，主分支实际消费该选择。它和引擎猜未来访问可能出错后再补取的机制不同。
2. **一页是多少**　每个位置一份 256 维共享向量，按 8 位载荷计。$16\times256\times1=4096$ B，恰好 4 KiB。128 块全部缺失时，理想数据载荷为 512 KiB，按单次查询、单个此类层、不计索引和其他开销算。
3. **谁会卡住**　索引留在 HBM，冷 KV 可在更低层。提前选块让读取有机会与主干计算重叠。只要所需的最后一页迟到，注意力仍可能等待。

**自测**　平均盘带宽够，为什么 TPOT 的 P99 仍可能变差？要向系统团队拿什么数据？

<details><summary>参考答案</summary>

看每步未命中页数的分布、4 KiB 随机读 IOPS、队列深度、跨机比例、最后一页完成时间和可重叠的计算窗口。固定上下文和并发，对比热缓存、冷缓存、只放 HBM 三组。MFlashKV 展示的是一种协同设计，无法推断所有 M4 服务都使用相同盘和网络。

</details>

### 在三个阶段用同一张账本

| 阶段 | 主要工作 | 同一项创新要重新问什么 |
| :-- | :-- | :-- |
| 训练 | 整段前向、反向、更新，保留或重算激活 | Top-k 怎样得到训练信号？状态递推如何分块？权重共享后反向要经过几次执行？ |
| Prefill | 一次处理许多位置，建立后续所需状态 | 哪些层必须跑满整段？压缩和稀疏能否抵消选取开销？视觉输入有多长？ |
| Decode | 反复生成少数新词，读取权重和历史 | 每步读几字节、发几次通信？当前批量能否摊薄参数读取？状态如何追加或回滚？ |

容易混淆的两项实现改进可回读 [FlashAttention](https://arxiv.org/abs/2205.14135) 和 [PagedAttention](https://arxiv.org/abs/2309.06180)。前者用分块和在线归一化减少中间读写，可以保持精确稠密注意力的数学定义。后者改变 KV 的物理分配与寻址。两者本身均不要求模型学会选历史。

<a name="l22" id="l22"></a>
## 22　结业任务｜只给一张配置，先做判断，再找反例

**任务 A**　对照 [Qwen4-35B-A3B 配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) 和 [SGLang 适配说明](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B)。同事说“名字是 35B，BF16 按 70 GB 算就行。只有 10 个 full 层，直接沿用旧的 KV 池”。指出三处缺项。

<details><summary>参考答案</summary>

先检查 PLE 是否单列。该部署说明给出的 BF16 权重含表约 106 GiB，实际驻留还受精度与卸载影响。其次，10 层 QSA 有主 KV 和索引路径。另 30 层 GDN 有递归与短卷积状态。最后还要为工作区、图捕获、检查点等留空间。读源码时对照 [QSA indexer](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/qsa/qsa_indexer.py)，搜 `block_topk` 验证预算单位。

</details>

**任务 B**　同一个长前缀派生 64 条请求，某同事计划“让 D 全部共享前缀，每个请求只留最后一个 token”。对照 [GLM-5.3-Flash](https://www.lmsys.org/blog/2026-11-01-glm53-h200-pd/) 与 [Inkling 2 Mini 的层展开](https://github.com/sgl-project/sglang/blob/833eee79c3ae58b9b5e750ee172465e22e05445f/python/sglang/srt/configs/inkling2.py#L118-L208)，画出哪些信息只存一份，分叉后哪些必须独立推进。

<details><summary>参考答案</summary>

完全匹配的不可变前缀 KV 可以按实现引用共享。分叉后的新 KV、状态和卷积尾部必须体现各自内容。递归层还要有匹配分叉点的快照或重算路径。循环模型先按实际访问展开层号，不能只按物理权重数分池。比较单请求、64 条共享前缀、64 条独立前缀时的每池占用、传输字节和首词延迟。

</details>

### 下次读任何新模型，复制这七行

```text
型号与证据　版本、日期、原文小节、配置字段、代码 revision，哪些只披露了报告
整网与输入　模态、可见性、位置、物理层、执行层、训练目标
逐层结构　哪些层读全局、局部、索引、状态，哪些层共享来源
权重与激活　总量、每词激活、查表、专家分布、训练激活与重算
每请求历史　每位置字节、固定状态、分叉和回滚、检查点、可重建部分
机器与互联　每卡驻留、每步读取、跨卡传什么、谁在等谁
可证伪判断　预期瓶颈、只改一个变量的测试、能推翻判断的指标
```

**完成标准**　用一张图解释结构，用一个算例解释代价，用一组对照实验承认判断可能错在哪里。若只想补一处短板，回到 [逐层图和原始证据](../maps/evolution.md)。若开始讨论如何调度、如何压测、如何排障，转到 [推理引擎学习](https://github.com/aiyinyuedejustin/llm-inference-learning)。
