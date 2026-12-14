[首页](../README.md) · [上一章](01-basics.md) · [逐层对比](../maps/evolution.md) · [下一章](03-network.md)

# 05–11｜历史怎样存、怎样更新、怎样找

**先记三件事**　减每个位置的字节、减留存的位置数、减每次读的位置数，是三种收益。递归层把历史折进状态，前缀分叉时仍要能恢复它。现代模型会把这些设计叠在一起。

| 术语 | 读作 | 要找的对象 |
| :-- | :-- | :-- |
| KV cache | 历史键值缓存 | 每层每个位置存了哪几列 |
| latent / pooling | 潜向量 / 聚合 | 缩小特征宽度，还是合并相邻位置 |
| SSM / recurrence | 状态空间模型 / 递推 | 旧状态、写入、读出各是什么 |
| indexer / Top-k | 索引打分器 / 前 k 项 | 候选是单位置还是块，哪些查询共享结果 |
| prefill / decode | 处理输入前缀 / 生成阶段 | 同一层在整段和单步两种形状下如何执行 |

<a name="l05" id="l05"></a>
## 05　MHA → MQA → GQA，为什么头会比查询少？

**先读**　[GQA 图 2](https://arxiv.org/abs/2305.13245)，再找 [Llama 的 repeat_kv](https://github.com/meta-llama/llama3/blob/main/llama/model.py)。固定 8 个 Q 头，每头的 K、V 各宽 128，BF16 每元素 2 字节。下面都是单层每个新位置的理论载荷。

| 结构 | Q 头 → KV 头 | 如何共享 | 载荷 |
| :-- | :-- | :-- | --: |
| MHA | 8 → 8 | 各自一套 | 4,096 B |
| GQA | 8 → 2 | 每四个查询头共用一套 | 1,024 B |
| MQA | 8 → 1 | 所有查询头共用一套 | 512 B |

从 8 头减到 2 头，四个不同查询仍可对相同 K 得到不同分数。看源码时区分逻辑展开和物理缓存。高效内核可以复用读入的 KV，未必把每份都复制出来。

**自测**　把 GQA 的上下文翻倍，KV 头减半，别的量固定。容量、单步查询行数与每行候选长度怎样变？

<details><summary>参考答案</summary>

理想 KV 容量持平。每个新 token 的查询头数不变，每行可见候选翻倍。实际速度还取决于 KV 复用、分片或复制和内核效率。

</details>

<a name="l06" id="l06"></a>
## 06　MLA 为什么能少存，又为什么要拆出位置分量？

**先看**　[中文交互图，第 2–3 节](https://syt-nju.github.io/files/visual-reading/deepseek-v2-mla/)。随后只读 [DeepSeek-V2 的 Multi-head Latent Attention](https://arxiv.org/abs/2405.04434)。

普通做法把各头展开好的 K、V 存下。MLA 先压出共享的 $c_t$，再由不同投影恢复各头内容。对第 $h$ 个头，忽略位置分量，按列向量写可以直接换乘法顺序。

$$
q_h^\top(W_h^K c_t)=((W_h^K)^\top q_h)^\top c_t
$$

左边为历史位置展开 K，右边把一部分变换挪到查询侧。值的线性上投影也可移到加权汇总之后。若在上投影后夹着依赖历史位置的旋转，不能直接做同样的固定吸收。解耦 RoPE 让内容和位置分开处理。

**自测**　教学配置只缓存 512 维潜向量和 64 维位置键，均为 BF16。每位置每层多少字节？比 05 的两头 GQA 一定小吗？

<details><summary>参考答案</summary>

$(512+64)\times2=1,152$ B，高于刚才的 1,024 B。两组假设的宽度和表达能力不同，不能据此评价模型优劣。也不能再给潜向量乘一次 K、V 的 2，因为它们共享这个向量。prefill 和 decode 还可能选用不同的展开或吸收路径。

</details>

<a name="l07" id="l07"></a>
## 07　滑窗外的词彻底消失了吗？

**先读**　[Mistral 7B 的 Sliding Window Attention](https://arxiv.org/abs/2310.06825)。对照 [MiMo 层序与 MTP 中文图](https://syt-nju.github.io/files/visual-reading/mimo-mtp-swa-not-mla/)，辨认哪些层保留完整历史。

![第八个位置在滑窗与动态选取中读到的对象不同](../maps/masks.svg)

约定窗口 $W=3$ **含当前位置**。第 8 位单层直接看到 6、7、8。第 6 位上一层已读 4、5、6，所以第二层第 8 位最远可能收到第 4 位的信息。连续 $L$ 层纯滑窗、步长 1、没有别的长程边，潜在覆盖最多 $1+L(W-1)$ 个位置，且不能超过已有长度。间接可达不保证内容无损。

**自测**　只有滑窗层时，能否循环覆盖旧槽？插入一层全局注意力后，所有层都能这样覆盖吗？

<details><summary>参考答案</summary>

单向继续解码时，滑窗层可在其规则允许后覆盖过期槽，另需考虑回滚和前缀复用。全局层仍需可访问它自己的旧 KV。不同实现有的用左侧距离、有的用总窗口宽度，核对是否含当前位，是否另有常驻 sink 或全局位。

</details>

<a name="l08" id="l08"></a>
## 08　把 Mamba 和线性注意力放在一起，边界在哪？

**先看一个等式。** 令 $k,v,q$ 为列向量，$\phi$ 是特征映射。把每次写入的外积累加成 $S_t$，再用查询读。这里省略归一化项，展示分子。

$$
S_t=S_{t-1}+v_t\phi(k_t)^\top,\qquad
S_t\phi(q_t)=\sum_{j\le t}v_j\bigl(\phi(k_j)^\top\phi(q_t)\bigr)
$$

右边逐个对历史求和，左边先聚合再查询。若特征宽度和 V 宽度都为 2，读到第 100 个词，矩阵仍是 $2\times2$。需要归一化时还可递推特征和。这并不能把一般 softmax 注意力无损改写成任意小的固定矩阵。

| 路线 | 先读哪里 | 只带走这个问题 |
| :-- | :-- | :-- |
| 核化线性注意力 | [Transformers are RNNs，第 3 节](https://arxiv.org/abs/2006.16236) | 换求和顺序以后，历史还可逐条寻址吗？ |
| S4 → Mamba | [S4](https://arxiv.org/abs/2111.00396) 看背景，[Mamba 图 1 与算法 2](https://arxiv.org/abs/2312.00752) 看选择性 | $h_t=A_t h_{t-1}+B_t x_t$ 中哪些量会随输入变？旧状态怎样保留？ |
| Mamba-2 | [SSD 对偶与分块图](https://arxiv.org/abs/2405.21060) | 哪些有结构约束的状态空间计算也可写成矩阵乘法？并行处理一段时怎样传边界？ |

**连接点**　在生成时都可以递推更新有限大小的状态。状态转移的约束、写入方式和等价的并行算式各有不同。这里的 SSD 是 State Space Duality，到 21 讲才指固态盘。整段训练可用 scan 或分块矩阵运算，逐 token 递推只是一种执行形式。

**自测**　既然状态大小固定，一条 1M 输入就和 1K 输入一样便宜吗？

<details><summary>参考答案</summary>

处理输入仍要逐步吸收信息，训练还需激活或重算。固定的是该递归层单条序列继续前进所需的核心状态规模。混合模型里的全局层、前缀检查点和分支副本都另计。

</details>

<a name="l09" id="l09"></a>
## 09　DeltaNet 到 GDN、KDA，怎样纠正一条旧关联？

**先读**　[中文手算笔记 2–6](https://github.com/superAngGao/GDN-files/blob/main/gated_deltanet_algorithm_note_zh.md) → [Gated DeltaNet 更新式](https://arxiv.org/abs/2412.06464) → [Kimi Linear 的 KDA](https://arxiv.org/abs/2510.26692)。想看根源再补 [快速权重](https://arxiv.org/abs/2102.11174) 和 [并行 DeltaNet](https://arxiv.org/abs/2406.06484)。

把状态 $S$ 当作“给出键就能读出一个预测”的矩阵。用列向量、归一化键和标量门写出 GDN 的核心，省去卷积、输出门与归一化等外围组件。

$$
\bar S=\alpha S_{t-1},\qquad
S_t=\bar S+\beta(v_t-\bar S k_t)k_t^\top,\qquad y_t=S_tq_t
$$

| 步骤 | 同一个键 $k=(1,0)^\top$，旧状态第一列为 $(2,0)^\top$，新值 $(0,4)^\top$ |
| :-- | :-- |
| 先遗忘 | 取 $\alpha=0.5$，第一列变成 $(1,0)^\top$，其他列也衰减 |
| 先读再算误差 | 新目标减去预测，得 $(-1,4)^\top$ |
| 写入 | 取 $\beta=0.5$，第一列变成 $(0.5,2)^\top$。这次纠错不直接改第二列 |

![用同一个单位键更新二乘二矩阵。加法直接叠加，DeltaNet 按误差覆盖，GDN 先遗忘再写入。](../maps/state.svg)

图中用恒等特征映射，省略归一化分母，比较写入后的状态。注意最右图第二列，虽然这次没有向它纠错，遗忘门仍让 6 变成了 3。

普通加法保留叠加项。Delta rule 写入预测误差。GDN 再控制遗忘。KDA 把遗忘调到更细的通道维度。对照 [KDA 中文拆解](https://marsggbo.github.io/blog/2026/20260902-kimi-k3-kda/) 和 [Kimi K3 工程图](https://www.sglang.io/blog/kimi-k3-day0-support)，找状态矩阵、短卷积和分块边界。

**自测**　若 $\alpha=\beta=1$ 且键是单位向量，这次写入后同一个键再读到什么？其他键一定不变吗？

<details><summary>参考答案</summary>

新值，因为 $k^\top k=1$。正交键不受这次纠错项影响，方向重叠的键会受到影响。这就是固定容量关联记忆可能互相干扰的一种来源。递归层搭配显式长程读取，可以为精确访问留另一条路径。

</details>

<a name="l10" id="l10"></a>
## 10　Indexer 怎么选？同样 2,048，究竟读了多少？

**先读**　[DeepSeek-V3.2 的 DSA](https://arxiv.org/html/2512.02556v1)，看 Lightning Indexer 和主注意力接在何处。再用 [MSA2 图 1](https://arxiv.org/html/2612.07395v1) 对照。

```mermaid
flowchart TD
  X["当前位置表示"] --> Q["主查询"]
  X --> I["索引查询"]
  K["历史索引键或块摘要"] --> R["便宜的打分"]
  I --> R
  R --> T["选位置或块"]
  T --> G["取回入选记录"]
  H["可访问的历史 KV"] --> G
  G --> A["在入选集合内做注意力"]
  Q --> A
```

**选取器怎么学会挑位置？** 看 V3.2 报告的 Dense Warm-up。暂时保留完整注意力，冻结索引器以外的参数。把主注意力各头分数汇总，沿序列归一化成一份教师分布，用 KL 散度衡量索引分布偏离它多少。切换到稀疏阶段后，索引器仍有自己的损失，主模型根据语言建模损失更新。这解释了为什么不能只在推理时给任意旧模型插一个随机的 Top-k。第 18 讲再看 GLM 的适配。

**用 8 个位置手算。** 索引分数假设为 $[9,1,2,3,8,4,1,2]$。按位置选两项，取 1、5。若每两项成块、块分取最大、只选一块，同样读两项却取 1、2。玩具规则用来隔离粒度，实际模型的打分和尾块规则各不相同。

| 型号和证据 | 预算单位 | 读实现时找什么 |
| :-- | :-- | :-- |
| [Kimi K3.1 Pro](https://www.sglang.io/blog/kimi-k3.1-pro-day0-support) 的 DSA | 选 2,048 个位置 | 位置被分到多卡后，如何得到全局一致的 Top-k |
| [Qwen4](https://huggingface.co/blog/qwen4) 的 QSA | 至多 512 组 × 4 个位置 | 读入选组内的单个 token，未完尾组还可能多 0–3 个 |
| [MiniMax M3.1 Flash](https://www.sglang.io/blog/minimax-m3.1-flash-day0-support) 的 MSA | 每 KV 头 16 块 × 128 个位置 | 不同 KV 头选集可能不同，留意局部块、去重与边界 |
| [MiniMax M4](https://arxiv.org/html/2612.11484v1) 的 MSA2 | 128 块 × 16 个位置 | 128 个查询头共享一个 KV 头和选块结果，读出的同一向量供多个查询复用 |

**自测**　上限固定，为什么 128K 到 1M 的延迟和显存仍可能增加？什么情况下短序列直接做全注意力更合算？

<details><summary>参考答案</summary>

轻量打分也可能扫描随历史增长的索引。下次查询可以选另一批位置，候选 KV 仍须可达。分布式选取、随机读、块浪费和搬运都有成本。候选本来就不够多时，选取的开销可能超过省下的计算。要对比同形状下索引、选取、取回和主计算的分段时间。

</details>

<a name="l11" id="l11"></a>
## 11　从 V4 到 V4.1 Flash，压缩和共享分别发生在哪里？

**先看**　[V4 中文交互图](https://syt-nju.github.io/files/visual-reading/deepseek-v4-report/) 和 [两种压缩模块的定义](https://huggingface.co/docs/transformers/model_doc/deepseek_v4)。再转到 [V4.1 Flash 模型卡的 Architecture / CSA2](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) 和 [因果编码解码中文图](https://syt-nju.github.io/files/visual-reading/deepseek-v4-1-flash-ced/)。

| 组件 | 动了哪个量 | 保留什么 |
| :-- | :-- | :-- |
| V4 的 CSA | 较低比例沿序列压缩，典型步幅 4，再选压缩条目 | 近邻仍走局部窗口。远端精读的是压缩表示 |
| V4 的 HCA | 更强的聚合，典型每 128 个位置一条 | 读取所有可见的聚合条目，不另做 Top-k |
| V4.1 的 CSA2 | 在层间分别复用主 KV、索引键、入选下标 | 对照 Full、Reindex、Reuse 三种职责。此处 Full 指完整执行该分支 |
| V4.1 的 CED | 前 20 层因果编码，后 20 层解码。解码段的全局 KV 来自编码段 | 还要保留或重建局部窗口，生成新词依然经过 40 层 |

**复核**　[1017 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/config.json) 的全局 KV 来源为 2、8、14、20，索引来源还包括 24、28、32、36。后面的索引层能在限定候选集内重排。对照 [SGLang 的缓存分解图](https://www.sglang.io/blog/deepseek-v4.1-flash-kernel-optimization)，长前缀主要跑编码段，解码段重放末尾约 128 个 token 来恢复局部上下文。看 [YOCO](https://arxiv.org/abs/2405.05254) 可补跨层共享的前史。

**自测**　看到“encoder–decoder”就能推断它和 BERT 一样双向，或生成时只跑后 20 层吗？

<details><summary>参考答案</summary>

两项都不能。先画可见性，再追 K、V 的生产者。这个编码段保持因果性，新词也要经过它。节省长输入的重复计算和节省每个输出步的计算是两个不同的问题。

</details>

[下一章 → 12–18 专家、残差、记忆、视觉、循环和训练](03-network.md)
