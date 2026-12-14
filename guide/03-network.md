[首页](../README.md) · [上一章](02-sequence.md) · [下一章](04-systems.md)

# 12–18｜把组件装回整网

**本章目标**　看到一个新名词，先能在前向图上指给别人看。路由选参数，索引选历史，深度混合选上游表示。共享权重不保证共享状态，训练时出现的模块也未必在部署时执行。

| 词 | 最短解释 |
| :-- | :-- |
| router / expert | 按当前表示分发 token 的函数 / 被选中的子网络 |
| residual stream | 从浅层一路传到深层的表示 |
| n-gram | 相邻 n 个 token 组成的片段 |
| shared weights / shared KV | 复用同一组参数 / 复用同一份历史表示 |
| draft / verify | 提出未来候选 / 用目标模型检查候选 |

<a name="l12" id="l12"></a>
## 12　MoE 选了 2 个专家，为什么要装 8 个？

**先读**　[图解 MoE 的路由和负载均衡](https://huggingface.co/blog/moe) → [Mixtral](https://arxiv.org/abs/2401.04088) → [DeepSeekMoE 图 2](https://arxiv.org/abs/2401.06066)。先只看一层。让 $R(x)$ 为当前 token 的路由集合，$g_i$ 为权重，$E_i$ 为专家。

$$
F(x)=E_{\mathrm{shared}}(x)+\sum_{i\in R(x)}g_i(x)E_i(x)
$$

有些模型没有共享项。算个两卡例子，GPU 0 放专家 0–3，GPU 1 放 4–7。A、B 两个 token 都从 GPU 0 来。

| token | 入选专家 | 必须跑到远端的工作 |
| :-- | :-- | :-- |
| A | 1、6 | 6 在 GPU 1，需要分发输入并合回结果 |
| B | 1、2 | 只用本地专家，但 1 同时收到 A 与 B |

**自测**　两个 token 都只激活两位专家，哪张卡更忙？能从 Top-2 推出一半通信吗？

<details><summary>参考答案</summary>

假设专家等大且无复制，GPU 0 有三次专家任务，GPU 1 一次。传输还取决于来源卡、目标卡去重、路由倾斜和共享专家摆放。换下一批，8 位都有可能被用到。总参数决定权重规模，每 token 激活量只描述部分计算量。进一步对照 [V3 的负载均衡](https://arxiv.org/abs/2412.19437) 和 [DeepEP 的 dispatch / combine](https://github.com/deepseek-ai/DeepEP)。

</details>

<a name="l13" id="l13"></a>
## 13　残差从一条线变成多条线，Attention 又在关注谁？

**先画**　同一位置在第 1、2、3、4 层的四份表示。把时间轴固定，沿深度轴读 [mHC 方法图](https://arxiv.org/abs/2512.24880) 和 [Attention Residuals 的 Full / Block 图](https://arxiv.org/abs/2603.15031)。

| 做法 | 本层拿到什么 | 代价和约束 |
| :-- | :-- | :-- |
| 普通 residual | 上一层结果，加上本次更新 | 只看最终和，很难单独重选早期某层 |
| mHC | 多条残差流经读入、跨流混合、写回 | 对残差混合施加近似双随机约束，控制深层连乘的放大。关注流宽、融合和激活读写 |
| AttnRes | 用学习到的查询对较早的层表示做加权读取 | 需要保留供读取的深度信息，Block 版本用分块降低成本 |
| Qwen4 门控残差 | [结构说明](https://huggingface.co/blog/qwen4) 中四条流混成一个子层输入，输出再分路加回 | 多流并不意味着同一个 MoE 要算四遍。门控形式按该模型确认 |

**自测**　序列只有一个 token，深度上的 Attention Residuals 还有多个候选吗？能否把它按长度为 T 的 KV 池估算？

<details><summary>参考答案</summary>

仍然可以有多个上游层或块。候选轴是深度，先看一次前向中哪些块要同时存活、是否跨流水线阶段。生成下一词时通常不会按时间回读所有旧 token 的这些中间激活。可对照 [Kimi K3 中文图解第二篇](https://marsggbo.github.io/blog/2026/20260902-kimi-k3-attnres-moe/)。

</details>

<a name="l14" id="l14"></a>
## 14　Engram、PLE 和 KV 分别记住什么？

**先读**　[Engram 图 1 与查表路径](https://arxiv.org/abs/2601.07372)，再看 [作者的演示代码](https://github.com/deepseek-ai/Engram)。把“喜欢 / 苹果 / 手机”当作一段 ID，用相邻的二元、三元片段计算地址。查回的向量可与上下文化表示做门控融合。哈希可能碰撞，多组映射让同一个片段有多路特征。

| 被查询的对象 | 地址怎样来 | 谁拥有这些内容 |
| :-- | :-- | :-- |
| 普通 embedding | 单个 token ID | 训练得到的参数，跨请求共享 |
| Engram / 分层 n-gram 嵌入 | 局部 ID 片段，可提前算地址 | 训练得到的表。不同模型的映射、插入位置和融合都需核实 |
| KV / 递归状态 | 位置、内容索引或前缀状态 | 当前输入经过模型产生，跨请求复用取决于兼容的前缀和实现 |
| MoE 专家 | 隐状态路由 | 专家权重共享，每次执行还要做子网络计算 |

在 [V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) 中，Engram 用到约 196B 参数。[Qwen4-35B-A3B 的 PLE](https://huggingface.co/blog/qwen4) 约 20.5B 参数，单 token 查 16 行，二元和三元各 8 行。把它们放在一起学习条件查表，不假定算法完全相同。

**自测**　两段话的最后三个 ID 相同，前面的故事不同。哪些地址可以相同？哪些数值仍可能不同？

<details><summary>参考答案</summary>

对同一套按二元或三元 ID 定址的表，相同片段对应相同地址。上文会影响隐藏表示、门控、历史 KV 与最终输出。大表可以考虑分片或从主存预取，但随机访存和互联延迟可能暴露。读 [DeepInfer 的 Engram 部署问答](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)，核对 GPU 与 NPU 条件。

</details>

<a name="l15" id="l15"></a>
## 15　多了视觉编码器，语言模型就改成经典 encoder–decoder 了吗？

**先看**　[中文多模态 token 拆解](https://syt-nju.github.io/files/visual-reading/multimodal-tokenization/) → [ViT 图 1](https://arxiv.org/abs/2010.11929)。把 $224\times224$ 的图像按 $16\times16$ 切块，得到 196 个图块。若每 $2\times2$ 个图块合并，剩 49 个位置。这里忽略特殊标记和动态缩放。

```mermaid
flowchart TD
  I["图像"] --> V["视觉塔"]
  I --> P["直接切块并映射"]
  V --> M["合并与投影"]
  M --> T["与文本拼入主干"]
  P --> T
  M --> K["另存视觉特征"]
  K --> C["供跨注意力读取"]
  T --> O["语言输出"]
  C --> O
```

每条路径是设计选项。沿左侧路径看 [LLaVA](https://arxiv.org/abs/2304.08485)、[Kimi K2.5](https://huggingface.co/moonshotai/Kimi-K2.5) 或 [Inkling 2 Mini](https://thinkingmachines.ai/model-card/inkling-2-mini/)。再读 [Gemma 4 12B](https://developers.googleblog.com/gemma-4-12b-the-developer-guide/) 的 encoder-free 路径。最后回到 [DeepSeek-V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)，分别找负责图像的 ViT 和负责文本因果前缀的 encoder。两者的输入和职责都不同。

**自测**　视觉塔去掉了，视觉成本一定归零吗？首字变慢优先把时间拆成哪几段？

<details><summary>参考答案</summary>

像素预处理、映射、更多主干位置都可能花时间。分开记解码图片与切块、视觉前向、特征转移、主干 prefill、首次生成。先查哪些视觉位置进入持久 KV，再估算多轮复用。只有存在可独立执行的视觉部分时，单独设视觉 worker 才有相应的切分点。

</details>

<a name="l16" id="l16"></a>
## 16　Loop Transformer 复用权重，KV 也能复用吗？

**先读**　[GLM-5.4 中文原文的 Loop 架构](https://www.zhipuai.cn/zh/research/164) 和 [Inkling 2 Mini 模型卡的 Architecture](https://thinkingmachines.ai/model-card/inkling-2-mini/)。前史只看 [Universal Transformer](https://arxiv.org/abs/1807.03819) 的共享深度与 [Huginn](https://arxiv.org/abs/2502.05171) 的可扩展循环。

```mermaid
flowchart TD
  X["输入"] --> A["前 6 层"]
  A --> B["中间 12 层"]
  B --> C{"已执行三次？"}
  C -->|否| B
  C -->|是| D["后 6 层"]
  B -.-> W["同一套中段权重"]
  B -.-> S["按访问轮次登记状态"]
```

| 对照 | Inkling 2 Mini 标准版 | GLM-5.4 公开设计 |
| :-- | :-- | :-- |
| 计算图 | 24 层权重，中间 12 层跑三遍 | 在 GLM-5 已预训练基座上，选 28 层跑两轮 |
| 新信息怎样进入 | 上一轮的输出进入下一轮 | 每轮有独立的逐 token 门控，控制写回残差的幅度，降低激活尺度漂移 |
| 历史怎么放 | [SGLang 固定版本的配置展开逻辑](https://github.com/sgl-project/sglang/blob/833eee79c3ae58b9b5e750ee172465e22e05445f/python/sglang/srt/configs/inkling2.py#L118-L208) 按每次访问登记 KV 和卷积状态 | 第二轮复用第一轮的稀疏全局 KV 和索引，另存第二轮局部窗口。相同位置可以有两个版本 |
| 需要额外核对 | [可变轮数研究变体](https://thinkingmachines.ai/news/inkling-2-mini/) 与标准检查点的共享策略有差异 | 官方披露不足以推算某引擎的物理页分配或端到端延迟 |

**自测**　Inkling 2 Mini 的权重层数、执行层次分别是多少？如果把中段改成四遍，只从结构能推出哪些变化？

<details><summary>参考答案</summary>

24 层权重，$6+12\times3+6=48$ 次层执行。假想第四遍时为 60 次。只共享参数，无法推出 KV 也只存 24 份，实际代码会看轮次和层型。不能据此断言标准权重支持任意轮数，也不能推出速度或质量按比例变化。

</details>

<a name="l17" id="l17"></a>
## 17　MTP、投机解码、DSpark 和 Indexer 分别预测什么？

**先读**　[DeepSeek-V3 第 2.2 节](https://arxiv.org/abs/2412.19437) → [投机解码算法 1](https://arxiv.org/abs/2211.17192) → [DSpark 图与摘要](https://arxiv.org/abs/2607.05147)。

| 组件 | 产物 | 部署时的问题 |
| :-- | :-- | :-- |
| 下一词训练 | 一步预测分布 | 通常每次接受一个新词 |
| MTP | 对更远未来位置的训练信号或预测 | 辅助模块可以只用于训练，也可参与草拟，需检查导出与运行方式 |
| 草拟与验证 | 一串候选，由目标模型校验 | 采样正确性取决于具体验证与纠正规则。拒绝后要恢复 KV 和递归状态 |
| DSpark | 半自回归草拟，按置信度等安排验证 | 低质量候选会消耗验证批量，服务负载也影响策略 |
| 历史 Indexer | 过去位置或块的下标 | 影响读哪些历史，和未来草稿接受率分开测 |

**自测**　基线每词 10 ms。草拟、验证和恢复共 24 ms，一轮平均实际前进 3 个词。如果只前进 2 个词呢？

<details><summary>参考答案</summary>

分别为每词 8 ms 与 12 ms。这里算的是单流平均步耗时，实际服务还要看批量、额外显存和其他请求的等待。不要只报每轮提出了几个词。

</details>

<a name="l18" id="l18"></a>
## 18　GLM 怎么把旧模型改成新结构？

**精读一份报告就够。** 打开 [GLM-5 技术报告 2.1.1、2.1.2 与表 4、5](https://arxiv.org/html/2602.15763v1)。先把“计划上线的主线”和“为了选择路线做的小模型实验”分开。

1. **适配主线**　从中期训练结束的基座出发，先用密集路径给索引器学习信号，再启用稀疏访问联合适配。报告写明 1,000 步预热与随后 20B token 的稀疏适配。读图 6 时问它比较了哪两条训练曲线。
2. **隔离结构的实验**　表 4 用 GLM-9B，没有额外训练。两种滑窗方案都用 4,096 窗，完整层与滑窗层各一半。只改放在哪些层。
3. **再给训练预算**　表 5 比较继续训练后的多类方案，还讨论 GDN 等线性混合路线。它回答的问题与表 4 不同。
4. **再追两代**　[GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) 沿用基座，主要更新后训练。[GLM-5.4](https://www.zhipuai.cn/zh/research/164) 则涉及共享深度的结构改造。读到小规模验证的训练成本比例时，先看实验模型大小。

| GLM-9B，RULER 128K | 原全注意力 | 固定交替滑窗 | 搜索得到的滑窗层序 |
| :-- | --: | --: | --: |
| 表 4，无追加训练 | 75.28 | 6.51 | 53.95 |
| 表 5，变体继续训练 190B token，原版作基线 | 75.28 | 44.93 | 69.59 |

再对照 [DeepSeek-V4.1 Flash 的 Pre-training 段落](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)。该模型从头进行多模态预训练，报告先在 64K 下训练稀疏注意力，再扩到 1M。读每份报告都先辨认初始权重、训练信号和发生结构切换的时间点。

**自测**　这能证明所有混合模型都该用同一个 1∶1 层序吗？

<details><summary>参考答案</summary>

能说明在这组模型、窗口和评测上，层的位置和训练适配都很重要。表 4 的搜索在 16K 做，再迁移到其他长度。它没有覆盖所有基座、任务和窗口。应继续看表 5 的 MRCR、HELMET-ICL 与 RepoQA，也不能把 GLM-9B 消融写成 GLM-5 旗舰的最终部署结构。

</details>

[下一章 → 19–22 拿着结构图查显存、通信和存储](04-systems.md)
