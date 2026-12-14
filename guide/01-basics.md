[首页](../README.md) · [概念地图](../maps/axes.md) · [下一章](02-sequence.md)

# 01–04｜把一个 token 送过一层

**目标**　能在纸上画出一次因果前向，并解释旧位置为什么通常可以复用。先分清谁能看谁，再看拿什么去匹配，最后看结果怎样传到下一层。后面的新结构都可以在这张图上标出改动。

| 词 | 本章的意思 |
| :-- | :-- |
| token / embedding | 分词后的单位 / 按 ID 找出的起始向量 |
| hidden state | 某层某位置当前的表示。它随上下文和深度变化 |
| mask / causal | 限制可见边的规则 / 不依赖未来位置 |
| head / logits | 一组投影与匹配通道 / 归一化前的分数 |
| FFN / residual | 逐位置前馈网络 / 把更新加回旧表示的路径 |

<a name="l01" id="l01"></a>
## 01　追加“手机”，“苹果”的向量要改吗？

手工把句子切为「我 / 喜欢 / 苹果」，再加「手机」。这些是教学位置，真实 tokenizer 可能切得不同。先固定原有 ID、位置和推理设置。

![从第 3 行找出允许读取的位置](../maps/masks.svg)

| 架构 | 第 3 个位置“苹果”能否直接读第 4 个位置？ | 典型任务与使用方式 |
| :-- | :-- | :-- |
| BERT 式双向编码 | 可以。旧位置的上下文化表示可能改变 | 句子分类、逐词标注、文本对重排。分类头可接在聚合表示上 |
| GPT 式因果主干 | 不可以。第 4 位可以直接读第 3 位的“苹果” | 用第 3 位的分数预测第 4 位。训练时也可把许多位置一起算 |
| 经典翻译 Transformer | 先分清源和目标。源端可以双向，目标端自注意力因果，跨注意力可读源端 | 翻译或序列到序列。解码器查询来自目标，跨注意力的 K、V 来自源 |
| 因果 CED | 编码段与解码段都尊重因果顺序 | 第 11 讲追踪全局 KV 的来源与尾段重放 |

**先读**　[原始 Transformer 图 1 与 3.1](https://arxiv.org/abs/1706.03762)，再看 [BERT 图 1](https://arxiv.org/abs/1810.04805)。GPT 一侧看 [图解 GPT-2 中的 masked self-attention](https://jalammar.github.io/illustrated-gpt2/)。分类选型时补 [ModernBERT](https://arxiv.org/abs/2412.13663)，用同数据上的准确率、吞吐、成本与输出约束比较。双向可见性本身不保证分类更准。

**自测**　分词没变，加入“手机”以后，“苹果”的输入 embedding、最终表示、这个前缀下一词的概率一定都变吗？

<details><summary>参考答案</summary>

查表向量不变。双向模型的最终表示可能受新词影响。标准因果主干里，第 3 位的输出分布仍对应同一个前缀。现在要继续生成时读的是第 4 位的分布。线上若连前缀 ID 都变了，先查 [分词边界](https://huggingface.co/learn/llm-course/chapter6/5) 和模板。

</details>

<a name="l02" id="l02"></a>
## 02　用 4 个位置算一次注意力

省略 batch，设输入 $X$ 是 $4\times8$。分两个头，每头宽 4。先看其中一头，$W_Q,W_K,W_V$ 各为 $8\times4$。$Q$ 表示要找什么，$K$ 用于匹配，$V$ 是取回的信息。

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,\qquad
Y=\mathrm{softmax}_{\mathrm{row}}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
$$

| 步骤 | 每头形状 | 纸上做什么 |
| :-- | :-- | :-- |
| 投影 | $Q,K,V$ 各为 $4\times4$ | 给每一行标出对应的词 |
| 打分、加 mask | $4\times4$ | 第 3 行的第 4 列加 $-\infty$，只沿行归一化 |
| 加权求和 | $4\times4$ | 用第 3 行的四个权重混合四行 V |
| 拼头、输出投影 | 拼成 $4\times8$ | 乘 $W_O$ 回到残差要求的维度 |

**算一行**　假设第 3 行已缩放的分数是 $(0,\ln 2,0,9)$。遮住最后一项，指数权重变成 $(1,2,1,0)$。若 V 的第一列为 $(2,4,10,100)$，输出的第一维便是 $(2+8+10)/4=5$。

**先看**　[3Blue1Brown 的 Q/K/V 动画](https://www.3blue1brown.com/lessons/attention)。对代码有兴趣再找 [Llama 3 的 Attention.forward](https://github.com/meta-llama/llama3/blob/main/llama/model.py)，只跟踪投影、转置、softmax 和输出。

**自测**　缓存前三个位置，单独处理“手机”。现在每头的打分矩阵是什么形状？为什么通常不缓存旧 Q？

<details><summary>参考答案</summary>

新查询只有一行，能读含自己的四个位置，所以是 $1\times4$。旧查询已经完成旧行的输出。未来的新行需要旧 K 来打分、旧 V 来取值。这个推理依赖因果性和前缀不变。

</details>

<a name="l03" id="l03"></a>
## 03　位置是写进输入，还是写进匹配关系？

**先看**　[中文 RoPE 交互图](https://kailihuang.com/blog/2026/rope-visualized/zh/)，拖动两个点，先保持间距，再只动一个点。再读 [RoFormer](https://arxiv.org/abs/2104.09864) 中旋转后的内积。每对通道看成一张平面，$R_i$ 是对应位置的旋转，$q,k$ 是旋转前的向量。

$$
(R_iq)^\top(R_jk)=q^\top R_{j-i}k
$$

| 做法 | 位置从哪里进入 | 复习时只抓一点 |
| :-- | :-- | :-- |
| 绝对位置向量 | 输入处叠加 | 同一个词放到另一位置，输入表示能变化 |
| RoPE | 常见做法旋转 Q、K 的部分或全部通道 | 旋转造成的相对角随距离变。每组通道频率可不同 |
| [ALiBi](https://arxiv.org/abs/2108.12409) 或学习式相对偏置 | 改注意力分数 | 看距离怎样改变候选的相对偏好 |
| [YaRN](https://arxiv.org/abs/2309.00071) 等长上下文方法 | 改频率或缩放等 | 配置允许 1M、检索准确、机器装得下要分别验证 |

**自测**　把位置 2 和 5 同时挪到 12 和 15，旋转前向量不变，旋转频率固定。哪一项不变？能直接把整段旧 KV 移到任意前缀后吗？

<details><summary>参考答案</summary>

差值都为 3，这一对的纯 RoPE 内积不变。插入新前缀会改变可见内容与上游隐藏表示，缓存中还可能有按旧位置旋转过的 K。不能据此直接搬用整段旧 KV。

</details>

<a name="l04" id="l04"></a>
## 04　注意力结束以后，FFN 在干什么？

读 [Llama 3 的 TransformerBlock 与 FeedForward](https://github.com/meta-llama/llama3/blob/main/llama/model.py)。用 $N$ 表示归一化，$A$ 表示跨位置混合，$F$ 表示逐位置变换。现代常见的 Pre-Norm 写法如下。

$$
U=X+A(N_1(X)),\qquad Y=U+F(N_2(U))
$$

- [RMSNorm](https://arxiv.org/abs/1910.07467) 对每个位置的特征算均方根并缩放。对比 LayerNorm，留意是否减均值。原始 Transformer 图 1 的归一化次序和上式不同。
- SwiGLU 的两条投影一路经过 SiLU，再逐元素相乘，最后投回原宽。设中间宽 24，两个 $4\times24$ 相乘后仍是 $4\times24$。
- 残差让本层只需贡献一份更新量。后面把 $F$ 改成专家，把加法改成跨层混合，就能看出各自影响。

**自测**　把四行独立打乱，只通过普通 FFN，再恢复顺序，结果会变吗？换成带因果 mask 的注意力呢？

<details><summary>参考答案</summary>

同一套逐行 FFN 在确定性计算下保持结果。打乱顺序且仍按新顺序施加因果 mask，会改变可见的前缀，注意力通常改变。这个实验把跨位置混合和通道变换分开了。

</details>

**过关**　盖住公式，画出两条残差、四个投影、三角 mask 和下一步要保留的对象。画得出就进入 [05–11 历史的存、写与读](02-sequence.md)。
