# 模型架构学习

**拿到一个新模型，能画出它怎样处理一个 token，推算它需要保存什么，解释代价落在哪台机器上。**

[新 ChatGPT 项目说明](PROJECT.md) · [概念地图](maps/axes.md) · [八家演进与图源](maps/evolution.md) · [直接开始第 01 讲](guide/01-basics.md)

资料核查于 **2026-12-14**。主线覆盖 2025–2026，侧重最近一年。早期工作用来解释今天还在用的设计。各版本按公开材料单独判断，技术披露、可下载权重和引擎支持分别核对。

## 先看两代模型改了哪里

![八个具体模型逐层对照。Qwen 和 Kimi 各自保留递归层，把一部分全局读取换成索引选取。MiniMax 和 MiMo 采用另外的组合。](maps/layers.svg)

**横着读一行，再上下比较。** 先看 Qwen 的两行。青色层把过去写进状态，位置没变。每四层的最后一层从深蓝变成橙色，原来读全历史，现在先挑块。再看 Kimi，也能找到类似的替换。最后看 MiniMax，整行橙色仍然需要保存候选历史。

这就引出整套课最重要的三个问题。**过去留了多少？这次读了多少？为决定读哪里还得做多少工作？** [看图例、原始配置和不适用的推断](maps/evolution.md)

## 怎么学

先用 [概念地图](maps/axes.md) 区分整网、层、状态和实现。每次只学一节。每节先读指定的小段，自己画一遍或算一个数，再打开参考答案。有余力再沿旁支回溯。同一机制在下一家再次出现时，只学差异。

| 顺序 | 本轮要能回答 | 回到哪个模型验证 |
| :-- | :-- | :-- |
| [01–04 恢复基础](guide/01-basics.md) | 新增一个词，哪些表示要重算？Q、K、V 怎么乘？位置与残差加在哪？ | BERT、GPT、Llama 3 |
| [05–07 历史怎样存](guide/02-sequence.md#l05) | 减 KV 头、压通道、只保留窗口，分别改变了哪一维？ | DeepSeek-V2、MiMo |
| [08–09 历史怎样写进状态](guide/02-sequence.md#l08) | Mamba、线性注意力、GDN、KDA 有何共性？写错关联后怎样改？ | Qwen3-Next、Kimi Linear |
| [10–11 历史怎样选读](guide/02-sequence.md#l10) | 同样 2,048 个位置，为什么访存不同？谁生成全局 KV？ | DeepSeek、MiniMax M4、Qwen4、Kimi K3.1 |
| [12–14 参数和层怎样连接](guide/03-network.md#l12) | 选专家、混合残差、查词表分别访问什么？ | DeepSeekMoE、mHC、AttnRes、Engram |
| [15–18 整网和训练](guide/03-network.md#l15) | 图像如何进入语言主干？层能否重跑？一次能预测几个词？如何从旧基座改造？ | Gemma、Inkling、GLM-5.4、DSpark |
| [19–22 从配置推到机器](guide/04-systems.md) | 先耗尽哪个池？跨卡搬什么？何时值得换拓扑或引入 SSD？ | SGLang 案例和两道综合题 |

**第一轮只开这几份外部材料就够了。** 章节里的其他链接按需查证，不必逐篇读完。

1. [注意力动画](https://www.3blue1brown.com/lessons/attention) 先看投影与加权，再拖动 [RoPE 中文图](https://kailihuang.com/blog/2026/rope-visualized/zh/)。
2. [MLA 中文图解](https://syt-nju.github.io/files/visual-reading/deepseek-v2-mla/) 看存储宽度，[GDN 中文手算](https://github.com/superAngGao/GDN-files/blob/main/gated_deltanet_algorithm_note_zh.md) 看状态改写。如果还不直观，先看 [同一个键的三种写法](maps/state.svg)。
3. [GLM-5 报告表 4、5](https://arxiv.org/html/2602.15763v1) 看层序，[GLM-5.4 中文原文](https://www.zhipuai.cn/zh/research/164) 看跨轮复用。
4. [SGLang 混合模型内存示例](https://docs.sglang.io/docs/advanced_features/hybrid_model_memory) 找 429 个槽，[Kimi K3.1 图 4、5](https://www.sglang.io/blog/kimi-k3.1-pro-day0-support) 找跨卡通信。

**时间紧的第一轮**　读概念地图 → 01、02 → 05、07 → 08、09 → 10、11 → 16 → 19。先把新旧模型放回同一张图，第二轮再补齐其他章节。

**按问题回查**　[为什么找不到第六种颜色](maps/axes.md) · [同厂不同后缀](maps/evolution.md) · [GLM 怎么训练](guide/03-network.md#l18) · [递归状态能否命中前缀](guide/04-systems.md#l19) · [组网选择](guide/04-systems.md#l20) · [首次读新模型的记录模板](guide/04-systems.md#l22)

## 交给新的 ChatGPT 项目

项目名用 **模型架构学习**。把 [PROJECT.md](PROJECT.md) 里的项目指令复制进去，按其中的第一条消息开课。每节结束带走一条短进度记录。这个库独立可读，不依赖过去的对话。

本专题止于能从结构推导硬件约束和可验证的性能假设。调度策略、启动参数、线上压测与排障留给 [推理引擎学习](https://github.com/aiyinyuedejustin/llm-inference-learning)。

<details>
<summary>以后出现新模型，怎样维护这张图？</summary>

1. 先锁定具体型号、变体、日期和权重版本。查模型卡、配置和前向实现，分别记录训练结论和部署证据。
2. 只增补有结构变化的节点。若沿用同一基座，只注记后训练变化。对同名 Flash、Base、Vision 单独查证。
3. 给每项改动补一个可画的张量变化、一个反例和一条可查的实际约束。链接尽量指到原表、配置键或函数。
4. 主分支的链接会变。若新配置打破本页的计数，记下所用 revision 再重画。不要用某次压测替代结构结论。

</details>
