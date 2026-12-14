[首页](../README.md) · [概念地图](axes.md) · [课程](../guide/01-basics.md)

# 演进地图｜同一时期，各家在哪里分叉

**读法**　先沿时间比较各家在解决什么问题，再跟同一家读两代。型号之间的箭头只表示阅读顺序。有些是平行产品，有些才是从旧权重继续训练。除另注外，年份按公开论文、模型卡或技术披露归组。

## 第一遍，先认共同问题

| 时段 | 值得记住的变化 | 用谁对照 |
| :-- | :-- | :-- |
| 2017–2020 | 自注意力统一了一层的写法，任务却要求不同可见性。双向编码、因果生成和源到目标三种结构并存 | [Transformer 图 1](https://arxiv.org/abs/1706.03762)、[BERT 图 1](https://arxiv.org/abs/1810.04805)、[GPT-2 图解](https://jalammar.github.io/illustrated-gpt2/)、[T5](https://arxiv.org/abs/1910.10683) |
| 2019–2023 | 有人减少 KV 头，有人限制连接，有人把历史写入状态。三条线从很早就并行发展 | [MQA](https://arxiv.org/abs/1911.02150)、[GQA](https://arxiv.org/abs/2305.13245)、[Mistral 7B](https://arxiv.org/abs/2310.06825)、[线性注意力](https://arxiv.org/abs/2006.16236)、[Mamba](https://arxiv.org/abs/2312.00752) |
| 2024 | 用普通块作参照，把存储宽度、专家选择、状态计算、跨层 KV 复用拆开看 | [Llama 3 源码](https://github.com/meta-llama/llama3/blob/main/llama/model.py)、[DeepSeek-V2](https://arxiv.org/abs/2405.04434)、[Mamba-2](https://arxiv.org/abs/2405.21060)、[YOCO](https://arxiv.org/abs/2405.05254) |
| 2025 | 多家在 MoE 主干上走向不同长上下文方案。MLA、递归混合、可学习稀疏并行出现 | Kimi K2、MiniMax M1/M2、Qwen3-Next、DeepSeek-V3.2 |
| 2026 上半年 | 一条线改“怎么选历史”，另一条改“层间怎么传”。能在同一模型中同时使用 | GLM-5、DeepSeek-V4、MiniMax M3、Qwen3.6 |
| 2026 下半年 | 一些家族把少量全局层换成选择层。另一些重做跨层复用、循环深度或存储路径 | Kimi K3.1 Pro、Qwen4、GLM-5.3-Flash、V4.1 Flash、Inkling 2 Mini、GLM-5.4、M4 |

## 第二遍，跟八条产品线走

### 1 · DeepSeek　每次问“压的是哪一维”

- **2024**　[DeepSeekMoE](https://arxiv.org/abs/2401.06066) 分细专家并引入共享专家。[V2](https://arxiv.org/abs/2405.04434) 的 MLA 把每个位置的 KV 变成较窄的潜向量和位置分量。[V3](https://arxiv.org/abs/2412.19437) 加读负载均衡和多词预测即可。
- **2025**　[V3.2](https://arxiv.org/abs/2512.02556) 的 DSA 用轻量索引挑历史位置，主注意力只细读入选项。先前的表示压缩仍有价值。
- **2026**　[V4 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) 在局部窗口外，用 CSA 与 HCA 聚合较长历史，另改 mHC 残差。[Vision-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp) 观察视觉入口。[V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) 再把主干分成因果编码和解码两段，加入 Engram 与 DSpark。对着 [1017 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/config.json) 找 `kv_source_layer_ids`、`index_source_layer_ids`、`engram_layer_ids`。三者不是同一组层。
- **回读**　06 → 10 → 11 → 13、14、17。只读一家时选这条，之后用 09 补它没有充分覆盖的递归路线。

### 2 · 智谱 GLM　用对照实验看架构怎样改造

- [4.7](https://huggingface.co/zai-org/GLM-4.7/blob/main/config.json) 用分组 KV，[4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash/blob/main/config.json) 可见 MLA 相关低秩字段。先破除“同名小版只缩尺寸”的假设。
- [GLM-5 报告 2.1](https://arxiv.org/html/2602.15763v1) 从 MLA 基座适配 DSA，也报告滑窗与线性混合实验。[5 系列发布记录](https://github.com/zai-org/GLM-5) 追到 5.2 的 IndexShare。对照 [IndexCache 论文](https://arxiv.org/abs/2603.12201) 看为什么邻层可能复用选取结果，具体频率以实现为准。
- [5.3](https://huggingface.co/zai-org/GLM-5.3) 明示沿用 5.2 基座，主要学后训练差异。[5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) 则重排成 KDA + DSA。[5.4 官方中文说明](https://www.zhipuai.cn/zh/research/164) 在已有基座上把 28 层跑两轮，第二轮复用全局 KV 和索引，另建局部窗口。
- **回读**　07、09、10 → 16、18。比较三种改动各自需要什么训练证据。

### 3 · Qwen　固定 3+1 的位置，换掉其中的 1

- [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) 先认 GQA + MoE。[Qwen3-Next](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) 转向 GDN 和门控全注意力混合。对照 [3.5](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) 和 [3.6](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) 的 35B-A3B，注意视觉模块及 3+1 层序。
- 2026 年 8 月的 [3.8 大版](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) 与 [3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 分开读。前者仍列 Gated Attention，后者已经列 Qwen Sparse Attention。
- 12 月 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 保持 30 层 GDN，把另外 10 层换成 QSA。读 [结构分解](https://huggingface.co/blog/qwen4) 再找索引、四路残差和分层嵌入。**有用的陷阱**　配置里的 `full_attention` 只是分支标签，进入该分支还要查索引预算和实现。
- **回读**　09 → 10 → 13、14 → 19。不要把 A3B 当成装机显存。

### 4 · 月之暗面 Kimi　研究模型与主线产品在何处汇合

- [K2](https://huggingface.co/moonshotai/Kimi-K2-Instruct) 先抓 MLA 与 MoE。[Kimi Linear](https://arxiv.org/abs/2510.26692) 单独看 KDA 怎样扩展 GDN。[K2.5](https://huggingface.co/moonshotai/Kimi-K2.5) 引入 MoonViT 路径，[K2.7-Code](https://huggingface.co/moonshotai/Kimi-K2.7-Code) 仍能找到 MLA。论文出现后，产品线并未同时切换。
- 2026 年 7 月 [K3](https://huggingface.co/moonshotai/Kimi-K3) 把 KDA、门控 MLA、AttnRes、LatentMoE 放在一起。11 月 [K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) 换成 KDA + 门控 DSA。69 个递归层和 24 个长程层的数量保持不变。
- **回读**　09、10、13、20。把 [K3 中文系列第一篇](https://marsggbo.github.io/blog/2026/20260902-kimi-k3-kda/) 和 [K3.1 的 DCP 图](https://www.sglang.io/blog/kimi-k3.1-pro-day0-support) 连起来，问换掉 24 层后多出了哪些持久对象。

### 5 · MiniMax　看一次路线回转，再看算法如何改变存储

- 2025 年 [M1](https://arxiv.org/abs/2506.13585) 以 Lightning Attention 与 softmax 混合为切口。[M2 配置](https://huggingface.co/MiniMaxAI/MiniMax-M2/blob/main/config.json) 回到 48 个 Q 头、8 个 KV 头的 GQA。Lightning Attention 与 DeepSeek Lightning Indexer 是两件事。
- 2026 年 [M3](https://huggingface.co/MiniMaxAI/MiniMax-M3) 前三层全注意力，余层 MSA。[M3.1 Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) 的 60 层都用 MSA。查 [MSA 论文](https://arxiv.org/abs/2606.13392) 的索引分支与主分支。
- 12 月 [M4 报告图 3](https://arxiv.org/html/2612.11484v1) → [MSA2 第 3 节](https://arxiv.org/html/2612.07395v1) → [MFlashKV](https://arxiv.org/html/2612.09588v1)。看粒度从 128 变 16、KV 与选块在头间共享、提前两层选块，最后对齐一次 4 KiB 读取。**先学结构，再判断存储方案适用性。**
- **回读**　08 → 10 → 21。M4 即使还没有可用权重，也足以用论文做结构分析。

### 6 · Thinking Machines　把局部计算与循环深度分开

- [初代 Inkling 的实现](https://vllm.ai/blog/2026-07-15-inkling) 看短卷积保留最近输入。[Inkling 2 Small 对比表与图 1–2](https://vllm.ai/blog/2026-11-12-inkling2-small) 看局部/全局 GQA、学习式相对偏置、四处短卷积、Block AttnRes 和视觉入口。
- [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) 用中段重复执行，配合 [模型卡](https://thinkingmachines.ai/model-card/inkling-2-mini/) 数层。发布文章的 Pruning and healing 记录了从 384 个专家剪到 128 个的过程。再用 [12 月的 Mini Base](https://thinkingmachines.ai/news/inkling-2-mini-base/) 分辨剪枝、恢复训练、指令微调处在哪个阶段。别把 Small、Mini、研究用可变轮数变体混用。
- **回读**　03、07、13 → 16。对照 GLM-5.4，回答循环多了一轮，哪个池会增长。

### 7 · 小米 MiMo　给局部窗口找一个干净的对照

从 [MiMo-V2-Flash](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash) 到 [V2.6-Flash-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL)。对照全局层和局部层的头数、键宽、值宽与位置。在后者里，局部层有 8 个 KV 头，全局层有 4 个。**同一个模型内部就不能套一条统一的 KV 公式。** 回读 05、07、19。

### 8 · Google Gemma　视觉编码器也有分叉

[Gemma 3](https://arxiv.org/abs/2503.19786) 看局部与全局混合。[Gemma 4 31B](https://huggingface.co/google/gemma-4-31B) 和 [Gemma 4 12B 开发者说明](https://developers.googleblog.com/gemma-4-12b-the-developer-guide/) 对读。12B 走 encoder-free 多模态路线。它适合检验“加了图像输入就一定多出一台独立编码器”的直觉。回读 15。

## 八个具体型号的逐层证据

![每格一层，只对比读取历史的主操作](layers.svg)

| 图中行 | 配置或模型卡 | 复核方法 |
| :-- | :-- | :-- |
| Qwen3.6 / Qwen4，均为 35B-A3B | [3.6](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/config.json) · [4](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) · [QSA 源码](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/qsa/qsa_indexer.py) | 每 4 层有 3 层线性。第 4 层还要查 `indexer_budget` 和 `indexer_compress_ratio` |
| Kimi K3 / K3.1 Pro | [K3](https://huggingface.co/moonshotai/Kimi-K3/raw/main/config.json) · [3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json) | 看 `full_attn_layers` 和 `dsa_layers`。从 1 开始数，第 4、8、…、92、93 层承担长程读取，末尾连续两层 |
| GLM-5.3-Flash | [配置](https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/config.json) · [层型说明](https://www.lmsys.org/blog/2026-11-01-glm53-h200-pd/) | `kda_layers` 与 `full_attn_layers` 按零基下标还原。11 组 3+1 后还有 1 层 KDA |
| MiniMax M3 / M3.1 Flash | [M3](https://huggingface.co/MiniMaxAI/MiniMax-M3/raw/main/config.json) · [M3.1](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/main/config.json) | 数 `sparse_attention_config.sparse_attention_freq` 中的开关，另查 `sparse_topk_blocks` 与 `sparse_block_size` |
| MiMo-V2.6-Flash-RL | [配置](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/raw/main/config.json) | 按 `hybrid_layer_pattern` 数位置，并查 `sliding_window` 及两组 KV 头，39 个局部，9 个全局 |

图只画语言主干，忽略视觉、MTP 和专家细分。深蓝表示全历史读取，仍可能压缩表示。橙色表示有索引选择，实际短序列可走密集路径。图中 **5/8 含递归层，5/8 含索引层，3/8 同时有两者**。这是刻意选择的比较样本，同一家也有多个型号。只能说明值得优先学习，不能估计市场份额。

**公开性边界**　截至核查日，[M4 官方仓库](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/README.md) 仍提示权重待发布。[GLM-5.4 官方披露](https://www.zhipuai.cn/zh/research/164) 可核对机制，本次未在 [官方权重列表](https://huggingface.co/zai-org/models) 确认对应可下载版本。两者按技术案例纳入，不在上图中猜层序。权重开放也不代表训练数据、完整训练栈或商用授权均已开放。

[回概念地图](axes.md) · [开始 01](../guide/01-basics.md) · [已经会读配置，做综合题](../guide/04-systems.md#l22)
