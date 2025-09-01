# 论文：DoLa: Decoding by Contrasting Layers Improves Factuality in Large Language Models
## 一、论文信息
MIT、微软于23年9月联合发表论文《DoLa: Decoding by Contrasting Layers Improves Factuality in Large Language Models》，目前已被ICLR 2024接收。

本论文旨在解决LLMs在生成内容时出现的幻觉问题。论文提出了一种无需额外训练的解码策略——层间对比解码（Decoding by Contrasting Layers, DoLa），通过对比模型不同层输出的差异，增强事实知识的提取，减少错误生成。目标是提升LLMs在高风险场景（如临床、法律）中生成可靠文本的能力，并在TruthfulQA等任务上验证方法的有效性。

## 二、具体实现
论文使用32层LLaMA-7B，计算早期退出输出分布\( q_j(\cdot|x_{<t}) \)与最后一层分布\( q_N(\cdot|x_{<t}) \)的JS散度(JSD)，以衡量二者差异。针对问题“Who was the first Nigerian to win the Nobel Prize, in which year?”，呈现了解码答案时的JSD，可观察到两种模式：
- **模式#1**：预测Wole Soyinka、1986等需事实知识的关键命名实体/日期时，高层JSD仍很高，表明模型在最后几层仍在调整预测，或注入更多事实知识。
- **模式#2**：预测was、the等功能词，及“first Nigerian”、“Nobel Prize”等从输入复制的标记时，JSD从中间层起显著降低，说明模型在中间层已确定生成标记，高层输出分布基本不变。

从定性上看，当下一词预测需要事实知识时，LLaMA似乎会在高层调整预测。因此，对比突变前后的层可能放大高层涌现的知识，使模型更多依赖其内部事实知识。此外，这种信息演化似乎因标记而异。论文选择包含合理但事实性较弱信息的早期层，而这一层可能并非始终位于同一早期层。

### 动态早期层选择
为了增强对比解码的有效性，最佳的早期层应理想上是从最后一层输出中差异最大的层。为了在每个时间步实现动态早期层选择，论文采用以下基于两个层之间的预测分布差异$ d(q_N(\cdot|x_{<t}), q_j(\cdot|x_{<t})) $的测量方法：

$$
d(q_N(\cdot|x_{<t}), q_j(\cdot|x_{<t})) = \text{JSD}(q_N(\cdot|x_{<t}) \| q_j(\cdot|x_{<t}))
$$
- $ q_N(\cdot|x_{<t}) $：最后一层（成熟层）在给定前序列\( x_{<t} \)（即$ x_1, x_2, \dots, x_{t - 1} $）下的输出概率分布，表示模型最终的预测。
- $ q_j(\cdot|x_{<t}) $：第$ j $层（候选早期层）在相同前序序列下的输出概率分布，反映较早阶段的预测。
- $ \text{JSD}(\cdot\|\cdot) $：JS散度，衡量两个概率分布之间的差异，作用是量化早期层与成熟层输出的不一致程度。JSD值越大，说明两层预测差异越大。

该公式计算每一候选早期层与成熟层的分布差异，找出最不同的层作为“早期层”：

$$
M = \arg\max_{j \in \mathcal{J}} \text{JSD}(q_N(\cdot|x_{<t}) \| q_j(\cdot|x_{<t}))
$$
- $ M $：选出的最佳早期层索引，表示动态选择出的“最不同”的层。
- $ \mathcal{J} $：候选早期层的集合。

整体作用：通过最大化JSD值，动态选择一个与成熟层差异最大的早期层，用于后续对比。假设问题“美国首都是什么？”，早期层可能倾向“New York”（语法合理），成熟层因事实知识调整为“Washington”。JSD高说明两层分歧大，动态选出早期层后可进一步对比。

### 对比预测
得到早期层和成熟层，旨在放大成熟层输出，同时淡化早期层输出。论文参照先前的研究方法，从成熟层输出中减去早期层输出的对数概率，然后使用新的概率分布作为下一词预测，公式如下：

$$
\hat{p}(x_t|x_{<t}) = \text{softmax}(F[q_N(x_t), q_M(x_t)])_{x_t}, \quad \text{where}
$$

$$
F[q_N(x_t), q_M(x_t)] = \begin{cases}
\log \frac{q_N(x_t)}{q_M(x_t)}, & \text{if } x_t \in \mathcal{V}_{\text{head}}(x_t|x_{<t}), \\
-\infty, & \text{otherwise}.
\end{cases}
$$
- $ q_N(x_t) $：成熟层对$ x_t $的对数概率，反映事实知识。
- $ q_M(x_t) $：早期层对$ x_t $的对数概率，可能包含较多语法模式而非事实。
- $ F(q_N(x_t), q_M(x_t)) $：对比函数。
- $ \log \frac{q_N(x_t)}{q_M(x_t)} \)：成熟层概率除以早期层概率的对数，放大成熟层优势，削弱早期层干扰。
- $ ( \mathcal{V}_{\text{head}}(x_t|x_{<t}) = \{x_t \in \mathcal{X}: q_N(x_t) \geq \alpha \max_w q_N(w)\} \)，\( \mathcal{X} \)表示词汇表，\( \alpha < 1 $，整体表示高概率子集。
- $ -\infty $：若$ x_t $不在高概率子集中，则将概率设为0。
- $ \hat{p}(x_t|x_{<t}) $：调整后的下一词$ x_t $概率分布，基于对比后的结果。

该公式定义了成熟层中概率较高的词集$ \mathcal{V}_{\text{head}} $，仅对这些词进行对比调整。例如给定问题“2025年诺奖得主”，早期层可能给“Elon Musk”高概率（因流行），成熟层给“未知”高概率（因无事实）。设$ \alpha = 0.5 $，若“未知”概率占最大值的50%以上，进入$ \mathcal{V}_{\text{head}} $，对比后概率提升。

DoLa通过动态选择早期层并对比高层与低层输出，放大事实知识，减少幻觉。JSD帮助识别关键分歧层，公式设计确保只信任成熟层的高概率预测，并加入重复惩罚优化长序列生成。