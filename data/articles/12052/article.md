# BytePiece 1\.0\.0：通往高阶分词之路

> 作者：苏剑林 · 科学空间 · 2026-12-17
>
> 原文：<https://spaces.ac.cn/archives/12052>
>
> 原文许可：[CC BY-NC-ND 2.5 CN（署名-非商业性使用-禁止演绎）](https://creativecommons.org/licenses/by-nc-nd/2.5/cn/)。
>
> 本文件由 spaces-index 非官方、非商业项目进行必要的 HTML → Markdown 格式转换；正文未做摘要、润色、翻译或重组。项目不代表作者，也不表示作者为项目背书。
>
> 署名及附加许可说明不代表已获得作者额外授权。第三方素材权利依其原有声明。
>
> 原站转载与引用说明：[科学空间 FAQ](https://spaces.ac.cn/archives/6508#%E6%96%87%E7%AB%A0%E5%A6%82%E4%BD%95%E8%BD%AC%E8%BD%BD/%E5%BC%95%E7%94%A8)

---

这篇文章主要分享一个进展：BytePiece正式来到1\.0\.0版，完成一个大版本号的跨越。之所以直接从0\.9\.4跳转到1\.0\.0，是因为在这一版中，我们首次引入了高阶的训练算法——笔者认为这算得上是一个里程碑式的变化，所以值得开启一个新的大版本。

> <strong>Github：[https://github\.com/bojone/bytepiece](<https://github.com/bojone/bytepiece>)</strong>

## 开发背景

BytePiece是一个以最小化BPB（Bits Per Byte）为目标的Unigram Tokenizer。然而，BPB越小，并不意味着跟LLM结合的端到端效果好。类似地，BPE模型以最大化压缩率为目标，但压缩率越大，也不意味着端到端效果好。

那么，Tokenizer该优化什么目标呢？LLM在跨Tokenizer比较时，常用的指标也是BPB，只不过每一步换成条件概率，我们不妨称为“LLM\-BPB”。进一步地，笔者联想到：LLM本质上也是一个高阶语言模型，那经典的$n$\-gram统计语言模型能否作为端到端效果的快速探针呢？

具体来说，我们用Tokenizer对训练集分词，然后训一个$n$\-gram模型，用这个模型去对测试集算带条件概率的BPB，我们称之为“BPB\-$n$”，原本的BPB即“BPB\-1”。实测发现，当$n\geq 6$时，BPB\-$n$跟LLM\-BPB基本上是正相关了，而原本的BPB\-$1$，则很多时候反而呈现负相关性。

既然如此，我们为什么不干脆让Tokenizer直接最小化BPB\-$n$呢？这便是最原始的思路来源。

## 化繁为简

优化BPB\-$n$的想法是很直接的，但从哪里入手，却不是很显然的事情。其中一个很重要的原因，是旧版BytePiece的训练流程太复杂了。

旧版BytePiece的训练有三个阶段：BNLM预分词、粗剪枝、精剪枝；如果开启边界校准，那还要在校准BNLM后再跑一遍这三步；后来还加入了双向BNLM等。总之组合和选择很多，让人不好下手。这套设计有一些历史背景：一开始的训练函数是纯Python写的，需要用BNLM预分词将语料快速切碎，加速后续处理。

但Kimi参与进来用C\+\+重写后，很多原本性能瓶颈不再存在，所以整个训练框架都可以重新思考了。在0\.9\.4版本中，我们将一切都推倒重来：沿用BPE的贪心合并思想，以[《最小熵原理（二）：“当机立断”之词库构建》](<https://spaces.ac.cn/archives/5476>)的最小熵为目标，自下而上地按几何级数递归生成有一定余量的词表（Grow），然后进行剪枝（Prune）。

这样一来，训练流程简化成Grow和Prune两步，并且实测发现压缩率和BPB都比旧版要好！进一步优化代码后，我们还发现，不管是训练时间、内存峰值，都可以做得比原来好，可谓是全面碾压。于是我们将这个提交成了[0\.9\.4版](<https://github.com/bojone/bytepiece/releases/tag/v0.9.4>)。

## 高阶剪枝

既然现在训练简化成了两步，那么往哪儿改就比较清晰了。0\.9\.4的两步分别是这样的：

> 1、Grow阶段：遍历分词结果的每一对token，评估合并后的一阶熵变化，选择最有利于最小熵的那一对合并（为了效率，实际采用按几何级数的批量并行合并）；
> 
> 
> 
> 2、Prune阶段：Grow阶段我们会增长到指定目标的1\.5倍词表大小以上，然后剪枝，依然是评估删除后的一阶熵变化，选择对最小熵最有利的那个Token进行删除。

很显然，Grow和Prune其实都是以“一阶熵变化量”为指标的贪心算法，那么推广到高阶也就很简单了，将评价指标换成“高阶熵变化量”就行了。经过进一步推导，我们发现高阶熵变化量可以通过微扰近似，在[Any\-Gram](<https://spaces.ac.cn/archives/12048>)中高效计算，所以效率上是可行的。

进一步地，我们发现Grow阶段引入高阶熵，对最终BPB\-$n$的影响并不大，所以为了进一步控制训练成本，最后选择只在Prune阶段引入高阶熵。

## 语言模型

为了引入高阶信息，我们需要一个高效的统计语言模型库，最好可以实现从$1$到任意阶（直至$\infty$）的语言模型训练，这便是上周推出的[Any\-Gram](<https://spaces.ac.cn/archives/12048>)，它是 BytePiece 1\.0\.0 的重要基础。

Any\-Gram能够以统一的数学形式实现任意阶的统计语言模型，做到了真正意义上的Inf\-Gram，这些我们在[《Any\-Gram：迈向任意阶的统计语言模型》](<https://spaces.ac.cn/archives/12048>)已经介绍过了，不再重复，这里主要简单介绍一下 Any\-Gram 为配合 BytePiece 1\.0\.0 的开发引入的两个关键能力。

第一个是留一测试。我们的目标是最小化训练集的BPB\-$n$，而这又需要用训练集训一个$n$\-gram模型，当$n$较大时，$n$\-gram模型实际上差不多把训练集背下来了，此时训练集的BPB\-$n$必然非常接近于0，没有区分度。所以在计算BPB\-$n$之前，必须把当前样本从模型中“剔除”出去，而Any\-Gram的底层结构正好可以轻松做到这一点！

第二个是删词微扰。“高阶熵变化量”的朴素计算方式是，先用当前词表分词，然后训一个$n$\-gram模型计算BPB\-$n$；然后删除这个词后，重新分词、重新训一个$n$\-gram模型，计算两次的BPB\-$n$之差。但这样代价太高，我们可以利用一阶近似的思想，得出一个不用重训的显式公式，并且在Any\-Gram中可以高效实现它！

## 约束优化

将训练目标从原本的BPB\-$1$，改为高阶的BPB\-$n$（$n\geq 6$）后，会表现出一些截然不同的特性。

首先，BPB\-$1$越小，BPB\-$n$并不一定越小，甚至超过某个Vocab Size后，就呈现负相关了。这个现象的一个直接结果是：即便我们放开Vocab Size的约束，让它自由优化BPB\-$n$，依然会存在一个有限的最优Vocab Size。相反，BPB\-$1$则通常呈现出Vocab Size越大，BPB\-$1$越小的趋势。

另一方面，这也就意味着，如果无约束地优化BPB\-$n$，所得Tokenizer的压缩率可能无法满足我们期望。由于压缩率反比于训练的Token数，也即反比于计算量，所以我们很多时候还是希望约束一下压缩率。这样一来，Tokenizer的训练，可以抽象地写成约束优化问题
\begin{equation}\min_V \text{BPB-}n(V)\qquad\text{s.t.}\qquad |V|\leq K,\quad B/\text{tok}(V)\geq C\end{equation}
其中$V$是词表，$\text{BPB-}n(V)$是训练集在该词表下的BPB\-$n$（必须留一），$|V|$是词表大小，$K$是事先指定的词表大小上限，$B$是训练集的字节数，$\text{tok}(V)$是训练集的Token数，$C$是指定的压缩率下限。

## 实验结果

在900MB开源中英代码混合训练集与900MB独立测试集上，对比词表上限$|V|\leq 64\text{k}$时各模型的表现（由Any\-Gram统一评测）：
$$\begin{array}{l|ccccc}
\hline
\text{模型与配置} & \begin{gathered}\text{实际词表} \\ |V|\end{gathered} & \begin{gathered}\text{测试压缩率} \\ \text{(B/Tok)}\uparrow\end{gathered} & \text{BPB-}1\downarrow & \text{BPB-}6\downarrow & \text{BPB-}\infty\downarrow \\
\hline
\text{BytePiece 1.0.0 } (n=1) & 64.0\text{k} & \mathbf{4.985} & \mathbf{2.7346} & 1.7203 & 1.7074 \\
\text{BytePiece 1.0.0 } (n=6) & 38.8\text{k} & 3.712 & 3.0746 & \mathbf{1.6423} & 1.6217 \\
\text{BytePiece 1.0.0 } (n=\infty) & 29.2\text{k} & 3.170 & 3.2998 & 1.6505 & \mathbf{1.6082} \\
\text{BytePiece 1.0.0 } (n=\infty,\; C=4.0) & 45.0\text{k} & 3.875 & 2.9966 & 1.6464 & 1.6235 \\
\hline
\text{SP-Unigram (默认)} & 64.0\text{k} & 3.291 & 3.1172 & 1.7140 & 1.6522 \\
\text{SP-Unigram (压缩调优)} & 64.0\text{k} & 4.514 & 2.8900 & 1.6982 & 1.6817 \\
\text{SP-BPE-Raw (默认)} & 64.0\text{k} & 4.184 & 3.0716 & 1.7072 & 1.6828 \\
\text{SP-BPE-Raw (压缩调优)} & 64.0\text{k} & 4.967 & 2.8712 & 1.7332 & 1.7204 \\
\text{HF BPE (GPT-2正则)} & 64.0\text{k} & 3.939 & 3.0745 & 1.6774 & 1.6503 \\
\text{HF Unigram (GPT-2正则)} & 64.0\text{k} & 3.084 & 3.3809 & 1.6991 & 1.6435 \\
\text{tiktoken o200k_base} & 200.0\text{k} & 3.773 & 3.2654 & 1.6803 & 1.6565 \\
\hline
\end{array}$$

可以看到，一阶与高阶指标确实存在明显倒置；带正则预切分的HF，虽然压缩率不如SP，但BPB\-$6/\infty$都更优；而BytePiece 1\.0\.0在零人工正则的前提下，$n=6$与$n=\infty$分别取得最低BPB\-$6$与BPB\-$\infty$，同时实现了自适应词表大小效果。

另一边，我们可以看固定压缩率下限$C$、放开词表上限$K$的结果：
$$\begin{array}{l|cccccc}
\hline
\text{配置} & \begin{gathered}\text{耗时} \\ \text{(s)}\downarrow\end{gathered} & \begin{gathered}\text{实际词表} \\ |V|\end{gathered} & \begin{gathered}\text{训练 / 测试} \\ \text{B/Tok}\end{gathered} & \text{BPB-}1\downarrow & \text{BPB-}6\downarrow & \text{BPB-}\infty\downarrow \\
\hline
n=1,\; C=4.0 & \mathbf{66.5} & 920.9\text{k} & 7.964 / \mathbf{7.116} & \mathbf{2.3133} & 1.8432 & 1.8348 \\
n=\infty,\; C=4.0 & 100.1 & \mathbf{35.5\text{k}} & 4.048 / 3.878 & 3.0157 & \mathbf{1.6472} & \mathbf{1.6257} \\
n=\infty,\; C=4.4 & 94.4 & 69.4\text{k} & 4.453 / 4.217 & 2.8771 & 1.6530 & 1.6348 \\
\hline
\end{array}$$

一阶与高阶的目标分歧显然易见：$n=1$为了压低BPB\-$1$膨胀到$920.9\text{k}$词，$n=\infty$则自动收敛至$35.5\text{k}$词，并精准贴合压缩率下限$C=4.0$。更多实验数据可参考[Benchmarks](<https://github.com/bojone/bytepiece/blob/main/docs/benchmarks.md>)。

## 文章小结

本文介绍了BytePiece 1\.0\.0，它在0\.9\.4版的Grow\-and\-Prune架构的基础上，借助Any\-Gram的留一测试与删词微扰，将Tokenizer的训练目标从一阶BPB推广到了任意阶BPB，并支持词表与压缩率双重约束。
