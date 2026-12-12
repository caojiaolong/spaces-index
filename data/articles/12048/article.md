# Any\-Gram：迈向任意阶的统计语言模型

> 作者：苏剑林 · 科学空间 · 2026-12-12
>
> 原文：<https://spaces.ac.cn/archives/12048>
>
> 原文许可：[CC BY-NC-ND 2.5 CN（署名-非商业性使用-禁止演绎）](https://creativecommons.org/licenses/by-nc-nd/2.5/cn/)。
>
> 本文件由 spaces-index 非官方、非商业项目进行必要的 HTML → Markdown 格式转换；正文未做摘要、润色、翻译或重组。项目不代表作者，也不表示作者为项目背书。
>
> 署名及附加许可说明不代表已获得作者额外授权。第三方素材权利依其原有声明。
>
> 原站转载与引用说明：[科学空间 FAQ](https://spaces.ac.cn/archives/6508#%E6%96%87%E7%AB%A0%E5%A6%82%E4%BD%95%E8%BD%AC%E8%BD%BD/%E5%BC%95%E7%94%A8)

---

这篇文章分享一下这几天捣鼓出来的一个小工具——[any\-gram](<https://github.com/bojone/any-gram>)。顾名思义，这是用来训练任意阶统计语言模型的工具：只需训练一次，就能随时当作$1$\-gram、$6$\-gram乃至 $\infty$\-gram模型来使用

## 项目背景

大家都知道笔者，这段时间在更新BytePiece，目前已经开发到了[0\.9\.3](<https://github.com/bojone/bytepiece/releases/tag/v0.9.3>)版。作为一个Tokenizer库，不管从压缩率还是BPB（Bits Per Byte）看，BytePiece都已经相当有竞争力。

然而，压缩率高或者BPB低，都不代表它跟LLM结合后的端到端效果好。这是因为BytePiece所优化的BPB，是它作为一个uni\-gram模型的BPB，而LLM，本质上是一个高阶语言模型，它优化的是带上下文的条件概率对应的BPB，两者的优化目标并不一致。

这时候笔者想到，经典的统计语言模型同样携带了一些高阶信息，或许它可以作为Tokenizer端到端效果的快捷探针，甚至用来据此进一步改进Tokenizer。然而，笔者发现统计语言模型并没有现成的趁手工具，所以只好让Kimi自己写了一个，这便是any\-gram。

大家可能觉得：都2026年了，统计语言模型都已经相当成熟甚至过时了，何必自己再造轮子？然而，经过笔者的调研，发现实际情况还真不是大家想象中的那样。

## 主流现状

一方面，统计语言模型在特定的场景下依然有用武之地，并且这些年还有人推陈出新，推出了诸如[infini\-gram](<https://papers.cool/arxiv/2401.17377>)的新玩意。另一方面，统计语言模型理论上确实很成熟，但那只是有限阶的$n$\-gram模型，并且有一定的时代局限性。

在$n$\-gram模型流行的年代，硬件条件有限，再加上当时的词表很大，所以一般$n$不会很大，即便经典的[KenLM](<https://github.com/kpu/kenlm>)，默认支持的最大阶也不过$n=6$，更大的$n$需要自己重新编译。因此，统计语言模型中最关键的平滑算法，其实是有点偏向于小$n$的。

但现在我们的普遍认知是，高阶信息还是很关键的，所以还是会想将$n$推到更大。但上述缺陷意味着，即便我们硬训一个$100$\-gram的模型，可能最终效果还不如$10$\-gram。

至于[infini\-gram](<https://papers.cool/arxiv/2401.17377>)，名字看上去是$n\to\infty$的$n$\-gram模型，但实际上并不是，它更多像是一个检索库，少了语言模型最关键的一环——平滑，也就是说，对于语料中没出现过的组合，它会直接给出零概率，这对于语言模型尤其是算BPB指标来说是不可行的。

## 设计理念

所以，笔者决定要自己写一个真正意义上的$\infty$\-gram模型。在设计之初，笔者就定下了两个“极致”理念。

首先，是数学上的极致。统计语言模型的算法核心是平滑，当前的标准算法是Modified Kneser\-Ney（MKN），但它直接推到$n\to\infty$并不理想。为此，我们提出了改进版的Shrinkage\-MKN（sMKN），它通过全局共享先验对各阶折扣做经验贝叶斯收缩，使所有$n$可以共用同一个平滑算法，且效果呈现随着$n$增大而变好的趋势。

其次，是性能上的极致。通过设计精妙的数据结构，将训练耗时、峰值内存和存盘体积都推到了极致，当前训练1G的语料（100k词表），大概只需要10秒不到，内存峰值大概7G，存盘体积大概3G，这些数字大概随着语料大小线性增加。就训练速度而言，大概是KenLM的100倍，是infini\-gram的30倍。

any\-gram单次训练，就可以同时作为任意阶的语言模型使用，是真正的any\-order。当然，目前any\-gram只是一个面向数十到数百G语料的实验工具（主要取决于内存），还不是面向TB级数据的生产工具。KenLM、infini\-gram则已经考虑了边训边存等生产需求，所以它们在中小语料上的训练效率反而偏低。

当然，如果将来有需要，any\-gram也是可以往这个方向走的，但目前还是以实验效率为主。关于算法和实现的更多细节，可以参考[Algorithm](<https://github.com/bojone/any-gram/blob/main/docs/algorithm.md>)和[Implementation](<https://github.com/bojone/any-gram/blob/main/docs/implementation.md>)。

## 实验数据

下面给出同一份900MB语料上的实测对比，Tokenizer为BytePiece训练出来的100k词表的uni\-gram模型。

首先是训练开销与推理吞吐：
$$\begin{array}{l|ccccc}
\hline
\text{引擎与阶数} & \begin{gathered}\text{训练+保存} \\ \text{(s)}\downarrow\end{gathered} & \begin{gathered}\text{峰值内存} \\ \text{(GB)}\downarrow\end{gathered} & \begin{gathered}\text{模型体积} \\
\text{(MB)}\downarrow\end{gathered} & \begin{gathered}\text{单线程打分} \\ \text{(MB/s)}\uparrow\end{gathered} & \begin{gathered}\text{32线程打分} \\ \text{(MB/s)}\uparrow\end{gathered} \\
\hline
\text{KenLM-6 (probing)} & 596.2 & 11.69 & 11689 & 14.9 & 41.1 \\
\text{KenLM-6 (trie-q8)} & 846.4 & 8.60 & 2362 & 7.0 & 60.5 \\
\text{infini-gram (SA 索引)} & 212.9 & 6.68 & 2003 & - & - \\
\hline
\text{any-gram } (n=6) & \mathbf{7.2} & 6.69 & 2815 & \mathbf{18.1} & \mathbf{303.5} \\
\text{any-gram } (n=\infty) & \mathbf{7.2} & 6.69 & 2815 & 16.9 & 272.9 \\
\hline
\end{array}$$

接下来是测试集的BPB对比：
$$\begin{array}{l|ccccccccc}
\hline
& \text{BPB-1} & \text{BPB-2} & \text{BPB-3} & \text{BPB-4} & \text{BPB-5} & \text{BPB-6} & \text{BPB-8} & \text{BPB-12} & \text{BPB-}\infty \\
\hline
\text{any-gram} & 2.6608 & 2.0211 & 1.8051 & 1.7405 & 1.7268 & 1.7238 & 1.7212 & 1.7181 & \mathbf{1.7110} \\
\text{KenLM} & - & - & 1.8044 & - & - & 1.7237 & - & - & - \\
\hline
\end{array}$$

any\-gram有多阶BPB的数字，是因为它一次训练就可以测任意阶BPB；而KenLM每换一阶就需要重新训练，这里笔者只训练了3、6两阶。从BPB\-3和BPB\-6来看，两者的结果是基本能对上的，说明sMKN能保持低阶语言模型的性能。从BPB\-2到BPB\-∞的下降趋势来看，sMKN确实有效地整合了高阶信号。

更多的对比和评测数字，可以参考[Benchmarks](<https://github.com/bojone/any-gram/blob/main/docs/benchmarks.md>)和[Distinction](<https://github.com/bojone/any-gram/blob/main/docs/distinction.md>)。

## 文章小结

本文简单介绍了笔者新折腾出来的any\-gram，一个高性能的任意阶（直至无穷）统计语言模型库。它使用了推广的sMKN平滑算法，让模型效果随阶数增大而稳步提升；同时凭借紧凑高效的数据结构，实现了快速训练，且一次训练即可按任意阶评测。
