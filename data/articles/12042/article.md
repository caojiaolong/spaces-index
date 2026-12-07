# 最优截断阈值的Scaling Law

> 作者：苏剑林 · 科学空间 · 2026-12-07
>
> 原文：<https://spaces.ac.cn/archives/12042>
>
> 原文许可：[CC BY-NC-ND 2.5 CN（署名-非商业性使用-禁止演绎）](https://creativecommons.org/licenses/by-nc-nd/2.5/cn/)。
>
> 本文件由 spaces-index 非官方、非商业项目进行必要的 HTML → Markdown 格式转换；正文未做摘要、润色、翻译或重组。项目不代表作者，也不表示作者为项目背书。
>
> 署名及附加许可说明不代表已获得作者额外授权。第三方素材权利依其原有声明。
>
> 原站转载与引用说明：[科学空间 FAQ](https://spaces.ac.cn/archives/6508#%E6%96%87%E7%AB%A0%E5%A6%82%E4%BD%95%E8%BD%AC%E8%BD%BD/%E5%BC%95%E7%94%A8)

---

这篇文章很短，信息量不多，但笔者觉得挺好玩的，所以还是跟大家分享一下。

在BytePiece的训练中，有一个比较关键的超参数min\_count，它是$n$\-gram语言模型在计数时的截断阈值，低于这个阈值的我们认为是纯噪声，弃之不用。当然不止BytePiece了，很多统计计数场景都有这么一个阈值。本文想要讨论的问题是，这个阈值该怎么选取。

按照如今LLM的炼丹经验，调参的最佳方式，就是找出相应的Scaling Law，这里我们就借鉴LLM的经验，联合理论和实验来估计截断阈值的渐近规律。

## 有效语料

设语料总字节数为$N$，BytePiece的训练，是先统计一个$n$\-gram语言模型，其中计数会经过阈值$m$截断，接着用这个截断后的语言模型去对语料做预切分，最后送入剪枝环节，得到一个目标大小为$K$的词汇表。

阈值$m$的最直接效果，就是留下来$n$\-gram数（记为$D$）变少了。另一方面，在同样的阈值下，$N$越大留下来的$n$\-gram显然也越多，我们假设它服从幂律，即
\begin{equation}D \propto N^a m^{-b} \label{eq:assump-1}\end{equation}
从实验结果来看，$b$的值比较稳定，大概就是$b=1$左右，这也可以从“$n$\-gram服从幂次为1的[Zipf分布](<https://en.wikipedia.org/wiki/Zipf%27s_law>)”推出，所以不管是理论还是实践，看上去都很一致与合理。

至于$a$，在不同的$m,n$之下，拟合的结果不如$b$稳定，并且多数情况下都比$1/2$大，但由于我们最终的目标是最佳阈值$m^*$，它的甜点区间很大，所以我们还是取比较简单的$a=1/2$。

事实上，假设$\eqref{eq:assump-1}$只是一个中间步骤，我们也可以完全不管它的物理含义，只要把它想象中某种截断过后的有效语料大小就行了。

## 有效词表

接着，我们参考[Heaps定律](<https://en.wikipedia.org/wiki/Heaps%27s_law>)，假设有效词表大小也服从幂律，即
\begin{equation}K \propto D^c \propto N^{ac} m^{-bc} \label{eq:assump-2}\end{equation}
我们的任务，是从给定$N,K$，反解出$m$来，结果是
\begin{equation}m \propto N^{a/b}K^{-1/bc}\end{equation}
经过一系列实验，我们发现$\sqrt{N/K}$是一个比较好用的经验阈值，这相当于在上一节$a=1/2,b=1$的基础上，让$c=2$，这证实了上述推导的有效性。

等等，$c=2$意味着$K \propto D^2$，但Heaps定律中应该是$0 < c < 1$才对？非也。这里的$D$是留下来的不同$n$\-gram数，在预分词过程中，它们还会组合成$n+1,n+2,\cdots$长度的候选词，供剪枝阶段使用，组合数会超线性增加，所以$K$关于$D$是超线性增长反而更科学。

同样还是式$\eqref{eq:assump-2}$，代入$a=1/2,b=1,c=2$，我们有$K\propto N m^{-2}$，它关于总字节数$N$是线性的，并且考虑到$m$的作用，整体更多是次线性的，这样看就符合Heaps定律了。

## 文章小结

这篇文章从两个简单的理论假设出发，推导了BytePiece中的min\_count参数的Scaling Law，并实验验证了结果的有效性。这也为Scaling Law的普适性提供了一个新例子，表明Scaling Law并非是LLM专属的内容。

（注：本文的结果已经内置在 [BytePiece 0\.9\.2](<https://github.com/bojone/bytepiece/releases/tag/v0.9.2>) 中，设置<code>min_count='auto'</code>即可开启，并已作为默认参数。）
