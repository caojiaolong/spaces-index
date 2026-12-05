# 从子串到词：无监督分词的边界校准

> 作者：苏剑林 · 科学空间 · 2026-12-04
>
> 原文：<https://spaces.ac.cn/archives/12036>
>
> 原文许可：[CC BY-NC-ND 2.5 CN（署名-非商业性使用-禁止演绎）](https://creativecommons.org/licenses/by-nc-nd/2.5/cn/)。
>
> 本文件由 spaces-index 非官方、非商业项目进行必要的 HTML → Markdown 格式转换；正文未做摘要、润色、翻译或重组。项目不代表作者，也不表示作者为项目背书。
>
> 署名及附加许可说明不代表已获得作者额外授权。第三方素材权利依其原有声明。
>
> 原站转载与引用说明：[科学空间 FAQ](https://spaces.ac.cn/archives/6508#%E6%96%87%E7%AB%A0%E5%A6%82%E4%BD%95%E8%BD%AC%E8%BD%BD/%E5%BC%95%E7%94%A8)

---

大家知道，[BytePiece](<https://spaces.ac.cn/archives/9752>)是笔者自行捣鼓的一个Tokenizer，其创新点之一是用上了笔者所提的训练算法。然而，这个“新”主要是指其他Tokenizer没用过，真要算日子的话，这个算法的提出时间已经是10年前了，它首发自博文[《【中文分词系列】 5\. 基于语言模型的无监督分词 》](<https://spaces.ac.cn/archives/3956>)。

近日，笔者在跟Kimi一起“修缮”BytePiece时，发现当时所提的这个算法其实是不完整的——它混淆了“子串”和“词”——我们应该加上关于词边界的校准项。这篇文章我们就来把缺失部分推导清楚，让算法更加完整。

## 子串非词

假设词$w$由字符串$c_1,\cdots,c_k$组成，在文章[《【中文分词系列】 5\. 基于语言模型的无监督分词 》](<https://spaces.ac.cn/archives/3956>)中，我们使用字级语言模型来估计词$w$的频率：
\begin{equation}P(w) = P(c_1,\cdots,c_k) = P(c_1)\prod_{i=2}^k P(c_i|c_1,\cdots,c_{i-1})\end{equation}
当$i > n$时$P(c_i|c_1,\cdots,c_{i-1})$用$P(c_i|c_{i-n+1},\cdots,c_{i-1})$近似，然后就可以将Unigram分词模型的训练转化为一个字标注问题（简单起见，这里统一将最小单元称为“字”）。转化细节就不展开了，大家直接看原文即可。

然而，仔细思考后，笔者发现这是不对的。根据语言模型的统计策略，$P(w)=P(c_1,\cdots,c_k)$给出的是$c_1,\cdots,c_k$作为“子串”在整个语料中的出现频率，而Unigram分词模型想要的是$w$作为独立词的出现频率，我们不妨记为$P(w|\color{green}{词})$。

举个例子，假设有“北京”和“北京大学”两个词，那么$P(\text{北}\text{京})$会把“北京”单独出现的次数和“北京大学”的次数都算进去，而$P(\text{北京}|\color{green}{词})$则只希望算“北京”单独出现的次数。

利用贝叶斯公式，我们可以建立起从“子串”到“词”的概率桥梁
\begin{equation}P(w|\color{green}{词}) = \frac{P(w) P(\color{green}{词}|w)}{P(\color{green}{词})} = \frac{P(c_1,\cdots,c_k) P(\color{green}{词}|c_1,\cdots,c_k)}{P(\color{green}{词})}\label{eq:w-bayes}\end{equation}
这里的$P(\color{green}{词}|c_1,\cdots,c_k)$，指的是字符串$c_1,\cdots,c_k$独立成词的概率，$P(\color{green}{词})$则是字符串中词的出现概率。

## 经典标注

那怎么建模$P(\color{green}{词}|c_1,\cdots,c_k)$呢？想象一个足够长的字符串，如果$c_1,\cdots,c_k$作为一个独立的词出现，那么$c_1$的左端、$c_k$的右端都应该被“切一刀”（词边界），而它们中间则不能被切开。

我们将$c_1,\cdots,c_k$之间的$k+1$个空位（包括左右两侧）依次记为$d_0,d_1,\cdots,d_k$，空位取值是$0$或$1$，$d_i=1$代表在第$i$个空位要“切一刀”，$d_i=0$则代表不做切分，那么$c_1,\cdots,c_k$单独成词，对应的标注是
\begin{equation}(d_0,d_1,\cdots,d_k) = (1,\underbrace{0,\cdots,0}_{k-1\text{个}0},1)\end{equation}
所以要建模$P(\color{green}{词} | c_1,\cdots,c_k)$，实际上也是要建模
\begin{equation}P(d_0,d_1,\cdots,d_k|c_1,\cdots,c_k)\label{eq:binary-label}\end{equation}
这是一个经典的字标注任务，从NLP时代走过来的读者应该不陌生。当然这样看大家可能还不熟悉，如果我们逐对标签来看
\begin{equation}(d_0,d_1),(d_1,d_2),\cdots,(d_{k-1},d_k)\end{equation}
刚好有$k$对标签，跟$c_1,c_2,\cdots,c_k$一一对应，每对标签有4种可能的取值
\begin{equation}(1,0),\qquad (0,0),\qquad (0,1),\qquad (1,1)\end{equation}
它们分别意味着对应的字是“多字词的开头（<strong>B</strong>egin）”、“多字词的中间（<strong>M</strong>iddle）”、“多字词的末尾（<strong>E</strong>nd）”、“单字词（<strong>S</strong>ingle）”，正是经典的BMES标注系统的等价表述！

## 词首校准

当然，式$\eqref{eq:binary-label}$只是一个整体框架，我们需要给出更具体、更可估计的分解公式。首先来一个独立近似
\begin{equation}P(d_0,d_1,\cdots,d_k|c_1,\cdots,c_k)\approx P(d_0|c_1,\cdots,c_k) P(d_1,\cdots,d_k|c_1,\cdots,c_k)\end{equation}
$d_0=1$意味着这是一个词的开头，我们将这个事件更直观地记为$\color{red}{\text{bow}}$（Begin Of Word），将它跟$P(c_1,\cdots,c_k)$相乘，由贝叶斯公式得
\begin{equation}P(\color{red}{\text{bow}}|c_1,\cdots,c_k)P(c_1,\cdots,c_k) = P(c_1,\cdots,c_k|\color{red}{\text{bow}})P(\color{red}{\text{bow}})\end{equation}
然后又做条件分解
\begin{equation}P(c_1,\cdots,c_k|\color{red}{\text{bow}}) = \prod_{i=1}^k P(c_i|\color{red}{\text{bow}},c_1,\cdots,c_{i-1})\approx P(c_1|\color{red}{\text{bow}})\prod_{i=2}^k P(c_i|c_1,\cdots,c_{i-1})\end{equation}
即假设$\color{red}{\text{bow}}$只影响首字概率，剩下的还是用无条件的，这主要是出于泛化考虑，因为如果每一项都限定在已有的词内统计的话，就失去了发现新词的能力。

至于$P(\color{red}{\text{bow}})$，显然有多少个词就有多少个$\color{red}{\text{bow}}$，所以$P(\color{red}{\text{bow}})=P(\color{green}{词})$，即它刚好跟式$\eqref{eq:w-bayes}$的分母抵消。如此一来，语言模型部分我们只需要将单字概率$P(c_1)$换成词开头的单字概率$P(c_1|\color{red}{\text{bow}})$，其余都不做改变。

## 词尾校准

至于$P(d_1,\cdots,d_k|c_1,\cdots,c_k)$，现在输入字数和标签数对齐了，我们进一步对齐语言模型的分解，假设
\begin{equation}P(d_1,\cdots,d_k|c_1,\cdots,c_k)\approx \prod_{i=1}^k P(d_i|c_1,\cdots,c_i)\end{equation}
即假设$d_i$只依赖于前$i$个字。类似地，当$i > n$时，用$P(d_i|c_{i-n+1},\cdots,c_i)$近似$P(d_i|c_1,\cdots,c_i)$。

$d_k=1$意味着该位置是词的末尾，记为$\color{orange}{\text{eow}}$（End Of Word），至于$d_1,\cdots,d_{k-1}=0$意味着这些位置不是词的末尾，所以$P(d_1,\cdots,d_k|c_1,\cdots,c_k)$实际上是决定词尾的模型，当$c_1,\cdots,c_k$独立成词时，我们有
\begin{equation}P(\underbrace{0,\cdots}_{k-1\text{个}0},1|c_1,\cdots,c_k)\approx P(\color{orange}{\text{eow}}|c_1,\cdots,c_k)\prod_{i=1}^{k-1} \Big(1 - P(\color{orange}{\text{eow}}|c_1,\cdots,c_i)\Big)\end{equation}
直观地看，这正是一个决定“何时切分成词”的二元随机过程。调研发现，20年前的论文[《Contextual Dependencies in Unsupervised Word Segmentation》](<https://aclanthology.org/P06-1085/>)已指出过跟本文类似的问题，并提出了上式的一个简化版。

到这一步，我们只需要用一个跟$n$\-gram模型同样结构的表，就可以将所有的$P(\color{orange}{\text{eow}}|c_1,\cdots,c_i)$都存起来，待后面的校准使用。

## 动态转移

相比原本只有$n$\-gram模型的分词方案，现在多引入的$\color{red}{\text{bow}}$、$\color{orange}{\text{eow}}$两部分概率修正，我们称为“边界校准（BOW/EOW Calibration）”。

在原来的$n$\-gram模型分模型中，分词任务转化为$n$个标签的字标注任务，$n$个标签的含义分别是词的第$1,2,\cdots,n-1$个字以及第$\geq n$个字，现在每个字又加入了“是否$\color{orange}{\text{eow}}$”的二元标注，看起来要变成一个$2n$个标签的标注任务了？

这确实是一个朴素的实现方式，但我们还有更精妙的实现。在原本$n$标签的标注任务中，我们其实还有一个$n\times n$的转移矩阵，用来拒绝不合理的标注结果。转移矩阵是个0/1矩阵（取对数后就是$-\infty/0$矩阵），非零位置正好有
\begin{equation}\underbrace{(1,2),(2,3),\cdots,(n-1,n),(n,n)}_{\text{延续当前词，共}n\text{个}},\underbrace{(1,1),(2,1),\cdots,(n-1,1),(n,1)}_{\text{结束当前词并开新词，共}n\text{个}}\end{equation}
这$2n$个非零位置的含义，正好跟$2n$个组合标签一一对应！

所以，更精妙的实现是，将新引入的$\color{orange}{\text{eow}}$概率项，视为依赖于上下文的动态转移矩阵，这样就完全不用改动原来的标注逻辑和Viterbi动态规划框架！

## 先粗后精

说了那么多，大家可能发现一个严重问题：我们的最终目的是无监督分词，但估计$P(c_1|\color{red}{\text{bow}})$和$P(\color{orange}{\text{eow}}|c_1,\cdots,c_i)$至少需要已经切分好的语料（或现成的词表），这本末倒置了！

确实，在训练初期没有任何边界信息时，没法直接估计这两项概率。所以笔者的思路是采用“先粗后精”的两阶段迭代策略：一开始不开边界校准，就按照旧的纯$n$\-gram的方式进行无监督分词，加上剪枝，就可以得到一个初级词表。

有了初级词表，我们就可以基于词表统计出近似的词边界，进而估计$P(c_1|\color{red}{\text{bow}})$和$P(\color{orange}{\text{eow}}|c_1,\cdots,c_i)$了。此时，我们就可以开启边界校准，再重新走一遍“分词\-剪枝”流程，得到更精细的、更有“边界感”的新词表。

以上流程已经加入到 BytePiece 0\.9\.0 中，作为默认的训练选项。实测表明，它能有效提高Tokenizer的压缩率，降低交叉熵（Bits Per Byte，BPB）。

具体实现上，还有很多细节，比如概率估计的平滑、回退等，这些我们就不展开介绍了，大家自行阅读Github项目就行。顺便说，从0\.8\.1到0\.9\.0，我们不再保证跟旧版的恒等性，而是反复优化训练算法，争取训出更强的Tokenizer。

## 对比理解

最后，我们来仔细对比一下，边界校准究竟引入了什么变化。没有边界校准时，$c_1,c_2,\cdots,c_k,c_{k+1}$在$c_k,c_{k+1}$之间“切开”和“不切”的局部得分之比为
\begin{equation}\frac{S_{\text{切开}}}{S_{\text{不切}}} = \frac{P(c_{k+1})}{P(c_{k+1}|c_1,c_2,\cdots,c_k)}\end{equation}
然而语言上下文很少没有关联的，所以这个比值通常小于1，于是旧模型倾向于粘连，需要一些硬性的剪枝手段（比如min\_count）来断开。但引入边界校准后，两者之比变成了
\begin{equation}\frac{S_{\text{切开}}}{S_{\text{不切}}} = \underbrace{\frac{P(c_{k+1}|\color{red}{\text{bow}})}{P(c_{k+1}|c_1,c_2,\cdots,c_k)}}_{c_{k+1}\text{有多像词首}} \cdot\underbrace{\frac{P(\color{orange}{\text{eow}}|c_1,c_2,\cdots,c_k)}{1 - P(\color{orange}{\text{eow}}|c_1,c_2,\cdots,c_k)}}_{c_k\text{有多像词尾}}\end{equation}
首先，$P(c_{k+1})$换$P(c_{k+1}|\color{red}{\text{bow}})$会增大某些典型词首字的概率，从而提高切分倾向；其次，对于典型的词尾，$P(\color{orange}{\text{eow}}|c_1,c_2,\cdots,c_k)$通常大于0\.5，从而再次增大了切分倾向。

当$P(c_{k+1}|\color{red}{\text{bow}})=P(c_{k+1})$且$q\triangleq P(\color{orange}{\text{eow}}|c_1,c_2,\cdots,c_k)\equiv 0.5$时，校准模型退化为非校准模型。这看起来有些反直觉，$q\equiv 0.5$意味着时刻有50%的几率切分，平均词长应该为2才对，怎么反而会倾向于粘连呢？

这里的关键区别是，我们并不是去采样生成语料，而是对给定语料进行切分——前者对应先验采样，后者对应后验推理，两者的性质不一样。

采样生成时，每一步确实是按照概率$q$来随机切分，但给定语料后，$c_{k+1}$已经被观察到了，我们反而要让“$P(c_{k+1})$与$P(c_{k+1}|c_1,c_2,\cdots,c_k)$”、“$q$与$1 - q$”之间做竞争。当$q=0.5$时，$q=1-q$，所以后者完全平权，结果只取决于前者。

## 文章小结

这篇文章从“子串”与“词”的概念差异出发，为10年前笔者所提的无监督分词模型补上了关键的“边界校准”，继而也完善了BytePiece的训练算法。
