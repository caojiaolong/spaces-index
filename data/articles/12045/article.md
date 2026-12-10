# 如何让GDN2更稳定一些？（三）

> 作者：苏剑林 · 科学空间 · 2026-12-10
>
> 原文：<https://spaces.ac.cn/archives/12045>
>
> 原文许可：[CC BY-NC-ND 2.5 CN（署名-非商业性使用-禁止演绎）](https://creativecommons.org/licenses/by-nc-nd/2.5/cn/)。
>
> 本文件由 spaces-index 非官方、非商业项目进行必要的 HTML → Markdown 格式转换；正文未做摘要、润色、翻译或重组。项目不代表作者，也不表示作者为项目背书。
>
> 署名及附加许可说明不代表已获得作者额外授权。第三方素材权利依其原有声明。
>
> 原站转载与引用说明：[科学空间 FAQ](https://spaces.ac.cn/archives/6508#%E6%96%87%E7%AB%A0%E5%A6%82%E4%BD%95%E8%BD%AC%E8%BD%BD/%E5%BC%95%E7%94%A8)

---

继续GDN2稳定性的话题。在[《如何让GDN2更稳定一些？（二）》](<https://spaces.ac.cn/archives/12029>)中，我们推导了$\Vert \boldsymbol{D} \boldsymbol{A}\Vert_2\leq 1$对应的$\boldsymbol{j}$的可行域是一个椭球，由此提出了垂直投影到椭球的修正方案。文章发出后，@之辰 就提出了一个非常深刻的反问：

> 与其事后将$\boldsymbol{j}$投影到椭球内，为何不一开始就将$\boldsymbol{j}$参数化成在椭球内呢？

确实，如果直接构建满足约束的$\boldsymbol{j}$，不仅能省去事后修正的步骤，还能让参数化更加自然。本文就让我们往这个方向走一走。

## 前情提要

按照惯例，先简单回顾一下问题和已有结果。设$\boldsymbol{j},\boldsymbol{k}\in\mathbb{R}^d$，且$\Vert\boldsymbol{k}\Vert=1$，$\boldsymbol{D}=\mathop{\text{diag}}(\lambda_1,\cdots,\lambda_d)$是对角阵，对角元都在$(0,1)$内，定义
\begin{equation}\boldsymbol{A} = \boldsymbol{I} - \boldsymbol{j}\boldsymbol{k}^{\top},\qquad\boldsymbol{H} = \boldsymbol{D}^{-2} - \boldsymbol{I} + \boldsymbol{k}\boldsymbol{k}^{\top}\end{equation}
在GDN2中，状态转移矩阵为$\boldsymbol{D}\boldsymbol{A}$，为了防止状态在递推过程中发散，我们希望谱范数$\Vert\boldsymbol{D}\boldsymbol{A}\Vert_2$不超过1。更具体地，我们的任务是给定$\boldsymbol{k},\boldsymbol{D}$的情况下，通过约束$\boldsymbol{j}$来实现$\Vert \boldsymbol{D} \boldsymbol{A}\Vert_2\leq 1$。

上文我们证明了
\begin{equation}\Vert \boldsymbol{D} \boldsymbol{A}\Vert_2\leq 1\qquad\iff\qquad (\boldsymbol{j} - \boldsymbol{k})^{\top} \boldsymbol{H}^{-1} (\boldsymbol{j} - \boldsymbol{k}) \leq 1 \label{eq:cond}\end{equation}
根据$\Vert\boldsymbol{k}\Vert=1$且$\lambda_i\in(0,1)$，可证$\boldsymbol{H}$必然是正定的，所以关于$\boldsymbol{j}$的可行集构成一个椭球。

上一篇文章我们讨论的是给定$\boldsymbol{j}$后，如何将它投影进椭球内。然而，由于最邻近投影难以解析求解，所以我们被迫选择了垂直投影作为近似，这虽然效果尚可，但终究稍欠优雅，且形式上也略显复杂。

于是就有了接下来的探索：直接给$\boldsymbol{j}$选择特殊的、显式的参数化，让它天然落在椭球内！

## 直接开方

具体来说，我们希望寻找从任意向量$\boldsymbol{z}$到向量$\boldsymbol{j}$的一个显式映射，并且它必然满足条件$\eqref{eq:cond}$。为了保证不丧失表达能力，我们还希望椭球内的每一点都是可达的。

注意我们对椭球面没有要求，因为从无约束的全空间到有限的椭球的映射，如果要求椭球面每一点也是可达的，那么就必须在单调性或者光滑性方面有所牺牲。这不一定影响最终效果，本质上只是一个审美问题，因人而异，所以没有加上椭球面的强制要求。

回到正题。满足条件的映射其实并不难找，由于条件$\eqref{eq:cond}$可以等价地写成
\begin{equation}\Vert \boldsymbol{H}^{-1/2}(\boldsymbol{j} - \boldsymbol{k})\Vert^2 \leq 1\end{equation}
那么我们只需要先将$\boldsymbol{z}$映射到单位球内，比如
\begin{equation}\boldsymbol{e} = \frac{\boldsymbol{z}}{\sqrt{1+\Vert\boldsymbol{z}\Vert^2}}\end{equation}
然后乘$\boldsymbol{H}^{1/2}$再加$\boldsymbol{k}$就行
\begin{equation}\boldsymbol{j} = \boldsymbol{k} + \boldsymbol{H}^{1/2}\boldsymbol{e}\end{equation}
遗憾的是，对于$\boldsymbol{H} = \boldsymbol{D}^{-2} - \boldsymbol{I} + \boldsymbol{k}\boldsymbol{k}^{\top}$，它的$1/2$次幂并没有简单的显式解，所以这个结果只能说明目标映射是存在的，但还不具备实用价值。

## 矩阵分解

事实上，对$\boldsymbol{H}$开平方不是必须的，只要我们能实现$\boldsymbol{H}=\boldsymbol{G}\boldsymbol{G}^{\top}$形式的矩阵分解，那么条件$\eqref{eq:cond}$就可以等价写成
\begin{equation}\Vert \boldsymbol{G}^{-1}(\boldsymbol{j} - \boldsymbol{k})\Vert^2 \leq 1\end{equation}
从而有$\boldsymbol{j} = \boldsymbol{k} + \boldsymbol{G}\boldsymbol{e}\,(\Vert\boldsymbol{e}\Vert\leq 1)$。放宽为$\boldsymbol{H}=\boldsymbol{G}\boldsymbol{G}^{\top}$后，腾挪空间就非常大了，这里先给出一个比较直接的解。将$\boldsymbol{H}$改写成
\begin{equation}\boldsymbol{H} = (\boldsymbol{D}^{-2} - \boldsymbol{I})^{1/2}(\boldsymbol{I} + \tilde{\boldsymbol{k}}\tilde{\boldsymbol{k}}^{\top})(\boldsymbol{D}^{-2} - \boldsymbol{I})^{1/2},\qquad \tilde{\boldsymbol{k}} = (\boldsymbol{D}^{-2} - \boldsymbol{I})^{-1/2}\boldsymbol{k}\end{equation}
这样变换的关键是，$\boldsymbol{I} + \tilde{\boldsymbol{k}}\tilde{\boldsymbol{k}}^{\top}$的平方根是可以写成解析解的！我们有
\begin{equation}(\boldsymbol{I} + \tilde{\boldsymbol{k}}\tilde{\boldsymbol{k}}^{\top})^{1/2} = \boldsymbol{I} + \frac{\tilde{\boldsymbol{k}}\tilde{\boldsymbol{k}}^{\top}}{1 + \sqrt{1 + \Vert\tilde{\boldsymbol{k}}\Vert^2}}\end{equation}
那么$\boldsymbol{G}$可以取$(\boldsymbol{D}^{-2} - \boldsymbol{I})^{1/2}(\boldsymbol{I} + \tilde{\boldsymbol{k}}\tilde{\boldsymbol{k}}^{\top})^{1/2}$，得到
\begin{equation}\boldsymbol{j} = \boldsymbol{k} + (\boldsymbol{D}^{-2} - \boldsymbol{I})^{1/2}\boldsymbol{e} + \frac{\boldsymbol{k}\tilde{\boldsymbol{k}}^{\top}\boldsymbol{e}}{1 + \sqrt{1 + \Vert\tilde{\boldsymbol{k}}\Vert^2}}\label{eq:sol-1}\end{equation}
这个式子已经足够显式了，并且计算也足够高效，但我们还有一个更精妙的方案。

## 增加一维

上一节的推导中，我们其实默认了$\boldsymbol{G}$是方阵，但这并不是必须的，实际上任意的$\boldsymbol{G}\in\mathbb{R}^{d\times D}(D\geq d)$且$\boldsymbol{H}=\boldsymbol{G}\boldsymbol{G}^{\top}$的分解都是可行的（逆矩阵改为[伪逆](<https://spaces.ac.cn/archives/10366>)）。对于$\boldsymbol{H}$，我们可以轻松地改写成
\begin{equation}\boldsymbol{H} = \boldsymbol{D}^{-2} - \boldsymbol{I} + \boldsymbol{k}\boldsymbol{k}^{\top} = \underbrace{\begin{bmatrix} \boldsymbol{k} &  (\boldsymbol{D}^{-2} - \boldsymbol{I})^{1/2}\end{bmatrix}}_{\in\mathbb{R}^{d\times (d+1)}} \begin{bmatrix} \boldsymbol{k}^{\top} \\ (\boldsymbol{D}^{-2} - \boldsymbol{I})^{1/2} \end{bmatrix}\end{equation}
因此，只要升一维，就可以获得异常简洁的分解
\begin{equation}\boldsymbol{G} = \begin{bmatrix} \boldsymbol{k} &  (\boldsymbol{D}^{-2} - \boldsymbol{I})^{1/2}\end{bmatrix}\end{equation}
设标量$e_0$、$d$维向量$\boldsymbol{e}_1$满足$e_0^2 + \Vert\boldsymbol{e}_1\Vert^2\leq 1$，那么一个可行解是
\begin{equation}\boldsymbol{j} = \boldsymbol{k} + \begin{bmatrix} \boldsymbol{k} &  (\boldsymbol{D}^{-2} - \boldsymbol{I})^{1/2}\end{bmatrix}\begin{bmatrix} e_0 \\  \boldsymbol{e}_1\end{bmatrix} = (1 + e_0)\boldsymbol{k} + (\boldsymbol{D}^{-2} - \boldsymbol{I})^{1/2}\boldsymbol{e}_1\label{eq:sol-2}\end{equation}
形式明显简化！事实上，我们还可以验证，当
\begin{equation}e_0 = \frac{\tilde{\boldsymbol{k}}^{\top}\boldsymbol{e}}{\sqrt{1+\Vert\tilde{\boldsymbol{k}}\Vert^2}},\qquad \boldsymbol{e}_1 = (\boldsymbol{I} + \tilde{\boldsymbol{k}}\tilde{\boldsymbol{k}}^{\top})^{-1/2}\boldsymbol{e}\end{equation}
时满足$e_0^2 + \Vert\boldsymbol{e}_1\Vert^2=\Vert\boldsymbol{e}\Vert^2$，并且式$\eqref{eq:sol-2}$变成式$\eqref{eq:sol-1}$。所以这两个公式本质上是等价的，只不过式$\eqref{eq:sol-2}$以升维为代价，换来了更加简洁的形式。

## 消去奇点

不管是式$\eqref{eq:sol-1}$还是式$\eqref{eq:sol-2}$，它们都显式依赖于$(\boldsymbol{D}^{-2} - \boldsymbol{I})^{1/2}$，这一项在某个对角元$\lambda_i$趋于0时发散。然而，从GDN2定义来看，这个奇点不应该存在，因为$\lambda_i=0$理论上不会有任何不稳定性。

不过，在实践中，由于KDA/GDN2的Chunk并行形式通常需要计算$\boldsymbol{D}^{-1}$的连乘积，所以算法上本就要设法保证$\boldsymbol{D}$有正下界。这意味着这个奇点在实践中不存在，但我们还是希望从理论上消去它。

为此，我们设$\boldsymbol{e}_1 = \boldsymbol{D}\boldsymbol{e}_2$，那么式$\eqref{eq:sol-2}$变为
\begin{equation}\boldsymbol{j} = (1 + e_0)\boldsymbol{k} + (\boldsymbol{D}^{-2} - \boldsymbol{I})^{1/2}\boldsymbol{D}\boldsymbol{e}_2 = (1 + e_0)\boldsymbol{k} + (\boldsymbol{I} - \boldsymbol{D}^2)^{1/2}\boldsymbol{e}_2\end{equation}
约束条件变为$e_0^2 + \Vert\boldsymbol{D}\boldsymbol{e}_2\Vert^2\leq 1$，这个也很好实现，只要有一对任意的$(z_0, \boldsymbol{z}_1)$，那么
\begin{equation}\boldsymbol{j} = \boldsymbol{k} + \frac{z_0\boldsymbol{k} + (\boldsymbol{I} - \boldsymbol{D}^2)^{1/2}\boldsymbol{z}_1}{\sqrt{1 + z_0^2 + \Vert\boldsymbol{D}\boldsymbol{z}_1\Vert^2}}\label{eq:sol-3}\end{equation}
在这个参数化下，不管$\lambda_i=1$还是$\lambda_i=0$，都不是奇点。

特别地，当$\boldsymbol{D}=\boldsymbol{I}$也就是全体对角元都是1时，$\boldsymbol{j}$与$\boldsymbol{k}$共线，退化为KDA。而GDN2的官方方案，即[《如何让GDN2更稳定一些？（一）》](<https://spaces.ac.cn/archives/11945>)介绍的第二种方案，是只要$\boldsymbol{D}$有一个对角元为1，就会退化为KDA。这再次表明我们得到了一个更宽松的保护策略。

> 注：在[RWKV7](<https://papers.cool/arxiv/2503.14456>)中，转移矩阵是$\boldsymbol{D} - \boldsymbol{j}\boldsymbol{k}^{\top}$而不是$\boldsymbol{D}(\boldsymbol{I} - \boldsymbol{j}\boldsymbol{k}^{\top})$，相当于GDN2的$\boldsymbol{j}$多乘了个$\boldsymbol{D}$，此时式$\eqref{eq:sol-2}$变为
> \begin{equation}\boldsymbol{j} = (1 + e_0)\boldsymbol{D}\boldsymbol{k} + (\boldsymbol{I} - \boldsymbol{D}^2)^{1/2}\boldsymbol{e}_1\end{equation}
> 这直接就不带奇点了，并且范围也有界。单从这一点看，RWKV7的参数化确实更加漂亮。

## 原始形式

考虑GDN2原始的参数化是$\boldsymbol{j}=\boldsymbol{b}\odot\boldsymbol{k}$，我们可以把同样的过程也对$\boldsymbol{b}$走一遍。记$\boldsymbol{K}=\mathop{\text{diag}}(\boldsymbol{k})$，加粗的$\boldsymbol{1}$为全1向量，我们有
\begin{equation}\Vert \boldsymbol{D} \boldsymbol{A}\Vert_2\leq 1\qquad\iff\qquad (\boldsymbol{b} - \boldsymbol{1})^{\top} \boldsymbol{K}\boldsymbol{H}^{-1}\boldsymbol{K} (\boldsymbol{b} - \boldsymbol{1}) \leq 1\label{eq:cond-b}\end{equation}
我们有
\begin{equation}\begin{aligned}
\boldsymbol{K}\boldsymbol{H}^{-1}\boldsymbol{K} =&\, \boldsymbol{K}(\boldsymbol{D}^{-2} - \boldsymbol{I} + \boldsymbol{k}\boldsymbol{k}^{\top})^{-1}\boldsymbol{K} \\
=&\,(\boldsymbol{K}^{-2}(\boldsymbol{D}^{-2} - \boldsymbol{I}) + \boldsymbol{1}\boldsymbol{1}^{\top})^{-1} \\
=&\,(\boldsymbol{K}^{-2}(\boldsymbol{D}^{-2} - \boldsymbol{I}) + \boldsymbol{I} - \boldsymbol{I} + \boldsymbol{1}\boldsymbol{1}^{\top})^{-1}
\end{aligned}\end{equation}
那么它相比于$\boldsymbol{j}$的推导，只不过是把$\boldsymbol{k}$换成了$\boldsymbol{1}$，以及把$\boldsymbol{D}$换成了
\begin{equation}\hat{\boldsymbol{D}} = (\boldsymbol{K}^{-2}(\boldsymbol{D}^{-2} - \boldsymbol{I}) + \boldsymbol{I})^{-1/2} = \mathop{\text{diag}}\Bigg(\cdots,\underbrace{\sqrt{\frac{\lambda_i^2 k_i^2}{1 - \lambda_i^2 + \lambda_i^2 k_i^2}}}_{\triangleq \hat{\lambda}_i},\cdots\Bigg)\end{equation}
跟$\boldsymbol{D}$一样，$\hat{\boldsymbol{D}}$是一个对角阵，并且对角元在$[0,1)$内。现在套用式$\eqref{eq:sol-3}$即得
\begin{equation}\boldsymbol{b} = \boldsymbol{1} + \frac{z_0\boldsymbol{1} + (\boldsymbol{I} - \hat{\boldsymbol{D}}^2)^{1/2}\boldsymbol{z}_1}{\sqrt{1 + z_0^2 + \Vert\hat{\boldsymbol{D}}\boldsymbol{z}_1\Vert^2}}\label{eq:sol-4}\end{equation}

需要指出的是，$\hat{\boldsymbol{D}}$其实有一个间断点$k_i=0,\lambda_i=1$，交换取极限的顺序，结果会发生变化，所以这并非可去间断点。这个问题是$\boldsymbol{j}=\boldsymbol{b}\odot\boldsymbol{k}$这种参数化固有的——当$k_i=0$时，$j_i$只能是零，但$b_i$可以是任意值。但就实践而言，$\lambda_i$被限制在$(0,1)$内，我们可以回避这个问题。

## 有界约束

GDN2实际上还约束了$\boldsymbol{b}\in[0,1]^d$，但式$\eqref{eq:sol-4}$是无法保证每个分量都在$[0,1]$内的。如果还想要这个范围呢？很简单，给式$\eqref{eq:sol-4}$加一步$\mathop{\text{clip}}(0,1)$即可。更一般地，我们有

> 若$\boldsymbol{b}$满足条件$\eqref{eq:cond-b}$，那么$\hat{\boldsymbol{b}}=\mathop{\text{clip}}(\boldsymbol{b},0,1)$也满足。

这里$\mathop{\text{clip}}(\boldsymbol{b},0,1)$是指对$\boldsymbol{b}$的每一个分量执行$[0,1]$内的裁剪操作。这个结论看上去很自然，但并不显然。不失一般性，设$k_i\neq 0$且$\lambda_i\in(0,1)$，证明的关键是利用[Sherman\-Morrison公式](<https://en.wikipedia.org/wiki/Sherman%E2%80%93Morrison_formula>)展开条件$\eqref{eq:cond-b}$（参考上一篇），然后配平方整理成
\begin{equation}(\boldsymbol{b}-\boldsymbol{1})^{\top}\big(\hat{\boldsymbol{D}}^{-2}-\boldsymbol{I}+\boldsymbol{1}\boldsymbol{1}^{\top}\big)^{-1}(\boldsymbol{b}-\boldsymbol{1}) = \frac{\sum\limits_{i=1}^d \hat{\phi}_i(b_i-1)^2 + \sum\limits_{1\leq i < j\leq d} \hat{\phi}_i \hat{\phi}_j(b_i-b_j)^2}{1+\sum\limits_{k=1}^d \hat{\phi}_k} \leq 1 \label{eq:cond-b-1}\end{equation}
其中$\hat{\phi}_i = (\hat{\lambda}_i^{-2}-1)^{-1} = \frac{\lambda_i^2 k_i^2}{1-\lambda_i^2} > 0$。这个恒等变换比较巧妙，过程也略微有点繁琐，但没有本质困难。注意到$\hat{b}_i = \mathop{\text{clip}}(b_i,0,1)$满足
\begin{equation}|\hat{b}_i - 1| \leq |b_i-1|,\qquad |\hat{b}_i - \hat{b}_j| \leq |b_i-b_j|\end{equation}
那么由式$\eqref{eq:cond-b-1}$立马得知$\hat{\boldsymbol{b}}=\mathop{\text{clip}}(\boldsymbol{b},0,1)$成立同样的不等式，于是满足条件$\eqref{eq:cond-b}$。

## 光滑裁剪

尽管$\text{clip}(\boldsymbol{b}, 0, 1)$简单有效，但它在边界$0,1$处不可导，且在$[0,1]$之外梯度恒为零，这些都是不利于优化的性质，如果有可能，我们更想要一个满足同样条件且处处光滑的“软裁剪” $\tilde{b}_i = f(b_i)$。

有了上一节的证明铺垫，我们不难构造出一个充分条件来：设$f$是$\mathbb{R}\to[0,1]$的函数，若存在常数$\alpha,\beta\in[0,1]$且$\alpha+\beta\leq 1$，使得对任意$x,y\in\mathbb{R}$都有
\begin{equation}[f(x)-f(y)]^2\leq \alpha(x-y)^2,\qquad [f(x)-1]^2\leq \alpha(x-1)^2+\beta\label{eq:soft-cond}\end{equation}
那么对应的$\tilde{\boldsymbol{b}} = f(\boldsymbol{b})$代入式$\eqref{eq:cond-b-1}$右端后，可知其值不超过
\begin{equation}\frac{\sum\limits_{i=1}^d \hat{\phi}_i(\alpha(b_i-1)^2 + \beta) + \sum\limits_{1\leq i < j\leq d} \hat{\phi}_i \hat{\phi}_j \alpha(b_i-b_j)^2}{1+\sum\limits_{k=1}^d \hat{\phi}_k} \leq \alpha + \beta \cdot \frac{\sum\limits_{i=1}^d \hat{\phi}_i}{1+\sum\limits_{k=1}^d \hat{\phi}_k} \leq 1\end{equation}
即依然成立条件$\eqref{eq:cond-b}$。而根据条件$\eqref{eq:soft-cond}$找光滑函数就容易多了，比如（$\sigma(x)=(1+e^{-x})^{-1}$为Sigmoid函数）
\begin{equation}f(b) = \sigma(2b-1) \qquad \text{或} \qquad f(b) = \frac{1}{2}\left(1 + \frac{b-1/2}{\sqrt{1+(b-1/2)^2}}\right)\end{equation}
它们都对应$\alpha=1/4,\beta=3/4$；直接$f(b)=\sigma(b)$也可以，这对应着$\alpha=1/16,\beta=1/2$；至于硬裁剪，显然对应着$\alpha=1,\beta=0$。

## 文章小结

这篇文章我们从显式参数化角度探索新的GDN2稳定策略：由于上一篇文章我们已经求出了稳定区域的椭球方程，我们可以直接选择特殊的参数化，让对应的向量直接落到椭球内，从而以一种相当优雅的方式保证了GDN2的稳定性。
