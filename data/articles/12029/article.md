# 如何让GDN2更稳定一些？（二）

> 作者：苏剑林 · 科学空间 · 2026-12-02
>
> 原文：<https://spaces.ac.cn/archives/12029>
>
> 原文许可：[CC BY-NC-ND 2.5 CN（署名-非商业性使用-禁止演绎）](https://creativecommons.org/licenses/by-nc-nd/2.5/cn/)。
>
> 本文件由 spaces-index 非官方、非商业项目进行必要的 HTML → Markdown 格式转换；正文未做摘要、润色、翻译或重组。项目不代表作者，也不表示作者为项目背书。
>
> 署名及附加许可说明不代表已获得作者额外授权。第三方素材权利依其原有声明。
>
> 原站转载与引用说明：[科学空间 FAQ](https://spaces.ac.cn/archives/6508#%E6%96%87%E7%AB%A0%E5%A6%82%E4%BD%95%E8%BD%AC%E8%BD%BD/%E5%BC%95%E7%94%A8)

---

上文[《如何让GDN2更稳定一些？（一）》](<https://spaces.ac.cn/archives/11945>)中，我们明确指出了GDN2潜在的不稳定风险，并讨论了两种修正方案。这两种修正的共同特点，是先将我们期望的条件简化成一个充分条件，在充分条件下提出相应的修正策略，这样虽然简单可行，但存在“用力过猛”的风险。

这篇文章我们继续推进这个话题，上文的第二种修正方案推广到更一般、更宽松的情形。

## 问题回顾

这里我们就不过多复述问题背景了，直接给出需要解决的数学问题是：

> 设有矩阵$\boldsymbol{A} = \boldsymbol{I}-\boldsymbol{j}\boldsymbol{k}^{\top}$，其中$\boldsymbol{j},\boldsymbol{k}\in\mathbb{R}^d$且满足$\Vert\boldsymbol{j}\Vert\leq 1, \Vert\boldsymbol{k}\Vert=1$，另有对角矩阵$\boldsymbol{D}=\mathop{\text{diag}}(\lambda_1,\cdots,\lambda_d)$，所有$\lambda_i$满足$\lambda_i \in (0,1)$。目标：给定$\boldsymbol{j},\boldsymbol{k},\boldsymbol{D}$，对$\boldsymbol{j}$做尽可能小的改动，实现$\Vert \boldsymbol{D} \boldsymbol{A}\Vert_2\leq 1$。

显然，这个目标就是求$\boldsymbol{j}$在相应的可行域上的投影，那么首先我们要求出可行域的具体表达式，即固定$\boldsymbol{k},\boldsymbol{D}$后，满足$\Vert\boldsymbol{D} \boldsymbol{A}\Vert_2\leq 1$的全体$\boldsymbol{j}$集合。（注：在GDN2中，$\boldsymbol{j}$被参数化为$\boldsymbol{k}\odot\boldsymbol{b}$，其中$\boldsymbol{b}\in[0,1]^d$，这意味着$\boldsymbol{j}$不仅模长不超过1，还与$\boldsymbol{k}$的夹角小于等于90度。）

上一篇文章我们曾提过，$\boldsymbol{D} \boldsymbol{A}$的谱范数是没有简单解析式的，所以笔者开始认为这条路不通。事实上，上一篇文章的两个修正方案，都是先放缩$\Vert\boldsymbol{D}\boldsymbol{A}\Vert_2\leq \Vert\boldsymbol{D}\Vert_2 \Vert\boldsymbol{A}\Vert_2$，然后按照充分条件$\Vert\boldsymbol{D}\Vert_2 \Vert\boldsymbol{A}\Vert_2\leq 1$来构造的，所以构造出来的修正方案，可能会有约束过度的风险。

然而，Kimi告诉我，“求一个矩阵的谱范数”和“判断一个矩阵的谱范数是否不超过1”，难度并不一定相同，后者往往更简单，这就好比判断一个方程的根是否大于1，不一定需要用上方程的求根公式。事实上，$\boldsymbol{D} \boldsymbol{A}$的谱范数确实没有解析解，但满足$\Vert\boldsymbol{D} \boldsymbol{A}\Vert_2\leq 1$的全体$\boldsymbol{j}$集合，还真能写出一个简单的表达式。

## 可行之域

为求可行域，我们做三步等价转化：

> 1、$\Vert \boldsymbol{D} \boldsymbol{A}\Vert_2\leq 1$当且仅当$\Vert \boldsymbol{D} \boldsymbol{A}\boldsymbol{A}^{\top}\boldsymbol{D}\Vert_2\leq 1$；
> 
> 
> 
> 2、$\Vert \boldsymbol{D} \boldsymbol{A}\boldsymbol{A}^{\top}\boldsymbol{D}\Vert_2\leq 1$当且仅当$\boldsymbol{I} - \boldsymbol{D} \boldsymbol{A}\boldsymbol{A}^{\top}\boldsymbol{D}$是一个半正定矩阵；
> 
> 
> 
> 3、$\boldsymbol{I} - \boldsymbol{D} \boldsymbol{A}\boldsymbol{A}^{\top}\boldsymbol{D}$半正定当且仅当$\boldsymbol{D}^{-2} -  \boldsymbol{A}\boldsymbol{A}^{\top}$半正定。

这3点转化都是很基础的线性代数题，请读者自行完成。现在把$\boldsymbol{A}\boldsymbol{A}^{\top}$算出来：
\begin{equation}\begin{aligned}
\boldsymbol{A}\boldsymbol{A}^{\top} =&\, (\boldsymbol{I}-\boldsymbol{j}\boldsymbol{k}^{\top})(\boldsymbol{I}-\boldsymbol{k}\boldsymbol{j}^{\top}) \\
=&\, \boldsymbol{I} - (\boldsymbol{j}\boldsymbol{k}^{\top} + \boldsymbol{k}\boldsymbol{j}^{\top}) + \boldsymbol{j}\boldsymbol{j}^{\top} \\
=&\, (\boldsymbol{j} - \boldsymbol{k})(\boldsymbol{j} - \boldsymbol{k})^{\top} + \boldsymbol{I} - \boldsymbol{k}\boldsymbol{k}^{\top}
\end{aligned}\end{equation}
也就是说，我们希望
\begin{equation}\boldsymbol{D}^{-2} - \boldsymbol{A}\boldsymbol{A}^{\top} = \underbrace{\boldsymbol{D}^{-2} + \boldsymbol{k}\boldsymbol{k}^{\top} - \boldsymbol{I}}_{\text{记为}\boldsymbol{H}} - (\boldsymbol{j} - \boldsymbol{k})(\boldsymbol{j} - \boldsymbol{k})^{\top}\end{equation}
半正定。可以证明，当$\boldsymbol{D}$的对角线元素都在$(0,1)$内时，$\boldsymbol{H}$必然正定，那么这又等价于$\boldsymbol{I} - \boldsymbol{z}\boldsymbol{z}^{\top}$半正定，其中$\boldsymbol{z}=\boldsymbol{H}^{-1/2}(\boldsymbol{j} - \boldsymbol{k})$。最后，$\boldsymbol{I} - \boldsymbol{z}\boldsymbol{z}^{\top}$半正定当且仅当$\Vert\boldsymbol{z}\Vert\leq 1$，所以我们有
\begin{equation}\Vert \boldsymbol{D} \boldsymbol{A}\Vert_2\leq 1\qquad\iff\qquad (\boldsymbol{j} - \boldsymbol{k})^{\top} \boldsymbol{H}^{-1} (\boldsymbol{j} - \boldsymbol{k}) \leq 1\end{equation}
由于$\boldsymbol{H}$正定，所以$\boldsymbol{H}^{-1}$也正定，那么对于$\boldsymbol{j}$来说，这是一个以$\boldsymbol{k}$为中心的椭球！

## 几种投影

知道可行域是一个椭球后，接下来的事情就比较直观了。最理想的投影是最邻近投影，即
\begin{equation}\min_{\boldsymbol{l}} \Vert\boldsymbol{l} - \boldsymbol{j}\Vert\qquad\text{s.t}\qquad(\boldsymbol{l} - \boldsymbol{k})^{\top} \boldsymbol{H}^{-1} (\boldsymbol{l} - \boldsymbol{k}) \leq 1\end{equation}
然而，即便在$\boldsymbol{D}=\lambda_{\max}\boldsymbol{I}$的简单特例，最邻近投影也面临着解4次方程的难题，所以这个理想定义并不实用，我们需要寻找某种更好计算的近似投影。

一个比较自然的选择是中心投影，在$\boldsymbol{j}$与中心$\boldsymbol{k}$的连线上找最邻近的可行点：
\begin{equation}\min_{\boldsymbol{l}} \Vert\boldsymbol{l} - \boldsymbol{j}\Vert\qquad\text{s.t}\qquad \begin{aligned}&\,(\boldsymbol{l} - \boldsymbol{k})^{\top} \boldsymbol{H}^{-1} (\boldsymbol{l} - \boldsymbol{k}) \leq 1 \\[3pt]
&\,\boldsymbol{l} = t \boldsymbol{j} + (1-t) \boldsymbol{k},\quad t\in[0,1]\end{aligned}\end{equation}
中心投影是有解析解的，并且在完美球体情形下是精确的，然而它在另一个极端情形表现不好：当椭球退化为一条线段时（对应$\lambda_{\max}\to 1$），中心投影总是退化为中心向量$\boldsymbol{k}$，严重偏离最邻近投影。

受上一篇文章的修正方案启发，我们可以考虑垂直于$\boldsymbol{k}$的投影。首先我们有如下观察：$\boldsymbol{k}$作为椭球中心，它一定在椭球内，另外还可以直接验证$\boldsymbol{0}$和$2\boldsymbol{k}$也都还在椭球内。也就是说，从$\boldsymbol{0}$到$2\boldsymbol{k}$这一条线段都在椭球内，它是椭球的某个“代表方向”（在$\boldsymbol{D}=\lambda_{\max}\boldsymbol{I}$这个特例下，它就是主轴方向）。

根据这些观察，我们提出垂直投影：$\boldsymbol{j}$在$\boldsymbol{k}$上的投影是$c\boldsymbol{k}$，其中$c=\boldsymbol{j}^{\top}\boldsymbol{k}$，考虑在$\boldsymbol{j}$与$c\boldsymbol{k}$的连线上寻找可行点
\begin{equation}\min_{\boldsymbol{l}} \Vert\boldsymbol{l} - \boldsymbol{j}\Vert\qquad\text{s.t}\qquad \begin{aligned}&\,(\boldsymbol{l} - \boldsymbol{k})^{\top} \boldsymbol{H}^{-1} (\boldsymbol{l} - \boldsymbol{k}) \leq 1 \\[3pt]
&\,\boldsymbol{l} = t \boldsymbol{j} + (1-t) c\boldsymbol{k},\quad c=\boldsymbol{j}^{\top}\boldsymbol{k},\quad t\in[0,1]\end{aligned}\end{equation}
有趣的是，代入GDN2中$\boldsymbol{j}$的参数化$\boldsymbol{k}\odot\boldsymbol{b}$，我们得到
\begin{equation}\boldsymbol{l} = t \boldsymbol{j} + (1-t) c\boldsymbol{k} = (\underbrace{t \boldsymbol{b} + (1-t) c\boldsymbol{1}}_{\in[0,1]^d})\odot\boldsymbol{k}\end{equation}
即对$\boldsymbol{j}$的修改可以无损转移到对$\boldsymbol{b}$的修改上，并且满足原来的区间约束，完全自洽。所以这便是我们最终选择的投影方案。

[![三种投影x两种情形](<https://spaces.ac.cn/usr/uploads/2026/12/4001041765.png>)](<https://spaces.ac.cn/usr/uploads/2026/12/4001041765.png>)

三种投影x两种情形

## 二次方程

现在来求垂直投影的解析解。若$\boldsymbol{j}$已经在椭球内，那么$\boldsymbol{j}$本身就已经满足条件，不用求解，所以不失一般性，假设$\boldsymbol{j}$在球外，这时候最佳投影必然落在椭球表面上，所以我们只需要求解如下关于$t$的代数方程
\begin{equation}(t \boldsymbol{j} + (1-t) c\boldsymbol{k} - \boldsymbol{k})^{\top} \boldsymbol{H}^{-1} (t \boldsymbol{j} + (1-t) c\boldsymbol{k} - \boldsymbol{k}) = 1\end{equation}
看起来复杂，但这实质只是关于$t$的一元二次方程，完全可解析求解！我们的任务是求它在$[0,1]$内的根。记$\boldsymbol{u} = \boldsymbol{j} - c\boldsymbol{k}, \boldsymbol{v} = (1-c)\boldsymbol{k}$，那么方程简化为$(t \boldsymbol{u} - \boldsymbol{v})^{\top}\boldsymbol{H}^{-1}(t \boldsymbol{u} - \boldsymbol{v})=1$，进一步展开得
\begin{equation}\underbrace{\boldsymbol{u}^{\top}\boldsymbol{H}^{-1}\boldsymbol{u}}_{\alpha} t^2 - \underbrace{(\boldsymbol{v}^{\top}\boldsymbol{H}^{-1}\boldsymbol{u} + \boldsymbol{u}^{\top}\boldsymbol{H}^{-1}\boldsymbol{v})}_{2\beta} t + \underbrace{\boldsymbol{v}^{\top}\boldsymbol{H}^{-1}\boldsymbol{v} - 1}_{\gamma} = 0\end{equation}
它有两个根
\begin{equation}t = \frac{\beta\pm \sqrt{\beta^2 - \alpha\gamma}}{\alpha}\end{equation}
这是正常的，一条线与椭球面交于两点。注意，根据我们的参数化，两个根必然一正一负，所以我们应该取较大的那个根，即
\begin{equation}t_* = \frac{\beta + \sqrt{\beta^2 - \alpha\gamma}}{\alpha}\end{equation}
最后写出$\alpha,\beta,\gamma$的显式公式。根据“[Sherman\-Morrison公式](<https://en.wikipedia.org/wiki/Sherman%E2%80%93Morrison_formula>)”得
\begin{equation}\boldsymbol{H}^{-1} = \boldsymbol{\Phi} - \frac{\boldsymbol{\Phi}\boldsymbol{k}\boldsymbol{k}^{\top}\boldsymbol{\Phi}}{1 + \boldsymbol{k}^{\top}\boldsymbol{\Phi}\boldsymbol{k}}\end{equation}
其中$\boldsymbol{\Phi}=\mathop{\text{diag}}(\boldsymbol{\phi}),\boldsymbol{\phi}=[(\lambda_1^{-2}-1)^{-1},\cdots,(\lambda_d^{-2}-1)^{-1}]$。引入中间变量
\begin{equation}\boldsymbol{w} = \boldsymbol{\Phi}\boldsymbol{k} = \boldsymbol{\phi}\odot\boldsymbol{k},\qquad p = \boldsymbol{k}^{\top}\boldsymbol{\Phi}\boldsymbol{k} = \boldsymbol{k}^{\top}\boldsymbol{w},\qquad q = \boldsymbol{u}^{\top}\boldsymbol{\Phi}\boldsymbol{k} = \boldsymbol{u}^{\top}\boldsymbol{w}\end{equation}
别忘了$\boldsymbol{u} = \boldsymbol{j} - c\boldsymbol{k}, \boldsymbol{v} = (1-c)\boldsymbol{k}$，于是
\begin{align}\alpha =&\, \boldsymbol{u}^{\top}\boldsymbol{H}^{-1}\boldsymbol{u} = \boldsymbol{u}^{\top}(\boldsymbol{\phi}\odot \boldsymbol{u}) - \frac{q^2}{1 + p} \\
\beta =&\, \boldsymbol{u}^{\top}\boldsymbol{H}^{-1}\boldsymbol{v} = \frac{(1-c)q}{1 + p} \\
\gamma =&\, \boldsymbol{v}^{\top}\boldsymbol{H}^{-1}\boldsymbol{v} -1 = \frac{(1-c)^2 p}{1 + p} - 1 \\
\end{align}
所有的计算都是初等的、Element\-wise的，因此可以高效完成。那实践中如何实现判断$\boldsymbol{j}$在椭球内还是外呢？有一个精妙的技巧：注意到$\boldsymbol{j}-\boldsymbol{k}=\boldsymbol{u}-\boldsymbol{v}$，于是
\begin{equation}(\boldsymbol{j}-\boldsymbol{k})^{\top}\boldsymbol{H}^{-1}(\boldsymbol{j}-\boldsymbol{k}) - 1 = (\boldsymbol{u}-\boldsymbol{v})^{\top}\boldsymbol{H}^{-1}(\boldsymbol{u}-\boldsymbol{v}) - 1 = \alpha - 2\beta + \gamma\end{equation}
因此，在算出$\alpha,\beta,\gamma$后直接检查$\alpha-2\beta+\gamma$是否大于0即可判断在椭球内外，也可以统一写成
\begin{equation}t_* = \min\left(1, \frac{\beta + \sqrt{\beta^2 - \alpha\gamma}}{\alpha}\right)\end{equation}

## 一致检验

最后，我们做一个一致性检验。上一篇文章的第二个修正方案，放到本文中看，相当于将$\boldsymbol{D}$简化成了$\lambda_{\max}\boldsymbol{I}$，那么在这个特例下，本文的通用公式能否复原出当时的结果呢？

显然，当$\boldsymbol{D}=\lambda_{\max}\boldsymbol{I}$时有$\boldsymbol{\Phi}=(\lambda_{\max}^{-2}-1)^{-1}\boldsymbol{I}$，是单位阵的若干倍，这带来最大的变化是不改变原本的单位性和垂直性。注意$\boldsymbol{u},\boldsymbol{k}$本来就是垂直的，并且$\boldsymbol{k}$是单位向量，于是有
\begin{equation}p = \boldsymbol{k}^{\top}\boldsymbol{\Phi}\boldsymbol{k} = (\lambda_{\max}^{-2}-1)^{-1},\qquad q = \boldsymbol{u}^{\top}\boldsymbol{\Phi}\boldsymbol{k} = 0\end{equation}
可以快速算出
\begin{equation}\alpha = (\lambda_{\max}^{-2}-1)^{-1} (\Vert\boldsymbol{j}\Vert^2 - c^2),\quad\beta=0,\quad\gamma=\lambda_{\max}^2(1-c)^2 -1\end{equation}
那么
\begin{equation}t_* = \min\left(1, \sqrt{\frac{(\lambda_{\max}^{-2}-1)(1 - \lambda_{\max}^2(1-c)^2)}{\Vert\boldsymbol{j}\Vert^2 - c^2}}\right)\end{equation}
上篇我们定义了$\tau=(c-1)\lambda_{\max}+\lambda_{\max}^{-1}$，可以直接验证
\begin{equation}\tau^2 - c^2 = (\lambda_{\max}^{-2}-1)(1 - \lambda_{\max}^2(1-c)^2)\end{equation}
于是这等价于
\begin{equation}t_* = \min\left(1, \sqrt{\frac{\tau^2 - c^2}{\Vert\boldsymbol{j}\Vert^2 - c^2}}\right)\end{equation}
与上一篇文章的结果完全一样！这印证了本文方案是上文方案在一般对角遗忘矩阵$\boldsymbol{D}$下的严格推广：当不同通道的衰减程度差异较大（即$\boldsymbol{D}$的对角元比较分散）时，新方案允许$\boldsymbol{j}$保留更多原有分量，避免了不必要的过度改动。

## 文章小结

本文从理论上推广了上一篇对GDN2稳定性的修正方案，其核心突破口在于转换视角——从“硬算谱范数再判断是否大于1”到“将谱范数是否大于1转化为等价但更易于计算的判据”，最终得到的结果是上文的严格推广，并且计算复杂度跟原本的相当。
