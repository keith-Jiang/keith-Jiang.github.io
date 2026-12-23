## 引入

### 研究问题

在很多情况下，我们要估计以下数学期望：
$$
\mu=\mathbb{E}_{x\sim p(\cdot)}[f(x)]=\int_{x\in\mathcal{D}}f(x)p(x)\mathrm{d}x
$$

其中 $\mathcal{D}\subset \mathbb{R}^d$，$p(\cdot)$ 为 $\mathcal{D}$ 上的概率密度函数，$f(\cdot)$ 为 $\mathcal{D}$ 上的可积函数

### 经典蒙特卡洛估计

经典蒙特卡洛估计的基本思想为根据分布 $p$ 采样大量数据，并用下面的公式估计均值，即 $\lbrace x_i\rbrace_{i=1}^n\sim p(\cdot ),i.i.d.$，有
$$
\hat{\mu}_n=\frac{1}{n}\sum_{i=1}^nf(x_i)
$$
其有以下基本性质：

- 无偏性： $\mathbb{E}_{x\sim p(\cdot)}[\hat{\mu}_n]=\mu$

- 相合性： $\hat{\mu}_n$ 依概率收敛于 $\mu$，即估计量 $\hat{\mu}_n$ 随着 $n$ 的增大，能够越来越接近 $\mu$ 的真值。
  $$
  \lim_{n\to\infty}P(|\hat{\mu}_n-\mu|\geqslant \varepsilon)=0
  $$
  相合性是点估计的基本要求，而蒙特卡洛估计的相合性是由 **辛钦大数定律** 保证的

- 有效性：估计的方差越小越有效

然而，蒙特卡洛模拟的方差较大，并非最有效的估计，于是引出了重要性采样

> 有人认为研究重要性采样是由于实际问题中，分布 $p$ 无法获得，这种理解是完全错误的。实际上，很多问题中 $p$ 是已知的（或者可以估计出来的），研究重要性采样的目的是 **设计更加有效的分布来采集数据，从而快速地估出 $\mu$ 的真值**

### 示例

下面的示例说明了不同的采样技术，会带来不同的估值速度

> 估算标准柯西（Cauchy）分布 $C(0,1)$ 在区间 $[2,\infty)$ 上的概率，即计算以下定积分的值：
> $$
> P=\int_2^\infty \frac{1}{\pi(1+x^2)}\mathrm{d}x
> $$
> 该积分的真实值大概为 0.15，我们的目标是通过随机抽样的方法来逼近这个真实值
>
> **方法一：经典蒙特卡洛估计（Hit-or-Miss Monte Carlo）**
>
> - **思路：** 该方法将积分 $P$ 视为一个数学期望：$P=\mathbb{E}[\mathbb{I}\left\{X>2\right\}]$，其中 $X$ 为一个从标准柯西分布 $C(0,1)$ 中抽取的随机变量，$\mathbb{I}$ 为示性函数（条件成立时为 1，否则为0）
>
> - **估计算法：** 从 $C(0,1)$ 中抽取 $n$ 个独立的随机数 $\lbrace x_i\rbrace_{i=1}^n$，然后计算其中大于 2 的样本所占的比例
>   $$
>   \hat{P}_1=\frac{1}{n}\sum_{i=1}^n\mathbb{I}\left\{x_i>2\right\}
>   $$
>
> - **分析：** 这个方法就像随机撒点，然后看落在目标区域的点的比例。它的优点是简单直观，但缺点是 **效率极低**。因为 $X>2$ 是一个小概率事件，我们抽取的绝大多数样本 $x_i$ 都会小于 2，其对应的 $\mathbb{I}\left\{x_i>2\right\}=0$，这些样本对最终估计值的贡献很小，导致估计的 **方差很大**
>
> - **方差计算：** 我们有单样本随机变量 $I=\mathbb{I}\left\{X>2\right\}$，这是一个伯努利随机变量，所以
>   $$
>   \begin{aligned}
>   &\mathbb{E}[I]=1\cdot P(X>2)+0\cdot P(X\leqslant 2)=P(X>2)=P\\
>   &\mathbb{E}[I^2]=\mathbb{E}[I]=P(X>2)\\
>   &\text{Var}(I)=\mathbb{E}[I^2]-(\mathbb{E}[I])^2=P-P^2=P(1-P)\\
>   &\text{Var}(\hat{P}_1)=\frac{n\text{Var}(I)}{n^2}=\frac{P(1-P)}{n}
>   \end{aligned}
>   $$
>   将 $P\approx 0.15$ 代入，得 $\text{Var}(\hat{P}_1)=\dfrac{0.1275}{n}$
>
> **方法二：利用对称性（Antithetic Variates）**
>
> - **思路：** 该方法利用了柯西分布关于原点对称的性质，即 $P(X>2)=P(X<−2)$。因此，我们可以通过 $|X|>2$ 这个事件来同时利用正负两个尾部的信息
>
> - **估计算法：** 从 $C(0,1)$ 中抽取 $n$ 个独立的随机数 $\lbrace x_i\rbrace_{i=1}^n$​，然后计算其中大于 2 或者小于 -2 的样本所占的比例
>   $$
>   \hat{P}_2=\frac{1}{2n}\sum_{i=1}^n\mathbb{I}\left\{|x_i|>2\right\}
>   $$
>
> - **分析：** 这个方法更有效地利用了每个样本 $x_i$ ：如果 $x_i=3$，它贡献了信息；如果 $x_i=−3$，它同样贡献了信息。这是一种简单而有效的方差缩减技术，称为“对偶变量法”。通过利用对称性，我们将估计的 **方差降低了一半以上**
>
> - **方差计算：** 我们有单样本随机变量 $J=\dfrac{1}{2}\mathbb{I}\left\{|X|>2\right\}$​，所以
>   $$
>   \begin{aligned}
>   &\mathbb{E}[J]=\mathbb{E}\left[\dfrac{1}{2}\mathbb{I}\left\{|X|>2\right\} \right] =\frac{1}{2}P(|X|>2)=\frac{1}{2}(2P)=P\quad \text{这也说明了无偏性}\\
>   &\mathbb{E}[J^2]=\mathbb{E}\left[\left(\dfrac{1}{2}\mathbb{I}\left\{|X|>2\right\}\right)^2\right]=\frac{1}{4}\mathbb{E}\left[\mathbb{I}\left\{|X|>2\right\} \right]=\frac{1}{4}P(|X|>2)=\frac{P}{2}\\
>   &\text{Var}(J)=\mathbb{E}[J^2]-(\mathbb{E}[J])^2=\frac{P}{2}-P^2=\frac{P(1-2P)}{2}\\
>   &\text{Var}(\hat{P}_2)=\frac{n\text{Var}(J)}{n^2}=\frac{P(1-2P)}{2n}
>   \end{aligned}
>   $$
>   将 $P\approx 0.15$ 代入，得 $\text{Var}(\hat{P}_2)=\dfrac{0.0525}{n}$
>
> **方法三：重要性采样**
>
> - **思路：** 该方法完全改变了采样分布，我们不再从难以处理的柯西分布中抽样，而是从一个更简单、更方便的 **均匀分布 $U[0,2]$** 中采样
>
> - **估计算法：** 通过在 $U[0,2]$ 上采样 $\left\{u_i\right\}_{i=1}^n$ 来估计 $P$
>   $$
>   P=\int_2^\infty \frac{1}{\pi(1+x^2)}\mathrm{d}x=\frac{1}{2}-\int_0^2\frac{1}{\pi(1+x^2)}\mathrm{d}x\approx \frac{1}{2}-\frac{1}{n}\sum_{i=1}^n\frac{1}{\pi(1+u_i^2)}=\hat{P}_3
>   $$
>
> - **分析：** 该方法被称为“重要性采样”，其核心思想是 **在“更重要”的区域（对积分值贡献更大的区域）更频繁地抽样**
>
> - **方差计算：** 令 $H=h(U)=\dfrac{1}{\pi(1+U^2)}$，则
>   $$
>   \begin{aligned}
>   &\mathbb{E}[H]=\int_0^2 h(u)f_U(u)\mathrm{d}u=\int_0^2 \dfrac{1}{\pi(1+u^2)} \frac{1}{2}\mathrm{d}u=\frac{1}{2\pi}\arctan(u)\Big |_{0}^2=\frac{\arctan(2)}{2\pi}\approx 0.1762\\
>   &\mathbb{E}[H^2]=\int_0^2 h^2(u)f_U(u)\mathrm{d}u=\int_0^2 \left(\dfrac{1}{\pi(1+u^2)}\right)^2 \frac{1}{2}\mathrm{d}u=\frac{1}{2\pi^2}\left[ \frac{u}{2(1+u^2)}+\frac{\arctan(u)}{2} \right]\Bigg |_0^2=\frac{1}{2\pi^2}\left( \frac{2}{10}+\frac{\arctan(2)}{2} \right)\approx 0.03817\\
>   &\text{Var(H)}=\mathbb{E}[H^2]-(\mathbb{E}[H])^2\approx 0.00712\\
>   &\text{Var}(\hat{P}_3)=\frac{n\text{Var}(H)}{n^2}=\frac{0.00712}{n}
>   \end{aligned}
>   $$
>
> **方法四：变量替换 + 重要性采样（Change of Variables + Importance Sampling）**
>
> - **思路：** 先用变量替换 $y=\dfrac{1}{x}$ 简化积分，再利用重要性采样
>
> - **估计算法：**
>   $$
>   P=\int_2^\infty \frac{1}{\pi(1+x^2)}\mathrm{d}x\to\int_{\frac{1}{2}}^0\frac{1}{\pi(1+\frac{1}{y})^2}\left(-\frac{1}{y^2}\right)\mathrm{d}y=\int^{\frac{1}{2}}_0 \frac{1}{\pi(1+y^2)}\mathrm{d}y
>   $$
>   通过在 $U[0,\frac{1}{2}]$ 上采样 $\left\{u_i\right\}_{i=1}^n$ 来估计 $P$
>   $$
>   \hat{P}_4=\frac{1}{n}\sum_{i=1}^n\frac{1}{\pi(1+y_i^2)}
>   $$
>
> - **方差计算：** 令 $L=m(Y)=\dfrac{1}{2\pi(1+Y^2)}$，则
>
> - $$
>   \begin{aligned}
>   &\mathbb{E}[L]=\int_0^\frac{1}{2} m(y)f_Y(y)\mathrm{d}y=\int_0^2 \dfrac{1}{2\pi(1+y^2)} 2\mathrm{d}y=\frac{1}{\pi}\arctan(y)\Big |_{0}^\frac{1}{2}=\frac{\arctan(0.5)}{\pi}\approx 0.1476\\
>   &\mathbb{E}[L^2]=\int_0^\frac{1}{2} m^2(y)f_Y(y)\mathrm{d}u=y=\int_0^\frac{1}{2} \left(\dfrac{1}{2\pi(1+y^2)}\right)^2 2\mathrm{d}u=\frac{1}{2\pi^2}\left[ \frac{y}{2(1+y^2)}+\frac{\arctan(y)}{2} \right]\Bigg |_0^\frac{1}{2}=\frac{1}{2\pi^2}\left( \frac{0.5}{2(1.25)}+\frac{\arctan(0.5)}{2} \right)\approx 0.021875\\
>   &\text{Var(L)}=\mathbb{E}[L^2]-(\mathbb{E}[L])^2\approx 0.000089\\
>   &\text{Var}(\hat{P}_4)=\frac{n\text{Var}(L)}{n^2}=\frac{0.000089}{n}
>   \end{aligned}
>   $$
>

## 统计中的重要性采样

我们要估计以下数学期望：
$$
\mu=\mathbb{E}_{x\sim p(\cdot)}[f(x)]
$$
引入一个新的分布 $q(\cdot)$ ，其满足 $q(x)\neq 0,x\in\mathcal{D}$ ，则有 
$$
\mu=\mathbb{E}_{x\sim p(\cdot)}[f(x)]=\mathbb{E}_{x\sim q(\cdot)}\left[f(x)\frac{p(x)}{q(x)}\right]
$$
其中，$p(x)$ 称为 nominal/target distribution，$q(x)$ 称为 important/proposal distribution，$\dfrac{p(x)}{q(x)}$ 称为 importance/likelihood ratio

### 意义

经典蒙特卡洛估计是从 $p(x)$ 中抽取 $N$ 个样本 $\left\{x_1,x_2,\cdots,x_N\right\}$​，然后用均值来近似这个期望：
$$
\mathbb{E}_{x\sim p(\cdot)}[f(x)] =\frac{1}{n}\sum_{i=1}^nf(x_i)
$$
然而，**这种方法的效率不高，特别是当 $f(x)$ 的值很大的区域（即重要区域），但其概率 $p(x)$ 又很低时**，这种情况我们需要 **抽取海量的样本才能偶尔抽到这些“重要”的区域，导致估计值的方差很大，收敛很慢**。于是重要性采样对期望计算进行了重构，提出了一个提议分布 $q(x)$，一个好的提议分布 $q(x)$ 会在那些对结果影响大的区域（即 $|f(x)|p(x)$ 值大的区域）有更高的采样概率

所以，统计中的重要性采样的提出主要是为了 **设计更有效的分布来采集数据，从而缩减估计方差，提高估计速度**，其关键是找到一个合适的 **提议分布 $q(x)$**，使得方差公式 $\text{Var}(\mu^{IS})$ 的值变得比经典蒙特卡洛的方差 $\text{Var}(\mu^{MC})$ 更小

> 为什么方差越小，估计速度越快？
>
> 因为蒙特卡洛估计的标准误差（Standard Error）公式为：
> $$
> SE=\frac{\sigma}{\sqrt{N}}
> $$
> 所以为了达到一个目标精度（即一个很小的标准误差 SE），我们需要：
> $$
> N\approx \left( \frac{\sigma}{SE} \right)^2
> $$
> 可得方差越小，需要的样本越少，估计速度越快

### 重要性采样估计

令 $\lbrace x_i\rbrace_{i=1}^n\sim q(\cdot), i.i.d.$（即根据 $q(\cdot)$ 进行采样），估计值如下
$$
\hat{\mu}_q=\frac{1}{n}\sum_{i=1}^n\frac{f(x_i)p(x_i)}{q(x_i)}
$$

- 无偏性：$\mathbb{E}_{x\sim q(\cdot)}[\hat{\mu}_q]=\mathbb{E}_{x\sim q(\cdot)}\left[f(x)\frac{p(x)}{q(x)}\right]=\mathbb{E}_{x\sim p(\cdot)}[f(x)]=\mu$
- $\mathbb{E}_{x\sim q(\cdot)}\left[f(x)\frac{p(x)}{q(x)}\right]=\mathbb{E}_{x\sim q(\cdot)}\left[f(x)\cdot \text{clip}\left(\frac{p(x)}{q(x)},1-\varepsilon,1+\varepsilon\right)\right]$
- 相合性：由辛钦大数定律，即可得该估计也为 $\mu$ 的相合估计
- 有效性：见下方差分析

> 令 $\lbrace x_i\rbrace_{i=1}^n\sim q(\cdot), i.i.d.$，重要性采样估计为 $\hat{\mu}_q=\dfrac{1}{n}\sum\limits_{i=1}^n\dfrac{f(x_i)p(x_i)}{q(x_i)}$，其中 $q(x)>0,\mu=\mathbb{E}_{x\sim p(\cdot)}[f(x)]$，则 $\text{Var}(\hat{\mu}_q)=\dfrac{1}{n}\sigma_q^2$，其中
> $$
> \sigma_q^2=\mathbb{E}_{x\sim q(\cdot)}\left[ f^2(x)\left( \frac{p(x)}{q(x)} \right)^2 \right]-\mu^2=\mathbb{E}_{x\sim q(\cdot)}\left[ \left( \frac{f(x)p(x)-\mu q(x)}{q(x)} \right)^2 \right]
> $$
> Proof.
> $$
> \begin{aligned}
> \text{Var}(\hat{\mu}_q)=\frac{1}{n^2}\sum_{i=1}^n\text{Var}_q\left[ \frac{f(x_i)p(x_i)}{q(x_i)} \right]=\frac{1}{n}\text{Var}_{x\sim q(\cdot)}\left[ \frac{f(x)p(x)}{q(x)} \right]
> \end{aligned}
> $$
> 令 $T=h(X)=\dfrac{f(X)p(X)}{q(X)}$，则
> $$
> \begin{aligned}
> & \mathbb{E}[T]=\int_{x\in\mathcal{D}}h(x)f_X(x)\mathrm{d}x=\int_{x\in\mathcal{D}}\frac{f(x)p(x)}{q(x)}q(x)\mathrm{d}x=\int_{x\in\mathcal{D}}f(x)p(x)\mathrm{d}x=\mathbb{E}_{x\in p(\cdot)}[f(x)]=\mu \\
> & \mathbb{E}[T^2]= \int_{x\in\mathcal{D}}h^2(x)f_X(x)\mathrm{d}x=\int_{x\in\mathcal{D}}h(x)f_X(x)\mathrm{d}x=\int_{x\in\mathcal{D}}\frac{f^2(x)p^2(x)}{q^2(x)}q(x)\mathrm{d}x=\mathbb{E}_{x\sim q(\cdot)}\left[ f^2(x) \left( \frac{p(x)}{q(x)} \right)^2\right] \\
> & \text{Var}(T)=\mathbb{E}[T^2]-(\mathbb{E}[T])^2=\mathbb{E}_{x\sim q(\cdot)}\left[ f^2(x) \left( \frac{p(x)}{q(x)} \right)^2\right]-\mu^2
> 
> \end{aligned}
> $$
> 而
> $$
> \begin{aligned}
> \mathbb{E}_{x\sim q(\cdot)}\left[ \left( \frac{f(x)p(x)-\mu q(x)}{q(x)} \right)^2 \right]&=\mathbb{E}_{x\sim q(\cdot)}\left[ \frac{f^2(x)p^2(x)-2\mu f(x)p(x)q(x) +\mu^2 q^2(x)}{q^2(x)} \right]\\
> &=\mathbb{E}_{x\sim q(\cdot)}\left[ f^2(x) \left( \frac{p(x)}{q(x)} \right)^2\right]-2\mu\mathbb{E}_{x\sim q(\cdot)}\left[ \frac{f(x)p(x)}{q(x)} \right] +\mu^2\\
> &=\mathbb{E}_{x\sim q(\cdot)}\left[ f^2(x) \left( \frac{p(x)}{q(x)} \right)^2\right]-2\mu\cdot \mu +\mu^2\\
> &=\mathbb{E}_{x\sim q(\cdot)}\left[ f^2(x) \left( \frac{p(x)}{q(x)} \right)^2\right]-\mu^2\\
> \end{aligned}
> $$
> 所以两式等价

令重要性采样估计与经典蒙特卡洛估计的方差相减，可得
$$
\begin{aligned}
\text{Var}(\hat{\mu}_q)-\text{Var}(\hat{\mu}_n)
&=\mathbb{E}_{x\sim q(\cdot)}\left[ f^2(x)\left( \frac{p(x)}{q(x)} \right)^2 \right]-\mu^2-\left(\mathbb{E}_{x\sim p(\cdot)}[f^2(x)]-\mu^2  \right)\\
&=\mathbb{E}_{x\sim p(\cdot)}\left[ f^2(x)\frac{p(x)}{q(x)} \right]-\mathbb{E}_{x\sim p(\cdot)}[f^2(x)]\\
&=\mathbb{E}_{x\sim p(\cdot)}\left[ f^2(x)\left(\frac{p(x)}{q(x)}-1\right) \right]\\
&=\int_{x\in\mathcal{D}}f^2(x)\left(\frac{p(x)}{q(x)}-1\right)p(x)\mathrm{d}x
\end{aligned}
$$
$$
-\epsilon\int_{x\in\mathcal{D}}f^2(x)p(x)\mathrm{d}x\leq\int_{x\in\mathcal{D}}f^2(x)\left(\frac{p(x)}{q(x)}-1\right)p(x)\mathrm{d}x\leq \epsilon\int_{x\in\mathcal{D}}f^2(x)p(x)\mathrm{d}x
$$

$$
-\epsilon\int_{x\in\mathcal{D}}f^2(x)\mathrm{d}x\leq\int_{x\in\mathcal{D}}f^2(x)\left(\frac{p(x)}{q(x)}-1\right)p(x)\mathrm{d}x\leq \epsilon\int_{x\in\mathcal{D}}f^2(x)\mathrm{d}x
$$

所以当 $\dfrac{p(x)}{q(x)}<1$ ，即 $p(x)<q(x)$ 时，重要性采样估计缩减了方差

回顾前面示例 3 与 4，

- 当 $x\in[2,\infty)$ 时，$p(x)=\dfrac{1}{\pi(1+x^2)},q(x)=\dfrac{1}{2}$，满足条件
- 当 $x\in[0,\frac{1}{2}]$ 时，$p(x)=\dfrac{1}{\pi(1+x^2)},q(x)=2$，满足条件

### 最优提议分布

> 令 $\bar{q}(x)=\dfrac{|f(x)|p(x)}{\mathbb{E}_{x\sim p(\cdot)}[|f(x)|]}$，则对于任意概率密度函数 $q(x)$，都有 $\sigma_{\bar{q}}\leqslant \sigma_q$
>
> Proof.
> $$
> \begin{aligned}
> \sigma_{\bar{q}}^2+\mu^2
> &=\mathbb{E}_{x\sim p(\cdot)}\left[ \frac{f^2(x)p(x)}{\bar{q}(x)} \right]\\
> &=\left( \mathbb{E}_{x\sim p(\cdot)}[|f(x)|] \right)^2\\
> &=\left( \mathbb{E}_{x\sim q(\cdot)}\left[\dfrac{|f(x)|p(x)}{q(x)}\right] \right)^2\\
> &\leqslant \mathbb{E}_{x\sim q(\cdot)}\left[ \frac{f^2(x)p^2(x)}{q^2(x)} \right]=\sigma_q^2+\mu^2
> \end{aligned}
> $$
> 得证，中间不等式为 Jensen's Inequality

### Takeaways

#### 重要性比率不能过大

- 重要性采样的关键在于 **选择一个合适的提议分布 $q(x)$，一个“不合适”的 $q(x)$ 不仅会使估计不准确，甚至会使得估计的方差变为无穷大，导致方法完全失效**

由上知，$\sigma^2_q$ 的波动性取决于 $\mathbb{E}_{x\sim q(\cdot)}\left[ f^2(x) \left( \dfrac{p(x)}{q(x)} \right)^2\right]$，若 $\dfrac{p(x)}{q(x)}$ 非常大，则重要性采样估计的方差就很大，所以应有 $\left|\dfrac{p(x)}{q(x)}\right|\leqslant M,x\in\mathcal{D}$，且 $f$ 的方差有界

> 这也是 PPO 采用 clip 的原因之一

## 大模型 RL 中的重要性采样

### 意义

**提升数据利用率，以便稳定地更新一个动态变化的策略 $\pi_\theta$**

注意，这里与统计中的重要性采样不同，我们采取重要性采样不是为了降低方差，但是在 PPO 中方差的确也被降低，这是因为 **clip 限制策略更新的步长**，使得模型更新时更加稳定

### 推导

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_{t=0}^{T-1}A(a_t,a_t)\nabla_\theta\log\pi_\theta(a_t|s_t)\right]\\
&\approx \sum_\tau P(\tau|\theta)\left[\sum_{t=0}^{T-1}A(a_t,a_t)\nabla_\theta\log\pi_\theta(a_t|s_t)\right]\\
&=\sum_\tau P(\tau|\theta_{old})\dfrac{P(\tau|\theta)}{P(\tau|\theta_{old})}\left[\sum_{t=0}^{T-1}A(a_t,a_t)\nabla_\theta\log\pi_\theta(a_t|s_t)\right]\\
&=\mathbb{E}_{\tau\sim \pi_{\theta_{old}}}\left[w(\tau)\sum_{t=0}^{T-1}A(a_t,a_t)\nabla_\theta\log\pi_\theta(a_t|s_t)\right]
\end{aligned}
$$

而
$$
\begin{aligned}
w(\tau)
&=\dfrac{P(\tau|\theta)}{P(\tau|\theta_{old})}\\
&=\dfrac{\rho(s_0)\prod\limits^{T-1}_{t=0}\pi_\theta(a_t|s_t)P(s_{t+1}|s_t,a_t)}{\rho(s_0)\prod\limits^{T-1}_{t=0}\pi_{\theta_{old}}(a_t|s_t)P(s_{t+1}|s_t,a_t)}\\
&=\dfrac{\prod\limits^{T-1}_{t=0}\pi_\theta(a_t|s_t)}{\prod\limits^{T-1}_{t=0}\pi_{\theta_{old}}(a_t|s_t)}\\
&=\prod\limits^{T-1}_{t=0}\dfrac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}
\end{aligned}
$$
代入原式可得
$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\mathbb{E}_{\tau\sim \pi_{\theta_{old}}}\left[w(\tau)\sum_{t=0}^{T-1}A(a_t,a_t)\nabla_\theta\log\pi_\theta(a_t|s_t)\right]\\
&=\mathbb{E}_{\tau\sim \pi_{\theta_{old}}}\left[\sum_{t=0}^{T-1}\left( \prod\limits^{T-1}_{k=0}\dfrac{\pi_\theta(a_k|s_k)}{\pi_{\theta_{old}}(a_k|s_k)} \right)A(a_t,a_t)\nabla_\theta\log\pi_\theta(a_t|s_t)\right]\\
\end{aligned}
$$

若在 sequence-level 上进行重要性采样，会导致 **方差爆炸**，分析如下：

> 考虑随机变量的乘积 $Z=\prod\limits_{i=i}^n X_i$，则其方差为 $\text{Var}(Z)=\mathbb{E}\left[ \left(\prod\limits_{i=i}^n X_i\right)^2 \right]-\left(\mathbb{E}\left[\prod\limits_{i=i}^n X_i \right]\right)^2$
>
> 可知两个式子难以计算，于是取对数，得 $\ln Z=\sum\limits_{i=1}^n\ln X_i$，假设 $\lbrace X_i\rbrace_{i=1}^n$ 为独立同分布的随机变量，$X_i>0$ ，于是由中心极限定理，当 $n$ 较大时，有
> $$
> \ln Z=\sum\limits_{i=1}^n\ln X_i\sim \mathcal{N}(\mu,\sigma^2)
> $$
> 其中，$\mu_n=n\mathbb{E}[\ln X_i],\sigma^2_n=n\text{Var}(\ln X_i)$，此时 $Z=e^{\ln Z}$ 近似服从对数正态分布，故 $\mathbb{E}[Z]=e^{\mu_n+\frac{1}{2}\sigma_n^2},\text{Var}(Z)=(e^{\sigma_n^2-1})e^{2\mu_n+\sigma_n^2}=(e^{\sigma_n^2-1})(\mathbb{E}[Z])^2$
>
> 因此有 **$\mu_n,\sigma_n^2$ 随着序列长度 $n$ 线性增长，$\text{Var}(Z)$ 随着序列长度 $n$ 呈指数增长，最终导致方差爆炸**

### PPO

在 PPO 中，有两个操作可以缓解该现象：

- 将 sequence-level 的重要性采样替换为单步的重要性采样
- 采用 clip，限制重要性比率的大小

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\mathbb{E}_{\tau\sim \pi_{\theta_{old}}}\left[\sum_{t=0}^{T-1}\left( \prod\limits^{T-1}_{t=0}\dfrac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)} \right)A(s_t,a_t)\nabla_\theta\log\pi_\theta(a_t|s_t)\right]\\
&\approx \mathbb{E}_{\tau\sim \pi_{\theta_{old}}}\left[\sum_{t=0}^{T-1}\dfrac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}A(s_t,a_t)\nabla_\theta\log\pi_\theta(a_t|s_t)\right]\\
&=\sum_{t=0}^{T-1}\mathbb{E}_{\tau\sim \pi_{\theta_{old}}}\left[\dfrac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}A(s_t,a_t)\nabla_\theta\log\pi_\theta(a_t|s_t)\right]\\
&\approx \mathbb{E}_{a_t\sim\pi_{\theta_{old}}(\cdot,s_t)}\left[\dfrac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}A(s_t,a_t)\nabla_\theta\log\pi_\theta(a_t|s_t)\right]\\
\end{aligned}
$$

- 第 2 步的含义是 **一条完整轨迹上所有时间步梯度贡献之和的期望值**（随机采样多个轨迹然后取平均）

- 第 3 步的含义是 **任意单个时间步的期望梯度贡献**（随机采样多个 state-action pair 然后取平均）

- 观察第 2 步，在给定时间步 $t$ 的期望中，内部的表达式仅依赖于该时刻的状态 $s_t$、动作 $a_t$ 以及由其决定的优势函数 $A(s_t,a_t)$，

  因此对完整轨迹 $\tau$ 求期望，再去看其中的第 $t$ 个元素，等价于直接对在策略 $π_{\theta_{old}}$ 下遇到的所有状态-动作对 $(s,a)$ 求期望（与状态价值所对应，最优策略时应为最优状态价值）

> 我认为，PPO 的 motivation 是将 TRPO 中的 KL 散度约束直接替换为 clip，并不涉及 sequence-level 到 token-level 的重要性采样这一步，对于这一步在 policy gradient 的引入应该在 Actor-Critic 中将优势函数取 TD Error 得到（本质上也是为了降低方差）；也不涉及将整个轨迹的期望拆分为单个 state-action pair 这一步，对于这一步应该是 TRPO 的独特处理方式导致的。但巧合的是这里完成了逻辑的闭环

重要性采样使得梯度估计无偏，clip 是在目标函数层面

在大模型的 RL 中，PPO 算法如下
$$
\begin{aligned}
\nabla_\theta J_{P P O}(\theta)

&=\mathbb{E}_{q \sim \mathcal{D}, o \sim \pi_{\theta_{o l d}}(O | q)}\left[\frac{1}{|o|} \sum_{t=1}^{|o|} \frac{\pi_\theta\left(o_t | q, o_{<t}\right)}{\pi_{\theta_{o l d}}\left(o_t | q, o_{<t}\right)} \hat{A}_t\cdot \nabla_\theta \log \pi_\theta\left(o_t|q, o_{<t}\right)\right]\\
\end{aligned}
$$



## Reference

- [重要性采样(Importance Sampling) - 知乎](https://zhuanlan.zhihu.com/p/695130713)
- [如何理解 RL Off-Policy 优化中的重要性采样？ - 知乎](https://zhuanlan.zhihu.com/p/1929146355609219788)