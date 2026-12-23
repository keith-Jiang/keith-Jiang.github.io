# 随机近似算法（Stochastic Approximation）

- 指一大类求根和优化问题的随机迭代算法，与许多其他求根算法相比，SA 的强大之处在于它无需知道目标函数的表达式或其导数

### 6.1 均值估计

令
$$
w_{k+1}=\dfrac{1}{k}\sum\limits_{i=1}^kx_i
$$
因此，$w_{k}=\dfrac{1}{k-1}\sum\limits_{i=1}^{k-1}x_i$，我们得到增量算法：
$$
w_{k+1}=\dfrac{1}{k}\sum\limits_{i=1}^kx_i=\dfrac{1}{k}\sum\limits_{i=1}^{k-1}x_i+x_k=\dfrac{1}{k}((k-1)w_k+x_k)=w_k-\dfrac{1}{k}(w_k-x_k)
$$
于是，原本计算一次均值需要调用所有 $x_i$，现在只需要调用一次 $x_i$ 、一次 $w_i$ ，极大提高了计算效率

考虑更通用的情况：
$$
w_{k+1}=w_k+\alpha_k(w_k-x_k)
$$

其中 $\alpha_k>0$，即当 $k\to\infty$ 时，$w_k\to \mathbb{E}[X]$

### 6.2 Robbins-Monro 算法

> 随机梯度下降是特殊的 RM 算法

假定我们想要找到如下等式的根：
$$
g(w)=0
$$
其中，$g:\mathbb{R}\to \mathbb{R}$，$w\in \mathbb{R}$ 是要求解的根。该问题常常会遇到，如 $\nabla_wJ(w)=g(w)=0$，此外若 $g(w)=c$，则可令 $h(w)=g(w)-c=0$ 。但若 $g$ 未知，应该如何求解（例如黑盒问题，神经网络）？但是，我们能得到 $g(w)$ 的噪声观测
$$
\tilde{g}(w,\eta)=g(w)+\eta
$$
其中，$\eta\in\mathbb{R}$ 为观测误差，分布未知

<img src="3.3.0.6_stochastic_approximation.assets/image-20250902142901144.png" alt="image-20250902142901144" style="zoom:80%;" />

RM 算法可以解决 $g(w)=0$ 如下
$$
w_{k+1}=w_k-a_k \tilde{g}\left(w_k, \eta_k\right), \quad k=1,2,3 \ldots
$$
其中，$w_k$ 是第 $k$ 次对根的估计；$\tilde{g}\left(w_k, \eta_k\right)=g(w_k)+\eta_k$ 是第 $k$ 次的噪声观测，$a_k \in \mathbb{R}^+$。显然该算法不依赖于模型 $g$，而是依赖于数据：输入序列 ${w_k}$，噪声序列 $\tilde{g}(w_k,\eta_k)$

> 由 Robbins-Monro 算法可知，有
> $$
> w_{k+1}=w_k-a_k \tilde{g}\left(w_k, \eta_k\right), \quad k=1,2,3 \ldots
> $$
> 若
>
> - $0<c_1\leqslant\nabla_wg(w)\leqslant c_2\ for\ all\ w$
>
> - $\sum\limits_{k=1}^{\infty}a_k=\infty,\ \sum\limits_{k=1}^{\infty}a_k^2<\infty$
>
> - $E[\eta_k|\mathcal{H}_k]=0,\ E[\eta_k^2|\mathcal{H}_k]<\infty$
>
> 其中 $\mathcal{H}_k=\lbrace w_k,w_{k−1},\cdots\rbrace$，则有 $w_k$ 几乎处处收敛（almost surely converge）于 $g(w^*)=0$ 的根 $w^*$

- 第一个条件：$0<c_1\leqslant\nabla_w g(w)$ 限制了 $g(w)$ 是单调递增的，而 $g:\mathbb{R}\to\mathbb{R}$ ，所以 $g(w)=0$ 的根是存在且唯一的；右侧的不等号说明需要梯度存在上界

  - 若 $g(w)$ 单调递减，则 $-g(w)$ 单调递增；$g(w)=\nabla_w J(w)$ 单调递增也说明 $J(w)$ 是凸的

- 第二个条件：限制了 $a_k\to 0$，但是收敛速度不能过快，使得其对于任意初值都能收敛到最优解

  - 因为 $a_k\to 0$，而
    $$
    w_{k+1}-w_k=-a_k \tilde{g}\left(w_k, \eta_k\right)
    $$
    所以 $a_k\tilde{g}(w_k,\eta_k)\to 0$，所以 $w_{k+1}-w_k\to 0$，即当 $k\to\infty$ 时，$w_{k+1},w_k$ 足够接近。若 $a_k$ 不收敛，则当 $k\to\infty$ 时 $w_k$ 仍然波动

  - 有 $w_2-w_1=a_1\tilde{g}(w_1,\eta_1),w_3-w_2=a_2\tilde{g}(w_2,\eta_2),\cdots$，所以
    $$
    w_1-w_{\infty}=\sum_{k=1}^\infty a_k\tilde{g}(w_k,\eta_k)
    $$
    若 $\sum\limits_{k=1}^{\infty}a_k<\infty$，则 $|\sum\limits_{k=1}^{\infty}a_k\tilde{g}(w_k,\eta_k)|$​ 也是有界的，所以
    $$
    |w_1-w_{\infty}|=\left|\sum_{k=1}^\infty a_k\tilde{g}(w_k,\eta_k)\right|\leqslant b
    $$
    若我们选定的初始值 $w_1$ 离得 $w^*$ 过远，即 $|w_1-w^*|>b$，则不可能有 $w_{\infty}=w^*$，矛盾，所以 $\sum\limits_{k=1}^{\infty}a_k=\infty$ 是为了从任意初值 $w_1$，都能满足收敛条件

- 第三个条件：说明了观测误差 $\eta_k$ 不一定是高斯分布，因为 $\lbrace\eta_k\rbrace$ 是独立同分布的满足 $E(\eta_k)=0,E(\eta_k^2)<\infty$ 的随机序列，而其独立于 $\mathcal{H}_k$，所以 $E[\eta_k|\mathcal{H}_k]=E(\eta_k)=0,E[\eta_k^2|\mathcal{H}_k]=E(\eta_k^2)<\infty$

#### 6.2.1 RM 算法用于均值估计

- RM 算法可以推得均值估计

我们定义
$$
g(w)=w-E(X)=0
$$
于是均值估计的问题也被转换为一个求根问题。对于给定的 $w$，我们可以得到噪声观测 $\tilde{g}=w-x$，于是
$$
\begin{aligned}
\tilde{g}(w,\eta)&=w-x\\
&=w-x+E(X)-E(X)\\
&=(w-E(X))+(E(X)-x)=g(w)+\eta
\end{aligned}
$$
其中 $\eta=\mathbb{E}(X)-x$，RM 算法为
$$
w_{k+1}=w_k-\alpha_k\tilde{g}(w_k,\eta_k)=w_k+\alpha_k(w_k-x_k)
$$
如此便推得了均值估计的式子。当 $\sum\limits_{k=1}^{\infty}\alpha_k=\infty,\sum\limits_{k=1}^{\infty}\alpha_k^2<\infty$ 以及 $\lbrace x_k\rbrace$ 独立同分布时，$w_k$ 几乎处处收敛于 $E(X)$，我们发现这个假设与 $X$ 的分布无关（$\alpha_k$ 为常数时依然成立）

此外，$\alpha_k=\dfrac{1}{k}$ 就满足以上条件，所以也验证了最开始均值估计的式子

### 6.3 Dvoretzky's theorem（德沃斯基定理）

- RM 算法是德沃斯基定理的一个特例

考虑一个随机过程
$$
\Delta_{k+1}=(1-\alpha_k)\Delta_k+\beta_k\eta_k
$$
其中，$\left\{\alpha_k\right\}_{k=1}^{\infty},\left\{\beta_k\right\}_{k=1}^{\infty},\left\{\eta_k\right\}_{k=1}^{\infty}$ 都为随机序列，对任意 $k$ 都有 $\alpha_k\geqslant 0,\beta_k\geqslant 0$ 。若以下条件成立，则 $\Delta_k$ 几乎处处收敛于 0：

- $\sum\limits_{k=1}^{\infty}\alpha_k=\infty,\sum\limits_{k=1}^{\infty}\alpha^2_k<\infty,\sum\limits_{k=1}^{\infty}\beta^2_k<\infty$ 几乎处处成立

- $E[\eta_k|\mathcal{H_k}]=0，E[\eta_k^2|\mathcal{H}_k]\leqslant C$ 几乎处处成立

其中，$\mathcal{H_k}=\left\{\Delta_k,\Delta_{k-1},\cdots,\eta_{k-1},\cdots,\alpha_{k-1},\cdots,\beta_{k-1},\cdots\right\}$

- 在 RM 算法中，$\left\{\alpha_k\right\}$是确定的；而在德沃斯基定理中，$\left\{\alpha_k\right\},\left\{\beta_k\right\}$ 是依赖 $\mathcal{H_k}$ 的随机变量
- 不再要求观测误差项 $\eta_k$ 的系数 $\beta_k$ 的收敛速度了，收敛得再快也没关系

> 均值估计可由德沃斯基定理推得
>
> Proof.
>
> 令 $w^*=\mathbb{E}[X]$，我们有均值估计 $w_{k+1}=w_k+\alpha_k(w_k-x_k)$，采用倒推：
> $$
> w_{k+1}-w^*=w_k-w^*+\alpha_k(x_k-w^*+w^*-w_k)
> $$
> 令 $\Delta=w-w^*$，则
> $$
> \begin{aligned}
> \Delta_{k+1}&=\Delta_k+\alpha_k(x_k-w^*-\Delta_k)\\
> &=(1-\alpha_k)\Delta_k+\alpha_k(x_k-w^*)\\
> &=(1-\alpha_k)\Delta_k+\alpha_k\eta_k
> \end{aligned}
> $$
> 因为 $\lbrace x_k\rbrace$ 为独立同分布的，所以若  $x_k$ 方差有限，则 $E[\eta_k|\mathcal{H_k}]=\mathbb{E}[x_k-w^*|\mathcal{H_k}]=E[x_k]-w^*=0$ 且 $E[\eta_k^2|\mathcal{H}_k]=E[x_k^2|\mathcal{H}_k]-(w^*)^2\leqslant C$，得证

### 6.4 随机梯度下降（Stochastic gradient descent）

- 随机梯度下降是 RM 算法的一个特例

考虑以下优化问题：
$$
\min_w J(w)=\mathbb{E}[f(w, X)]
$$


首先提出的算法为 **梯度下降算法（gradient descent ，GD）**：
$$
w_{k+1}=w_k-\alpha_k\nabla_w J(w_k)=w_k-\alpha_k\nabla_w\mathbb{E}[f(w_k, X)]=w_k-\alpha_k\mathbb{E}[\nabla_w f(w_k,X)]
$$
然而，此时我们需要知道 $X$ 的分布，才能通过公式计算期望，但在实际中，分布往往未知。此时可以利用蒙特卡洛思想，依靠数据近似期望，需要采样大量服从 $X$ 的独立同分布的样本 $\lbrace x_i\rbrace_{i=1}^n$ ，则 $\mathbb{E}[\nabla_w f(w_k,X)]\approx \dfrac{1}{n}\sum\limits_{i=1}^n\nabla_w f(w_k,x_i)$，这就是 **批量梯度下降算法（batch gradient descent ，BGD）**：
$$
w_{k+1}=w_k-\frac{\alpha_k}{n}\sum_{i=1}^n\nabla_w f(w_k,x_i)
$$
然而，该方法每次迭代都需要计算所有样本，计算代价太大。所以，我们使用一次采样得到的随机梯度代替真实梯度，即 BGD 中 $n=1$ ，这就是 **随机梯度下降算法（stochastic gradient descent ，SGD）**
$$
w_{k+1}=w_k-\alpha_k\nabla_w f(w_k,x_i)
$$
实际上，
$$
\begin{aligned}
\nabla_w f(w_k,x_i)&=\mathbb{E}[\nabla_w f(w_k,X)]+\left(\nabla_w f(w_k,x_i)- \mathbb{E}[\nabla_w f(w_k,X)]\right)\\
&=\mathbb{E}[\nabla_w f(w_k,X)]+\eta_k
\end{aligned}
$$
所以 SGD 算法可以写为
$$
w_{k+1}=w_k-\alpha_k\mathbb{E}[\nabla_w f(w_k,X)]-\alpha_k\eta_k
$$
可以看到，相比于 GD 算法，SGD 算法只是在其后面又加上了扰动项 $\alpha_k\eta_k$ ，而因为 $\left\{x_k\right\}$ 独立同分布，所以
$$
\mathbb{E}[\eta_k]=\mathbb{E}\left[\nabla_w f(w_k,x_k)-\mathbb{E}[\nabla_wf(w,X)] \right]=\mathbb{E}_{x_k}[\nabla_wf(w_k,x_k)]-\mathbb{E}_X[\nabla_wf(w,X)]=0
$$

此外，综合 BGD 算法与 SGD 算法，后续又有 **小批量梯度下降算法（Mini-batch gradient descent ，MBGD）**：
$$
w_{k+1}=w_k-\dfrac{\alpha_k}{m}\sum\limits_{j\in \mathcal{I}_k}\nabla_w f(w_k,x_j)
$$
通常 MBGD 算法的收敛速度要快于 SGD 算法

> 有 SGD 算法如下
> $$
> w_{k+1}=w_k-\alpha_k\nabla_w f(w_k,x_i)
> $$
> 若其满足以下条件
>
> - $0<c_1\leqslant \nabla_w^2f(w,X)\leqslant c_2$
> - $\sum\limits_{k=1}^{\infty}\alpha_k=\infty,\ \sum\limits_{k=1}^{\infty}\alpha_k^2<\infty$
> - $\lbrace x_i\rbrace_{i=1}^n$ 为独立同分布的
>
> 则 $w_k$ 几乎处处收敛于 $\nabla_w\mathbb{E}[f(w,X)]$ 的根 $w^*$ （$\alpha_k$ 可以为常数）
>
> Proof.
>
> SGD 算法是为了解决 $\min\limits_w J(w)=\mathbb{E}[f(w, X)]$，该问题也可以转换为一个求根问题，令
> $$
> g(w)=\nabla_wJ(w)=\mathbb{E}[\nabla_w f(w,X))]
> $$
> 要找到 $g(w)=0$ 的根，令 $\tilde{g}=\nabla_w f(w,x)$，所以
> $$
> \begin{aligned}
> \tilde{g}(w,\eta)&=\nabla_w f(w,x)\\
> &=\mathbb{E}[\nabla_w f(w,X)]+\left(\nabla_w f(w,x)-\mathbb{E}[\nabla_w f(w,X)]\right)
> \end{aligned}
> $$
> 所以由 RM 算法得
> $$
> w_{k+1}=w_k-\alpha_k\tilde{g}(w_k,\eta_k)=w_k-\alpha_k\nabla_w f(w_k,x_k)
> $$
>
> - 第一个条件 $\nabla_w g(w)=\nabla_w\mathbb{E}[\nabla_w f(w,X)]=\mathbb{E}[\nabla^2_wf(w,X)]$，在 RM 算法中有 $0<c_1\leqslant\nabla_wg(w)\leqslant c_2\ for\ all\ w$，所以替换可得
>
> - 第二个条件直接为 RM 算法的第二个条件
>
> - 第三个条件在 RM 算法中为 $E[\eta_k|\mathcal{H}_k]=0,\ E[\eta_k^2|\mathcal{H}_k]<\infty$，当 $\lbrace x_i\rbrace_{i=1}^n$ 独立同分布时，有 $\mathbb{E}_{x_k}[\nabla_w f(w,x_k)]=\mathbb{E}[\nabla_w f(w,X)]$，所以
>   $$
>   E[\eta_k|\mathcal{H}_k]=\mathbb{E}[\nabla_w f(w_k,x_k)-\mathbb{E}[\nabla_w f(w_k,X)]|\mathcal{H}] =0
>   $$
>   第二个小条件也易知

#### 6.4.1 SGD 算法用于均值估计

- SGD 算法可以推得均值估计

假设有以下优化问题
$$
\min_w J(w)=\mathbb{E}\left[\dfrac{1}{2}||w-X||^2\right]=\mathbb{E}[f(w,X)]
$$
所以解以上问题为
$$
\begin{aligned}
w_{k+1}&=w_k-\alpha_k\nabla_w J(w)\\
&=w_k-\alpha_k\mathbb{E}[\nabla_wf(w_k, X)]\\
&=w_k-\alpha_k\mathbb{E}[w_k-X]\\
&=w_k-\alpha_k(w_k-x_k)\qquad \text{when $X$ is unknown}
\end{aligned}
$$

此时，有 $\nabla_w \mathbb{E}\left[\dfrac{1}{2}||w-X||^2\right]=\mathbb{E}[w-X]=w-\mathbb{E}[X]=0$，即 $w^*=\mathbb{E}[X]$，为均值估计

#### 6.4.2 SGD 算法的收敛性

- 当 $||w_k-w^*||>A$ 时，SGD 算法的收敛性与 GD 算法相同；只有当 $||w_k-w^*||<\varepsilon$ 时，SGD 算法的收敛性才表现出随机性

> 设随机梯度与真实梯度的相对误差（relative error）为
> $$
> \delta_k=\frac{|\nabla_w f(w_k,x_k)-\mathbb{E}[\nabla_wf(w_k,X)]|}{\mathbb{E}[\nabla_wf(w_k,X)]}
> $$
> 而因为 $w^*$ 为最优解，所以 $\mathbb{E}[\nabla_w f(w^*,X)]=0$，所以
> $$
> \delta_k=\frac{|\nabla_w f(w_k,x_k)-\mathbb{E}[\nabla_wf(w_k,X)]|}{|\mathbb{E}[\nabla_wf(w_k,X)]-\mathbb{E}[\nabla_wf(w^*,X)]|}=\frac{|\nabla_w f(w_k,x_k)-\mathbb{E}[\nabla_wf(w_k,X)]|}{|\mathbb{E}[\nabla_w^2 f(\tilde{w}_k,X)(w_k-w^*)]|}
> $$
> 其中，$\tilde{w}_k\in [w_k,w^*]$，因为 $f$ 为凸函数所以 $\nabla_w^2f\geqslant c>0$​，所以
> $$
> |\mathbb{E}[\nabla_w^2 f(\tilde{w}_k,X)(w_k-w^*)]|=\left|\mathbb{E}[\nabla_w^2 f(\tilde{w}_k,X)\right|\left||(w_k-w^*)]\right|\geqslant c|w_k-w^*|
> $$
> 综上，相对误差
> $$
> \delta_k\leqslant \frac{|\nabla_w f(w_k,x_k)-\mathbb{E}[\nabla_wf(w_k,X)]|}{c|w_k-w^*|}
> $$
> 当 $w_k-w^*$ 时，$\delta_k$ 很小；反之变大，收敛性也就表现得更随机

<img src="3.3.0.6_stochastic_approximation.assets/image-20250910092958871.png" alt="image-20250910092958871" style="zoom:80%;" />
