# 最优状态价值与最优贝尔曼方程

### 3.1 最优状态价值与最优策略

- 考虑两个给定的策略 $\pi_1,\pi_2$，若 **对所有的状态**（$\forall s\in \mathcal{S}$），**$\pi_1$ 的状态价值都大于等于 **$\pi_2$，即 $v_{\pi_1}(s)\geqslant v_{\pi_2}(s)$，则称策略 $\pi_1$ 优于策略 $\pi_2$。相应的，若某个策略优于其他所有策略，则称该策略为最优的

### 3.2 贝尔曼最优方程（BOE）

- **通过解决贝尔曼最优方程，我们可以获得最优策略与最优状态价值**，是一个非线性方程组

#### 3.2.1 等式形式

最优策略可能有很多个，但是其状态价值函数都是相同的，称之为最优状态价值函数：
$$
\begin{align}
	v(s)&= \max\limits_{\pi(s)\in\Pi(s)}v(s) \\
	&= \max\limits_{\pi(s)\in\Pi(s)}\sum\limits_{a\in\mathcal{A}}\pi(a|s)\left[ \sum\limits_{r\in\mathcal{R}}p(r|s,a)r+\gamma \sum\limits_{s'\in\mathcal{S}}p(s'|s,a)v(s')\right]\\
    &= \max\limits_{\pi(s)\in\Pi(s)}\sum\limits_{a\in\mathcal{A}}\pi(a|s)q(s,a)
\end{align}
$$

$$
\begin{align}
	q(s,a)&= \max\limits_{\pi(s)\in\Pi(s)}q(s,a) \\
	&= \max\limits_{\pi(s)\in\Pi(s)}\left[ \sum\limits_{r\in\mathcal{R}}p(r|s,a)r+\gamma \sum\limits_{s'\in\mathcal{S}}p(s'|s,a)v(s')\right]
\end{align}
$$

注意，这里有
$$
\sum_{a\in\mathcal{A}}\pi(a|s)q(s|a)\leqslant \sum_{a\in\mathcal{A}}\pi(a|s)\max_{a\in\mathcal{A}}q(s,a)=\max_{a\in\mathcal{A}}q(s,a)
$$
当且仅当
$$
\pi(a|s)=\begin{cases}
1,\quad & a=a^*\\
0,\quad & a\neq a^*
\end{cases}
$$
因此，**最优策略选择的动作，其动作价值都是最高的**

下面将贝尔曼最优方程用动作价值表示：
$$
\begin{align}
	q(s,a)&= \max\limits_{a\in\mathcal{A}(s)}q(s,a) \\
	&= \max\limits_{a\in\mathcal{A}(s)}\left[ \sum\limits_{r\in\mathcal{R}}p(r|s,a)r+\gamma \sum\limits_{s'\in\mathcal{S}}p(s'|s,a)v(s')\right]
\end{align}
$$
所以
$$
\max_{a\in\mathcal{A}(s)}q(s,a)=\max\limits_{a\in\mathcal{A}(s)}\left[ \sum\limits_{r\in\mathcal{R}}p(r|s,a)r+\gamma \sum\limits_{s'\in\mathcal{S}}p(s'|s,a)\max_{a\in\mathcal{A}(s')}q(s',a)\right]
$$
即
$$
q(s,a)= \sum\limits_{r\in\mathcal{R}}p(r|s,a)r+\gamma \sum\limits_{s'\in\mathcal{S}}p(s'|s,a)\max_{a\in\mathcal{A}(s')}q(s',a)=\mathbb{E}\left[ R_{t+1}+\gamma \max _a q\left(S_{t+1}, a\right) \mid S_t=s, A_t=a \right]
$$

#### 3.2.2 矩阵形式

$$
v=\max\limits_{\pi\in \Pi}(r_{\pi}+\gamma P_\pi v)=f(v)
$$

### 3.3 BOE 求解最优策略

> 压缩映射：
>
> 设 $(X,d)$ 是一个完备度量空间，一个映射 $T:X\to X$ 被称为一个 **压缩映射**，如果存在一个常数 $k\in[0,1)$，使得对于任意的 $x,y\in X$，都满足：
> $$
> d(T(x),T(y))≤k⋅d(x,y)
> $$
> $k<1$ 被称为压缩系数
>
> 压缩映射原理（Contraction mapping theorem）：
>
> 设 $(X,d)$ 是一个非空的完备度量空间，$T:X\to X$ 为一个压缩映射，那么 $T$ 恰有一个不动点 $x^*\in X$，使得 $T(x^∗)=x^∗$。此外，对于空间中任意一个初始点 $x_0\in X$，通过迭代序列 $x_{n+1}=T(x_n)$，可以收敛到不动点 $x^∗$，即：
> $$
> \lim_{n\to\infty}x_n=x^∗
> $$

> 引理：$f(v)$ 为压缩映射
>
> Proof.
>
> 设 $v_1,v_2\in \mathbb{R}^{|S|},\pi_1^*=\arg\max\limits_\pi(r_\pi+\gamma P_\pi v_1),\pi_2^*=\arg\max\limits_\pi(r_\pi+\gamma P_\pi v_2)$
>
> 由定义，
> $$
> f(v_1)=\max_\pi(r_\pi+\gamma P_\pi v_1)=r_{\pi_1^*}+\gamma P_{\pi_1^*} v_1\geqslant r_{\pi_2^*}+\gamma P_{\pi_2^*} v_1\\
> f(v_2)=\max_\pi(r_\pi+\gamma P_\pi v_2)=r_{\pi_2^*}+\gamma P_{\pi_2^*} v_2\geqslant r_{\pi_1^*}+\gamma P_{\pi_1^*} v_2
> $$
> 于是，
> $$
> \begin{aligned}
> f(v_1)-f(v_2)&=r_{\pi_1^*}+\gamma P_{\pi^*_1}v_1-(r_{\pi_2^*}+\gamma P_{\pi_2^*}v_2)\\
> &\leqslant r_{\pi_1^*}+\gamma P_{\pi^*_1}v_1-(r_{\pi_1^*}+\gamma P_{\pi_1^*}v_2)\\
> &=\gamma P_{\pi_1^*}(v_1-v_2)
> \end{aligned}
> $$
> 同理，有 $f(v_2)-f(v_1)\leqslant P_{\pi_2^*}(v_2-v_1)$，于是有
> $$
> \gamma P_{\pi_2^*}(v_1-v_2)\leqslant f(v_1)-f(v_2)\leqslant \gamma P_{\pi_1^*}(v_2-v_1)
> $$
> 令 $z=\max\lbrace |\gamma P_{\pi_2^*}(v_1-v_2)|,|\gamma P_{\pi_1^*}(v_1-v_2)|\rbrace\in \mathbb{R}^S$，易知 $z\geqslant 0$，所以
> $$
> -z\leqslant \gamma P_{\pi_2^*}(v_1-v_2)\leqslant f(v_1)-f(v_2)\leqslant \gamma P_{\pi_1^*}(v_2-v_1)\leqslant z
> $$
> 即 $|f(v_1)-f(v_2)|\leqslant z$，有 $||f(v_1)-f(v_2)||_{\infty}\leqslant ||z||_{\infty}$
>
> 又设 $z_i$ 为向量 $z$ 的第 $i$ 行，$p_i^T,q_i^T$ 分别为 $P_{\pi_1^*},P_{\pi_2^*}$ 的第 $i$ 行，有
> $$
> z_i=\max\lbrace \gamma |p_i^T(v_1-v_2)|,\gamma|q_i^T(v_1-v_2)|\rbrace
> $$
> 因为 $p_i,q_i$ 中元素都是非负的，且其和为 1，则
>
> $$
> |p_i^T(v_1-v_2)|\leqslant |p_i^T||v_1-v_2|\leqslant||v_1-v_2||_{\infty}\\
> |q_i^T(v_1-v_2)|\leqslant |q_i^T||v_1-v_2|\leqslant||v_1-v_2||_{\infty}
> $$
> 所以 $z_i\leqslant \gamma||v_1-v_2||_{\infty}$，有 $||z||_{\infty}=\max\limits_i|z_i|\leqslant \gamma||v_1-v_2||_{\infty}$
>
> 由上面推理得知，$||f(v_1)-f(v_2)||_{\infty}\leqslant ||z||_{\infty}\leqslant \gamma||v_1-v_2||_{\infty}$，得证

由压缩映射原理知，$BOE:v=f(v)=\max\limits_{\pi\in \Pi}(r_\pi+\gamma P_\pi v)$，总存在唯一的解 $v^*$，并且可以由迭代法计算得出
$$
v_{k+1}=f(v_k)=v=\max\limits_{\pi\in \Pi}(r_\pi+\gamma P_\pi v_k),\quad k=0,1,2,\cdots
$$
设置初值为 $v_0$，$v_k$ 以指数的收敛速度收敛于 $v^*$，而当我们已知 $v^*$ 后，可得最优策略 $\pi^*=\arg \max\limits_{\pi\in\Pi}(r_\pi+\gamma P_\pi v^*)$

带回方程可得 $v^*=r_{\pi^*}+\gamma P_{\pi^*}v^*$，可以看出 $BOE$ 就是确定了最优策略 $\pi^*$ 的贝尔曼方程

> 引理：对于任意策略 $\pi$，都有 $v^*=v_{\pi^*}\geqslant v_\pi$ （证明 $v^*,\pi^*$ 的最优性）
>
> Proof.
>
> 对于任意策略 $\pi$，有 $v_\pi=r_\pi+\gamma P_\pi v_\pi$，而 $v^*=\max\limits_\pi(r_\pi+\gamma P_\pi v^*)=r_{\pi^*}+\gamma P_{\pi^*}v^*\geqslant r_\pi+\gamma P_\pi v^*$
>
> 因此有 
> $$
> v^*-v_\pi\geqslant (r_\pi+\gamma P_\pi v^*)-(r_\pi+\gamma P_\pi v_\pi)=\gamma P_\pi(v^*-v_\pi)\geqslant \gamma^2 P_\pi^2(v^*-v_\pi)\geqslant \cdots\geqslant \gamma^n P_\pi^n(v^*-v_\pi)
> $$
> 同时趋近于无穷得证

### 3.4 贪婪最优策略（greedy optimal policy）

对于任意 $s\in\mathcal{S}$，确定性贪婪策略是解决 $BOE$ 的最优策略：
$$
\pi^*(a|s)=\begin{cases}
	1,\quad& a=a^*(s)\\
	0,\quad& a\neq a^*(s)
\end{cases}
$$
其中，$a^*(s)=\arg\max\limits_{a}q^*(s,a)=\arg\max\limits_{a}\left[\sum\limits_{r\in\mathcal{R}}p(r|s,a)r+\gamma \sum\limits_{s'\in\mathcal{S}}p(s'|s,a)v^*(s')\right]$，代表在状态 $s$ 下动作价值最大的动作 $a^*$

> Proof.
>
> 因为
> $$
> \pi^*(s)=\arg\max\limits_{\pi\in\Pi}\sum_{a\in\mathcal{A}}\pi(a|s)\left(\sum_{r\in\mathcal{R}}p(r|s,a)r+\gamma\sum_{s'\in\mathcal{S}}p(s'|s,a)p(s'|s)v^*(s')\right)=\arg\max\limits_{\pi\in\Pi}\sum_{a\in\mathcal{A}}\pi(a|s)q^*(s,a)
> $$
> 所以当选择动作价值最高的动作的策略为最优策略

### 3.5 最优策略的性质

- 尽管 $v^*$ 的值是唯一的，但是最优策略 $\pi^*$ 并不一定是唯一的
- 最优策略有可能是确定的，也有可能是随机的，但是由于 greedy policy 的存在，一定可以找到一个最优的确定的策略

### 3.5 影响最优策略的因素

- immediate reward $r$：奖励线性变换后最优策略不变 
- discount rate $\gamma$：越小受到之前的影响就越小，模型就越短视，只在乎最近几次 action 获得的 return
- system model $p(s'|s,a),p(r|s,a)$