# 状态价值与贝尔曼方程

### 2.1 状态价值（State Value）

已知一个 trajectory：$s_t \xrightarrow{a_t} s_{t+1},r_{t+1}\xrightarrow{a_{t+1}} s_{t+2},r_{t+2}\xrightarrow{a_{t+2}}s_{t+3},r_{t+3}\xrightarrow{a_{t+3}}\cdots$，则 discounted return 为 $G_t=r_{t+1}+\gamma r_{t+2}+\cdots$，其中 $\gamma\in(0,1)$，$s_t\in\mathcal{S},a_t\in\mathcal{A}(s_t),R_t\in\mathcal{R}(s_t,a_t)$，且他们都为随机变量

- **状态价值（函数）定义为 $v_{\pi}(s)=\mathbb{E}_\pi[G_t|S_t=s]$**，表示从状态 $s$ 出发按照策略 $\pi$ 能获得的期望回报

- **状态价值依赖于状态，因为计算的是 Agent $S_t=s$ 时的条件期望；也依赖于策略，因为 trajectory 是由策略产生的，进而影响 $G_t$**

- **状态价值可以用来衡量策略，状态价值越大，策略越好**

- $G_t$ 是一个随机变量，其随机性由策略与环境决定：

  - 策略：在状态 $S_t=s$ 时，Agent 根据策略 $\pi(a|s)$ 选择动作 $a_t$，若为随机策略，则 $a_t$ 本身就是随机的
  - 环境：在状态 $s$ 执行动作 $a$ 后，环境根据其动态特性 $p(s',r|s,a)$ 转移到下一个状态 $s_{t+1}$ 并给出奖励 $r_{t+1}$，这个转移过程也可能是随机的

  由此，可能会产生不一样的 trajectory，所以需要取期望，其中 return 为 trajectory 的总奖励值，权重为 trajectory 发生的概率

### 2.2 贝尔曼方程（Bellman Equation）

- **贝尔曼方程用于给定策略 $\pi$，求解所有状态的状态价值**，是一个线性方程组

#### 2.2.1 等式形式（elementwise form）

以下进行简要推导：$G_t=R_{t+1}+\gamma R_{t+2}+\gamma^2 R_{t+3}+\cdots=R_{t+1}+\gamma G_{t+1}$

于是，状态价值可以改写为：
$$
\begin{align}
    v_{\pi}(s)&= \mathbb{E}_\pi[G_t|S_t=s]\\
	&= \mathbb{E}_\pi[R_{t+1}+\gamma G_{t+1}|S_t=s]\\
	&= \mathbb{E}_\pi[R_{t+1}|S_t=s]+\gamma \mathbb{E}_\pi[G_{t+1}|S_t=s]
\end{align}
$$
即贝尔曼方程将一个对 **未来无限（或很长）步骤** 的复杂期望，转化为了一个只对 **未来一步** 的简单期望（立即奖励+下一步的状态价值）

我们对这两部分分别分析

> 有引理
> $$
> \mathbb{E}[X]=\sum_a \mathbb{E}[X|A=a]p(a)\\
> \mathbb{E}[X|A=a]=\sum_b\mathbb{E}[X|A=a,B=b]p(b|a)
> $$
>
> Proof 1.
>
> 这里仅对离散情况说明，连续情况同理
> $$
> \begin{aligned}
> \sum_a\mathbb{E}[X|A=a]p(a)&=\sum_a\left[\sum_xxp(x|a)p(a)\right]\\
> &=\sum_x x\left[\sum_a  p(x|a)p(a)\right]\\
> &=\sum_x xp(x)=\mathbb{E}[X]
> \end{aligned}
> $$
> Proof 2.
> $$
> \begin{aligned}
> \sum_b\mathbb{E}[X|A=a,B=b]p(b|a)&=\sum_b\left[ \sum_x xp(x|a,b)p(b|a)\right]\\
> &=\sum_x x\left[ \sum_bp(x|a,b)p(b|a)\right]\\
> &=\sum_x x\sum_bp(x,b|a)\\
> &=\sum_x xp(x|a)=\mathbb{E}[X|A=a]
> \end{aligned}
> $$

首先是第一部分，它代表了当下奖励的期望，由上面引理有：
$$
\begin{align}
    \mathbb{E}_\pi[R_{t+1}|S_t=s]&= \sum\limits_{a\in\mathcal{A}}\pi(a|s)\mathbb{E}_\pi[R_{t+1}|S_t=s,A_t=a]\\
					&= \sum\limits_{a\in\mathcal{A}}\pi(a|s)\sum\limits_{r\in\mathcal{R}}p(r|s,a)r
\end{align}
$$
其次是第二部分，它代表了未来奖励的期望，有：
$$
\begin{align}
    \mathbb{E}_\pi[G_{t+1}|S_t=s]&= \sum\limits_{s'\in\mathcal{S}}\mathbb{E}_\pi[G_{t+1}|S_t=s,S_{t+1}=s']p(s'|s)\\
					&= \sum\limits_{s'\in\mathcal{S}}\mathbb{E}_\pi[G_{t+1}|S_{t+1}=s']p(s'|s)\\
					&= \sum\limits_{s'\in\mathcal{S}}v_{\pi}(s')p(s'|s)\\
					&= \sum\limits_{s'\in\mathcal{S}}v_{\pi}(s')\sum\limits_{a\in\mathcal{A}}p(s'|s,a)\pi(a|s)
\end{align}
$$
综上，**贝尔曼方程** 为：
$$
\begin{align}
    v_{\pi}(s)&= \mathbb{E}_\pi[R_{t+1}|S_t=s]+\gamma \mathbb{E}_\pi[G_{t+1}|S_t=s]\\
    		  &= \sum\limits_{a\in\mathcal{A}}\pi(a|s)\sum\limits_{r\in\mathcal{R}}p(r|s,a)r+\gamma\sum\limits_{s'\in\mathcal{S}}v_{\pi}(s')\sum\limits_{a\in\mathcal{A}}p(s'|s,a)\pi(a|s)\\
    		  &= \sum\limits_{a\in\mathcal{A}}\pi(a|s)\left[ \sum\limits_{r\in\mathcal{R}}p(r|s,a)r+\gamma \sum\limits_{s'\in\mathcal{S}}p(s'|s,a)v_{\pi}(s')\right]
\end{align}
$$
而又有 $p(s'|s,a)=\sum\limits_{r\in\mathcal{R}}p(s',r|s,a)$、$p(r|s,a)=\sum\limits_{s'\in\mathcal{S}}p(s',r|s,a)$，所以 **贝尔曼方程** 又可以改写为：
$$
v_{\pi}(s)=\sum\limits_{a\in\mathcal{A}}\pi(a|s)\sum\limits_{s'\in\mathcal{S}}\sum\limits_{r\in\mathcal{R}}p(s',r|s,a)\left[ r+\gamma v_{\pi}(s')\right]
$$

- $\pi(a|s)$ 为给定的策略，因为状态价值可以用来评估策略，所以 **通过贝尔曼方程求解状态价值也是策略评估的过程**
- $p(r|s,a),p(s'|s,a)$ 表示环境，通过贝尔曼方程求解是一个 model-based 方法，即其需要知道环境的显性分布

#### 2.2.2 期望形式（expectation form）

第二部分还可以写为
$$
\mathbb{E}_\pi[G_{t+1}|S_t=s]=\sum\limits_{s'\in\mathcal{S}}v_{\pi}(s')p(s'|s)=\mathbb{E}_\pi[v_\pi(S_{t+1})|S_t=s]
$$
所以状态价值的贝尔曼方程的期望形式为
$$
\begin{align}
    v_{\pi}(s)&= \mathbb{E}_\pi[G_t|S_t=s]\\
	&= \mathbb{E}_\pi[R_{t+1}+\gamma G_{t+1}|S_t=s]\\
	&= \mathbb{E}_\pi[R_{t+1}|S_t=s]+\gamma \mathbb{E}_\pi[G_{t+1}|S_t=s]\\
	&= \mathbb{E}_\pi[R_{t+1}|S_t=s]+\gamma \mathbb{E}_\pi[v_\pi(S_{t+1})|S_t=s]
\end{align}
$$

#### 2.2.3 矩阵形式（matrix-vector form）

贝尔曼方程对每一个状态 $s$ 都成立，若一个马尔可夫过程有 $n$ 个状态，即 $\mathcal{S}=\lbrace s_1,\cdots, s_n\rbrace$。我们将所有的状态价值表示为一个列向量 $v_\pi=[v_\pi(s_1), \cdots,v_\pi(s_n)]^T$，将所有的奖励也表示为一个列向量 $r_\pi=[r_\pi(s_1), \cdots,r_\pi(s_n)]^T$，则贝尔曼方程矩阵形式为
$$
v_\pi=r_\pi+\gamma P_\pi v_\pi
$$

$$
\begin{bmatrix}
v(s_1) \\
v(s_2) \\
\vdots \\
v(s_n)
\end{bmatrix}
=
\begin{bmatrix}
r(s_1) \\
r(s_2) \\
\vdots \\
r(s_n)
\end{bmatrix}
+
\gamma
\begin{bmatrix}
P(s_1|s_1) & P(s_2|s_1) & \cdots & P(s_n|s_1) \\
P(s_1|s_2) & P(s_2|s_2) & \cdots & P(s_n|s_2) \\
\vdots & \vdots & \ddots & \vdots \\
P(s_1|s_n) & P(s_2|s_n) & \cdots & P(s_n|s_n)
\end{bmatrix}
\begin{bmatrix}
v(s_1) \\
v(s_2) \\
\vdots \\
v(s_n)
\end{bmatrix}
$$

其中，$P_\pi$ 为非负矩阵，且为随机矩阵（每一列的和都为 1，$P_\pi[1,\cdots, 1]^T=[1,\cdots, 1]^T$）

例如，对于 $s_1\to s_2\to s_3\to s_4\to s_1$ 的确定性策略，有：
$$
\begin{bmatrix}
v(s_1) \\
v(s_2) \\
v(s_3) \\
v(s_4)
\end{bmatrix}
=
\begin{bmatrix}
r(s_1) \\
r(s_2) \\
r(s_3) \\
r(s_4)
\end{bmatrix}
+
\gamma
\begin{bmatrix}
0 & 1 & 0 & 0 \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1 \\
1 & 0 & 0 & 0
\end{bmatrix}
\begin{bmatrix}
v(s_1) \\
v(s_2) \\
v(s_3) \\
v(s_4)
\end{bmatrix}
$$

### 2.3 通过贝尔曼方程求解状态价值

#### 2.3.1 闭式解（Closed-Form Solution）

由 $v_\pi=r_\pi+\gamma P_\pi v_\pi$，可得闭式解为
$$
v_\pi=(I-\gamma P_\pi)^{-1} r_\pi
$$
$I-\gamma P_\pi$ 有以下性质：

1. 可逆性：==还未解决==
2. $(I-\gamma P_\pi)^{-1}\geqslant I$
   - 易知，式子两边同时乘 $I-\gamma P_\pi$，因为 $\gamma\geqslant 0,p_\pi(s_i|s_j)\geqslant 0$，所以一定有 $I\geqslant  I-\gamma P_\pi$
   - 这说明 $(I-\gamma P_\pi)^{-1}$ 也为非负的，且其矩阵的值都对应大于恒等矩阵 $I$

3. 对于 $\forall\  r\geqslant 0$，有 $(I-\gamma P_\pi)^{-1}r\geqslant r\geqslant 0$ ；对于 $\forall\  r_1\geqslant r_2$，有 $(I-\gamma P_\pi)^{-1}r_1\geqslant (I-\gamma P_\pi)^{-1}r_2$ 
   - 因为由性质 2，有 $[(I-\gamma P_\pi)^{-1}-I]r\geqslant 0$，得证；后使得 $r=r_1-r_2$ 可得


#### 2.3.2 迭代法（iteration solution）

有一个状态价值序列 ${v_0,v_1,\cdots}$，我们令
$$
v_{k+1}=r_\pi+\gamma P_\pi v_k,\quad k=0,1,2,\cdots
$$
有：
$$
v_k\to v_\pi=(I-\gamma P_\pi)^{-1} r_\pi,\quad (k\to \infty)
$$

> Proof.
>
> 设 $\delta_k=v_k-v_\pi$，于是有 $v_{k+1}=\delta_{k+1}+v_\pi,v_k=\delta_k+v_\pi$ 。为证明最终的式子，我们只需证明 $\delta_k\to 0$
>
> 将上式代入原式，有
> $$
> \begin{aligned}
> \delta_{k+1}+v_\pi&=r_\pi+\gamma P_\pi(\delta_k+v_\pi)\\
> \delta_{k+1}&=-v_\pi+r_\pi+\gamma P_\pi\delta_k+\gamma P_\pi v_\pi\\
> \delta_{k+1}&=\gamma P_\pi\delta_k
> \end{aligned}
> $$
> 于是有
> $$
> \delta_{k+1}=\gamma P_\pi\delta_k=\gamma^2 P^2_\pi\delta_{k-1}=\cdots=\gamma^{k+1}P^{k+1}_\pi\delta_0
> $$
> 因为 $P_\pi$ 是非负的，且其值小于等于 1，所以有 $0\leqslant P_\pi^k\leqslant 1$ ；而 $\gamma<1$，所以当 $k\to\infty$ 时，有  $\gamma^k\to 0$，因此 $\delta_{k+1}=\gamma^{k+1}P_\pi^{k+1}\delta_0\to 0$

#### 2.3.3 样例

##### 2.3.3.1 样例 1

<img src="3.3.0.2_state_value&bellman_equation.assets/image-20250826135003390.png" alt="image-20250826135003390" style="zoom:80%;" />

- 对于 $s_1$，有 $\pi(a=a_2|s_1)=\pi(a=a_3|s_1)=0.5$，状态转移概率为 $p(s'=s_3|s_1,a_3)=p(s'=s_2|s_1,a_2)$，且 $p(r=0|s_1,a_3)=p(r=-1|s_1,a_2)=1$ 。因此，$v_\pi(s_1)=0.5[0+\gamma v_\pi(s_3)]+0.5[-1+\gamma v_\pi(s_2)]$
- 对于 $s_2$，有 $v_\pi(s_2)=1+\gamma v_\pi(s_4)$
- 对于 $s_3$，有 $v_\pi(s_3)=1+\gamma v_\pi(s_4)$
- 对于 $s_4$，有 $v_\pi(s_4)=1+\gamma v_\pi(s_4)$

写为矩阵形式有：
$$
\begin{bmatrix}
v(s_1) \\
v(s_2) \\
v(s_3) \\
v(s_4)
\end{bmatrix}
=
\begin{bmatrix}
-0.5 \\
1 \\
1 \\
1
\end{bmatrix}
+
\gamma
\begin{bmatrix}
0 & 0.5 & 0.5 & 0 \\
0 & 0 & 0 & 1 \\
0 & 0 & 0 & 1 \\
0 & 0 & 0 & 1
\end{bmatrix}
\begin{bmatrix}
v(s_1) \\
v(s_2) \\
v(s_3) \\
v(s_4)
\end{bmatrix}
$$
解得 
$$
v_\pi(s_4)=\frac{1}{1-\gamma}\\
v_\pi(s_3)=\frac{1}{1-\gamma}\\
v_\pi(s_2)=\frac{1}{1-\gamma}\\
v_\pi(s_1)=0.5[\frac{\gamma}{1-\gamma}]+0.5[-1+\frac{\gamma}{1-\gamma}]=-0.5+\frac{\gamma}{1-\gamma}
$$

##### 2.3.3.2 样例 2

<img src="3.3.0.2_state_value&bellman_equation.assets/image-20250826140516799.png" alt="image-20250826140516799" style="zoom:80%;" />

可以看到，(4,1) 与 (4,2) 的动作是不同的，但是这两个的动作价值相同

<img src="3.3.0.2_state_value&bellman_equation.assets/image-20250826140707680.png" alt="image-20250826140707680" style="zoom:80%;" />

可以看到，bad policy 的状态价值都是小于 good policy 的

### 2.4 动作价值（action value）

- **动作价值（函数）定义为：$q_{\pi}(s,a)=\mathbb{E}_\pi[G_t|S_t=s,A_t=a]=\mathbb{E}_\pi[R_{t+1}+\gamma G_{t+1}|S_t=s,A_t=a]$**，代表在状态 $s$ 下，采取动作 $a$ 后获得回报的数学期望

动作价值依赖于状态-动作对$(s,a)$，而不是单独的动作，所以严格来说，全称应该为状态-动作价值

状态价值与动作价值的关系为
$$
\begin{aligned}
\mathbb{E}_\pi[G_t|S_t=s]&=\sum_{a\in\mathcal{A} }\mathbb{E}_\pi[G_t|S_t=s,A_t=a]\pi(a|s)\\
v_{\pi}(s)&=\sum\limits_{a\in\mathcal{A}}\pi(a|s)q_{\pi}(s,a)
\end{aligned}
$$
即状态价值就是：在该状态下，所有动作的动作价值在策略 $\pi$ 下的期望

由状态价值的推导知，动作价值可以改写为：
$$
\begin{align}
    q_{\pi}(s,a)&=\sum\limits_{r\in\mathcal{R}}p(r|s,a)r+\gamma \sum\limits_{s'\in\mathcal{S}}p(s'|s,a)v_{\pi}(s')\\
    			&= \sum\limits_{s'\in\mathcal{S}}\sum\limits_{r\in\mathcal{R}}p(s',r|s,a)\left[ r+\gamma v_{\pi}(s')\right]
\end{align}
$$

用期望形式表达为
$$
q_\pi(s,a)=\mathbb{E}_\pi[R_{t+1}+\gamma v_\pi(S_{t+1})|S_t=s,A_t=a]
$$

#### 2.4.1 动作价值的贝尔曼方程的期望形式

关于动作价值的贝尔曼方程如下
$$
q_\pi(s,a)=\mathbb{E}_\pi[R_{t+1}+\gamma q_\pi(S_{t+1},A_{t+1})|S_t=s,A_t=a]
$$
推导如下：
$$
\begin{aligned}
q_\pi(s,a)&=\mathbb{E}_\pi[R_{t+1}+\gamma q_\pi(S_{t+1},A_{t+1})|S_t=s,A_t=a]\\
&=\mathbb{E}_\pi[R_{t+1}|S_t=s,A_t=a]+\gamma\mathbb{E}_\pi[q_\pi(S_{t+1},A_{t+1})|S_t=s,A_t=a]

\end{aligned}
$$

- 第一部分：它等于所有可能的奖励值 $r$ 与其出现概率 $p(r|s,a)$ 的乘积之和
  $$
  \mathbb{E}_\pi[R_{t+1}|S_t=s,A_t=a]=\sum\limits_{r\in\mathcal{R}}p(r|s,a)r
  $$
  其也可以写为：
  $$
  \mathbb{E}_\pi[R_{t+1}|S_t=s,A_t=a]=\sum\limits_{s',r}p(s',r|s,a)r
  $$

- 第二部分：要计算这个期望，我们需要考虑所有可能发生的“下一步”情况。一个完整的“下一步”包含了转移到哪个状态 $s'$，以及在新状态 $s'$ 下会采取哪个动作 $a$

  - 从 $(s,a)$ 转移到 $s'$ 的概率是 $p(s'|s,a)$
  - 在 $s'$ 采取动作 $a'$ 的概率是策略 $\pi(a'|s')$

  因此，从 $(s,a)$ 出发，下一步是 $(s',a')$ 的联合概率为 $p(s'|s,a)\pi(a'|s')$，即
  $$
  \mathbb{E}_\pi[q_\pi(S_{t+1},A_{t+1})|S_t=s,A_t=a]=\sum\limits_{s'\in \mathcal{S}}\sum\limits_{a'\in\mathcal{A}}p(s'|s,a)\pi(a'|s')q_\pi(s',a')
  $$
  而由于条件独立性，有
  $$
  \begin{aligned}
  p(s',a'|s,a)&=p(s'|s,a)p(a'|s',s,a)\\
  			&=p(s'|s,a)p(a'|s')\\
  			&=p(s'|s,a)\pi(a'|s')
  \end{aligned}
  $$

综上，
$$
q_\pi(s,a)=\sum\limits_{r\in\mathcal{R}}p(r|s,a)r+\gamma \sum\limits_{s'\in\mathcal{S}}\sum\limits_{a'\in\mathcal{A}}p(s',a'|s,a)q_{\pi}(s',a')
$$

其随机性由 policy 与 system model 决定

- policy：到达下一个状态 $S_{t+1}=s'$ 时，Agent 根据策略 $\pi(a'|s')$ 选择下一个动作 $A_{t+1}$，若为随机策略，则 $A_{t+1}$ 为随机的
- system model：在状态 $s$ 执行动作 $a$ 后，环境根据其动态特性 $p(s',r|s,a)$ 转移到下一个状态 $S_{t+1}$ 并给出奖励 $R_{t+1}$，这个转移过程也可能是随机的

#### 2.4.2 样例

以 2.3.3.1 为例：

- policy：$q_\pi(s_1,a_3)=0+\gamma v_\pi(s_3),q_\pi(s_1,a_2)=-1+\gamma v_\pi(s_2)$
- 然而，$q_\pi(s_1,a_1)=-1+\gamma v_\pi(s_1)\neq 0$ 。这说明了，**动作价值是固有属性，尽管策略不选择，动作价值仍然存在（不为 0）；此外，策略选择的动作也不代表该动作是最好的，因为策略并非最优**