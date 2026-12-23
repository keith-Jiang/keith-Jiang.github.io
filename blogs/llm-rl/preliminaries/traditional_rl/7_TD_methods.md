# 时序差分算法（Temporal-Difference Methods）

- 应用 RM 算法求解各种贝尔曼方程，便得到了 TD learning

### 7.1 状态价值的 TD learning

#### 7.1.1 算法说明

对于给定策略 $\pi$，我们的目标是估计任意状态 $s\in \mathcal{S}$ 的状态价值 $v_\pi(s)$。假设有经验采样 $(s_0,r_1,s_1,\cdots,s_t,r_{t+1},s_{t+1},\cdots)$，于是可以估计状态价值：
$$
\begin{aligned}
	v_{t+1}(s_t)&=v_t\left(s_t\right)-\alpha_t\left(s_t\right)\left[v_t\left(s_t\right)-\left(r_{t+1}+\gamma v_t\left(s_{t+1}\right)\right)\right]\\
	v_{t+1}(s)&=v_t(s)\quad \forall\ s\neq s_t
\end{aligned}
$$
其中，$\alpha_t(s_t)$ 为学习率，$v_t(s_t)$ 是对 $v_\pi(s_t)$ 的估计，即在时间步 $t$，只有 visited state $s_t$ 进行了更新，其他不变

> 状态价值的贝尔曼方程的期望形式为 $v_\pi(s)=\mathbb{E}_\pi[R_{t+1}+\gamma v_\pi(S_{t+1})|S_t=s]$
> 
> 下面我们 **通过 RM 算法求解贝尔曼方程，进而得到 TD 算法**：
> 
> - 对于状态 $s_t$，令 $g(v_\pi(s_t))=v_\pi(s_t)-\mathbb{E}_\pi[R_{t+1}+\gamma v_\pi(S_{t+1})|S_t=s]$，则上式转化为 $g(v_\pi(s_t))=0$
>- 当我们获得 $r_{t+1},s_{t+1}$ 时，我们有
> 
>$$
> \begin{aligned}
> \tilde{g}\left(v_\pi\left(s_t\right)\right)= & v_\pi\left(s_t\right)-\left[r_{t+1}+\gamma v_\pi\left(s_{t+1}\right)\right] \\
>= & \underbrace{\left(v_\pi\left(s_t\right)-\mathbb{E}_\pi\left[R_{t+1}+\gamma v_\pi\left(S_{t+1}\right) | S_t=s_t\right]\right)}_{g\left(v_\pi\left(s_t\right)\right)} \\
> & +\underbrace{\left(\mathbb{E}_\pi\left[R_{t+1}+\gamma v_\pi\left(S_{t+1}\right)|S_t=s_t\right]-\left[r_{t+1}+\gamma v_\pi\left(s_{t+1}\right)\right]\right)}_\eta\\
> = & g(v_\pi(s_t))+\eta
> \end{aligned}
> $$
> 
> - 利用 RM 算法可得
>   $$
>   \begin{aligned}
>    v_{t+1}(s_t) & =v_t(s_t)-\alpha_t(s_t) \tilde{g}(v_t(s_t)) \\
>   & =v_t(s_t)-\alpha_t(s_t)\left[v_t(s_t)-\left(r_{t+1}+\gamma v_\pi(s_{t+1})\right)\right]
>   \end{aligned}
>   $$
> 
> 其中 $v_t(s_t)$ 为 $v_\pi(s_t)$ 在时间步 $t$ 的估计值，$\alpha_t(s_t)$ 为学习率
> 
> 这里右式中为 $v_\pi$，而 TD 算法中为 $v_t$，这是因为上个式子是在已知其他状态的动作价值上计算的；而如果要估计所有状态的动作价值，就需要将 $v_\pi$ 替换为 $v_t$

TD 算法具体可描述为：
$$
\underbrace{v_{t+1}(s_t)}_{\text {new estimate }}=\underbrace{v_t(s_t)}_{\text {current estimate }}-\alpha_t(s_t)[\overbrace{v_t(s_t)-(\underbrace{r_{t+1}+\gamma v_t(s_{t+1})}_{\text {TD target } \bar{v}_t})}^{\mathrm{TD} \text { error } \delta_t}],
$$

- TD target 的 target 解释：

$$
\begin{aligned}
\delta_t&=v_{t+1}\left(s_t\right)-\bar{v}_t \\
& =\left[v_t\left(s_t\right)-\bar{v}_t\right]-\alpha_t\left(s_t\right)\left[v_t\left(s_t\right)-\bar{v}_t\right] \\
& =\left[1-\alpha_t\left(s_t\right)\right]\left[v_t\left(s_t\right)-\bar{v}_t\right] .
\end{aligned}
$$

取绝对值：
$$
|v_{t+1}(s_t)-\bar{v_t}|=|1-\alpha_t(s_t)|\cdot|v_t(s_t)-\bar{v_t}|
$$
而 $1-\alpha_t(s_t)\in(0,1)$，所以 $|v_{t+1}(s_t)-\bar{v_t}|<|v_t(s_t)-\bar{v_t}|$，所以说明越来越趋近于 $\bar{v_t}$，这就是 target 的意义

- TD error 的解释：
  - $\delta_t={v_t(s_t)-(r_{t+1}+\gamma v_t(s_{t+1})})$ 反映了两个时间步 $t,t+1$ 之间的差异
  - 当状态价值估计准确时，其均值为 0，即还反映了估计值 $v_t$ 与真实状态价值 $v_\pi$ 的差异

$$
\begin{aligned}
	\mathbb{E}_\pi(\delta_t|S_t=s_t)&=\mathbb{E}_\pi[v_\pi(S_t)-(R_{t+1}+\gamma v_\pi(S_{t+1}))|S_t=s_t]\\
	&= v_\pi(s_t)-\mathbb{E}_\pi[R_{t+1}+\gamma v_\pi(S_{t+1})]\\
	&=0
\end{aligned}
$$

**TD 算法利用新获得的信息去纠正当下对于状态价值的估计 **。但是 TD 算法只能估计给定策略的状态价值，若想获得最优策略，还需要计算动作价值，然后改善策略

> 给定策略 $\pi$，有 TD 算法
> $$
> v_{t+1}(s_t)=v_t\left(s_t\right)-\alpha_t\left(s_t\right)\left[v_t\left(s_t\right)-\left(r_{t+1}+\gamma v_t\left(s_{t+1}\right)\right)\right]
> $$
> 若对任意 $s\in\mathcal{S}$ 都有 $\sum\limits_t\alpha_t(s)=\infty,\ \sum\limits_t\alpha_t^2(s)<\infty$ ，则 $v_t(s)$ 几乎必然收敛于 $v_\pi(s)$
>
> **$\alpha$ 为常数，依然收敛** 
>
> Proof.

#### 7.1.2 TD learning 与蒙特卡洛的比较

|                         TD learning                          |                         MC learning                          |
| :----------------------------------------------------------: | :----------------------------------------------------------: |
|          Online：可以在接收到一个经验样本后立即更新          |    Offline：必须等到一个完整的 episode 结束后才能进行更新    |
| Bootstrapping：更新依赖于状态/动作价值的先前估计。因此，TD学习需要一个对初始值的猜测 |   Non-Bootstrapping：直接估计状态/动作价值而不需要初始猜测   |
| Low estimation variance：因为其涉及的随机变量较少（只关注了一步状态转移）。例如，为了估计一个行动值 $q_\pi(s_t,a_t)$，Sarsa 算法只需要下一组样本：$R_{t+1}$、$S_{t+1}$、$A_{t+1}$ | High estimation variance：因为其涉及的随机变量更多（每一步的状态转移都有不确定性）。例如，为了估计 $q_\pi(s_t,a_t)$，我们需要 $R_{t+1}+\gamma R_{t+2}+\gamma^2R_{t+3}+\cdots$ 等一系列样本。假设每个episode 的长度为 $L$，每个状态有 $\lvert A\rvert$ 个行动，则可能有 $\lvert A\rvert^L$ 个遵循 soft policy 的 episode |
| biased：用一个估计值（下一个状态的价值）来代替后面所有未来的真实奖励，但由于这个估计值本身可能是不准确的，就会引入偏差 | unbiased：其更新是基于完整的 return，即从当前状态到整个 episode 结束的所有实际奖励的累积。这个回报是真实值的无偏估计，因为它完全依赖于环境中实际发生的事情，而不是任何估计值 |

### 7.2 动作价值的 TD learning：Sarsa

#### 7.2.1 算法说明

给定策略 $\pi$，我们的目标是估计其动作价值 $q_\pi(s_t,a_t)$。假设有经验采样 $(s_0,a_0,r_1,s_1,a_1,\cdots,s_t,a_t,r_{t+1},s_{t+1},a_{t+1},\cdots)$，于是可以应用 Sarsa 算法估计动作价值：
$$
\begin{aligned}
	q_{t+1}(s_t,a_t)&=q_t\left(s_t,a_t\right)-\alpha_t\left(s_t,a_t\right)\left[q_t\left(s_t,a_t\right)-\left(r_{t+1}+\gamma q_t\left(s_{t+1},a_{t+1}\right)\right)\right]\\
	q_{t+1}(s,a)&=q_t(s,a)\quad \forall (s,a)\neq (s_t,a_t)
\end{aligned}
$$
其中，$\alpha_t(s_t,a_t)$ 为学习率，$q_t(s_t,a_t)$ 是对 $q_\pi(s_t,a_t)$ 的估计值

- Sarsa 算法名称的来源：算法的每次迭代需要 $(s_t,a_t,r_{t+1},s_{t+1},a_{t+1})$，Sarsa 是 state-action-reward-state-action 的缩写

因为 $q_\pi(s)=\mathbb{E}_\pi[R+\gamma q_\pi(S',A')|s,a]$，这是动作价值的贝尔曼方程形式，所以再次利用 RM 算法可得 Sarsa 算法

<img src="3.3.0.7_TD_methods.assets/a19c75a38f3673f77e929727c3cda76.jpg" alt="a19c75a38f3673f77e929727c3cda76" style="zoom:67%;" />

在 Sarsa 算法中，我们并没有计算所有状态的最优策略，而是固定 start 与 end，找到连接两者的最优策略。然而，因为如此，所以我们得到的策略可能是局部最优（locally optimal）而不是全局最优（globally optimal）的S

> 这里是先从 $\pi_\theta$ 中取数据，然后再进行更新，所以是 on-policy；而 off-policy 是先更新，然后用旧数据更新 $\pi_\theta$

<img src="3.3.0.7_TD_methods.assets/image-20250910115947206.png" alt="image-20250910115947206" style="zoom:80%;" />

#### 7.2.3 n-step Sarsa

类似于 truncated policy iteration，从中间截断，然后 bootstrapping 求解动作价值
$$
\begin{aligned}
\text{Sarsa} \leftarrow \quad G_t^{(1)} &= R_{t+1} + \gamma q_{\pi}(S_{t+1}, A_{t+1}),\\
G_t^{(2)} &= R_{t+1} + \gamma R_{t+2} + \gamma^2 q_{\pi}(S_{t+2}, A_{t+2}),\\
&\vdots\\
\text{n-step Sarsa}  \leftarrow \quad G_t^{(n)} &= R_{t+1} + \gamma R_{t+2} +\cdots + \gamma^n q_{\pi}(S_{t+n}, A_{t+n}),\\
&\vdots\\
\text{MC} \leftarrow \quad G_t^{(\infty)} &= R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \gamma^3 R_{t+4}+\cdots
\end{aligned}
$$

- 当 $n=1$ 时，

$$
q_\pi(s,a)=\mathbb{E}_\pi[G_t^{(1)}|s,a]=\mathbb{E}[R_{t+1}+\gamma q_\pi(S_{t+1},A_{t+1})|s,a]
$$

所以用 RM 算法可得
$$
q_{t+1}(s_t,a_t)=q_t(s_t,a_t)-\alpha_t(s_t,a_t)[q_t(s_t,a_t)-(r_{t+1}+\gamma q_{t+1}(s_t,a_t))]
$$
这就是 Sarsa 算法

- 当 $n=\infty$ 时，
  $$
  q_\pi(s,a)=\mathbb{E}_\pi[G_t^{(\infty)}|s,a]=\mathbb{E}[R_{t+1}+\gamma R_{t+2}+\gamma^2 R_{t+3}+\cdots|s,a]
  $$

可得
$$
q_{t+1}(s_t,a_t)=g_t=r_{t+1}+\gamma r_{t+2}+\gamma^2 r_{t+3}+\cdots
$$
这就是 MC Basics 算法

- 当 $n=N$ 时，

$$
q_\pi(s, a)=\mathbb{E}_\pi\left[G_t^{(N)}|s, a\right]=\mathbb{E}\left[R_{t+1}+\gamma R_{t+2}+\cdots+\gamma^N q_\pi\left(S_{t+N}, A_{t+N}\right) |s, a\right]
$$

可得
$$
\begin{aligned}
q_{t+1}\left(s_t, a_t\right)= & q_t\left(s_t, a_t\right)
-\alpha_t\left(s_t, a_t\right)\left[q_t\left(s_t, a_t\right)-\left(r_{t+1}+\gamma r_{t+2}+\cdots+\gamma^n q_t\left(s_{t+n}, a_{t+n}\right)\right)\right]
\end{aligned}
$$

这就是 n-step Sarsa 算法

### 7.3 最优动作价值的 TD learning：Q-learning

#### 7.3.1 算法说明

给定一个策略，Sarsa 算法可以计算出其相应的动作价值，但是若想找到最优策略，还需要引入 policy improvement 步骤。Q-learning 对其进行优化，可以直接估计最优动作价值并找到最优策略
$$
\begin{aligned}
	q_{t+1}(s_t,a_t)&=q_t\left(s_t,a_t\right)-\alpha_t\left(s_t,a_t\right)\left[q_t\left(s_t,a_t\right)-\left(r_{t+1}+\gamma \max_{a\in\mathcal{A}(s_{t+1})}q_t\left(s_{t+1},a\right)\right)\right]\\
	q_{t+1}(s,a)&=q_t(s,a)\quad \forall (s,a)\neq (s_t,a_t)
\end{aligned}
$$
其中，$\alpha_t(s_t,a_t)$ 为学习率，$q_t(s_t,a_t)$ 是对状态-动作对 $(s_t,a_t)$ 的最优动作价值的估计

Q-learning 与 Sarsa 的区别：

- TD target：Sarsa 的为 $r_{t+1}+\gamma q_t(s_t,a_t)$，而 Q-learning 的为 $r_{t+1}+\gamma \max\limits_a q_t(s_{t+1},a)$
- 采样：给定 $(s_t,a_t)$，Sarsa 需要 $(r_{t+1},s_{t+1},a_{t+1})$，而 Q-learning 只需要 $(r_{t+1},s_{t+1})$ 

因为 $q(s,a)=\mathbb{E}_\pi[R_{t+1}+\gamma \max\limits_a q(S_{t+1},a)|S_t=s,A_t=a]$，这是动作价值的贝尔曼最优方程形式，所以再次利用 RM 算法可得 Q-learning 算法

#### 7.3.2 on-policy learning 与 off-policy learning

在每个强化学习的任务中都会有两个策略：行为策略（behavior policy）与目标策略（target policy）

- 行为策略：产生经验样本
- 目标策略：不断更新状态价值或动作价值，直到找到最优策略

当两个策略相同时，称为 **on-policy**；当两个策略不同时，称为 **off-policy**，其优点是可以通过其他 policy 产生的经验样本获得最优策略。判断二者的一个重要方法是看计算 TD target 的数据是否来自当前的策略

- Sarsa 为 on-policy：因为其更新公式必须使用来自当前策略采样得到的五元组 $(s,a,r,s',a')$
- Q-learning 为 off-policy：因为其更新公式只需要四元组 $(s,a,r,s')$，其中 $s,a$ 为已知条件，$r,s'$ 为环境交互得到，所以该四元组并不一定是当前策略采样得到的数据
- MC-learning 为 on-policy：因为为了评估策略，我们首先需要在 $\pi$ 上产生一些样本，所以 $\pi$ 为 behavior policy；然后我们根据获得的样本去更新它，所以它也是 target policy，得证

<img src="3.3.0.7_TD_methods.assets/image-20250910130423587.png" alt="image-20250910130423587" style="zoom:80%;" />

<img src="3.3.0.7_TD_methods.assets/image-20250910130434661.png" alt="image-20250910130434661" style="zoom:80%;" />

#### 7.3.3 总结

- value iteration 是先选动作，然后再计算值


- policy iteration 是先利用迭代法求贝尔曼方差计算状态价值，然后再选动作


- MC Basics 是考虑 system model 未知的情况下，用蒙特卡洛模拟改善 policy evaluation 部分，跳过用 $v_\pi$ 计算 $q_\pi$ 的步骤，直接估计 $q_\pi$


- MC Exploring Starts 是在 MC Basics 的基础上考虑 episode 的复用性，继续改善 policy evaluation 部分


- MC $\varepsilon$-greedy 是在 MC Exploring Starts 的基础上，改善 policy improvement 部分，来增加 episode 的多样性（长度）

- Sarsa 是在 MC $\varepsilon$-greedy 上，改善 policy evaluation 部分，利用 TD learning 估计 $v_\pi$

- Q-learning 重构了 Sarsa 算法，从解决 BE 转换到解决 BOE

<img src="3.3.0.7_TD_methods.assets/image-20250910130402130.png" alt="image-20250910130402130" style="zoom:80%;" />	