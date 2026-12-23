# 策略梯度（Policy Gradient Methods）

在强化学习中，我们的最终目标是找到一个最优策略 $\pi^*$，使得 Agent 在该策略下与环境交互时，能够获得最大的期望累积奖励

与之前 value-based 的方法（如 Q-Learning，学习一个 $q(s,a)$ 函数来间接指导行动）不同，**policy-based 直接对策略本身进行建模和优化**。我们将策略参数化为一个函数 $\pi_\theta(a|s)$，其直接输出在状态 $s$ 下采取动作 $a$ 的概率

**我们的目标就是找到一组最优参数 $\theta^*$，来最大化目标函数 $J(\theta)$，即期望累积奖励**

### 9.1 策略梯度定理

定义目标函数 $J(\theta)$ 为一条轨迹下期望的总奖励 $R(\tau)$，其中 $\tau=(s_0,a_0,s_1,a_1,\cdots)$ ，则
$$
J(\theta)=\mathbb{E}_{\tau\sim \pi_\theta}[R(\tau)]=\int_\tau P(\tau;\theta)R(\tau){\rm d}\tau
$$
其中，$P(\tau;\theta)$ 为在策略 $\pi_\theta$ 下，轨迹 $\tau$ 发生的概率。此外还有：
$$
J(\theta)=\mathbb{E}_{\tau\sim \pi_\theta}[R(\tau)]=\mathbb{E}_{s_0\sim\rho_0,a_t\sim\pi_\theta(\cdot,s_t),s_{t+1}\sim P(\cdot|s_t,a_t)}\left[ \sum\limits_{t=0}^\infty \gamma^tr(s_t,a_t) \right]=\mathbb{E}_{s_0}[v_{\pi_\theta}(s_0)]
$$

> 以上恒等式的证明
>
> Proof.
>
> 因为一个轨迹的总奖励即为这个轨迹的总回报奖励，即
> $$
> R(\tau)=\sum\limits_{t=0}^\infty \gamma^tr(s_t,a_t) 
> $$
> 所以易知第二个等式的成立
>
> 而由状态价值的定义，
> $$
> v_{\pi_\theta}(s_0)=\mathbb{E}_\pi[G_0|S_0=s_0]=\mathbb{E}_\pi[R_1+\gamma R_2+\gamma^2 R_3+\cdots|S_0=s_0]=\mathbb{E}_{a_t\sim\pi_\theta(\cdot,s_t),s_{t+1}\sim P(\cdot|s_t,a_t)}\left[ \sum\limits_{t=0}^\infty \gamma^tr(s_t,a_t)\Big|s_0 \right]
> $$
> 所以有
> $$
> \mathbb{E}_{s_0\sim\rho_0}\left[ \mathbb{E}_{a_t\sim\pi_\theta(\cdot,s_t),s_{t+1}\sim P(\cdot|s_t,a_t)}\left[ \sum\limits_{t=0}^\infty \gamma^tr(s_t,a_t)\Big|s_0 \right] \right]=\mathbb{E}_{s_0\sim\rho_0,a_t\sim\pi_\theta(\cdot,s_t),s_{t+1}\sim P(\cdot|s_t,a_t)}\left[ \sum\limits_{t=0}^\infty \gamma^tr(s_t,a_t) \right]
> $$
> 得证，这里用到了重期望公式 $\mathbb{E}[Y]=\mathbb{E}_X[\mathbb{E}_{Y|X}[Y|X]]$

而为了用梯度上升法优化 $\theta$，我们需要计算 $J(\theta)$ 对 $\theta$​ 的梯度：
$$
\nabla_\theta J(\theta)=\nabla_\theta\int_\tau P(\tau;\theta)R(\tau){\rm d}\tau=\int_\tau \nabla_\theta P(\tau;\theta)R(\tau){\rm d}\tau=\int_\tau P(\tau;\theta)\nabla_\theta \log P(\tau;\theta)R(\tau){\rm d}\tau
$$
写回期望，为
$$
\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}[\nabla_\theta\log P(\tau;\theta)R(\tau)]
$$
然后，我们将轨迹发生的概率展开，即
$$
P(\tau;\theta)=\rho(s_0)\prod_{t=0}^{T-1}\pi_\theta(a_t|s_t)p(s_{t+1}|s_t,a_t)
$$
取对数得
$$
\log P(\tau;\theta)=\log \rho(s_0)+\sum_{t=0}^{T-1}\left(\log\pi_\theta(a_t|s_t)+\log p(s_{t+1}|s_t,a_t)\right)
$$
对其求导得
$$
\nabla_\theta\log P(\tau;\theta)=\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t|s_t)
$$
将该式代入，得到最终形式
$$
\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\left[\left(\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t|s_t)\right)R(\tau)\right]=\mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_{t=0}^{T-1}R(\tau)\nabla_\theta\log\pi_\theta(a_t|s_t)\right]
$$
直观解释为：**如果一条轨迹的总回报 $R(\tau)$ 很高，我们就沿着梯度方向更新 $\theta$，以增加该轨迹中所有动作的发生概率。反之，如果回报很低，我们就反向更新，以降低这些动作的发生概率**

### 9.2 REINFORCE 算法

在实践中，我们无法计算真实的期望值，所以我们通过蒙特卡洛模拟，采样一条轨迹 $\tau$，并用它来估计梯度，所以令
$$
\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\left[\left(\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t|s_t)\right)R(\tau)\right]\approx \sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t|s_t)G_t=\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t|s_t)\left( \sum_{t'=t}^{T-1}\gamma^{t'-t}r_{t'} \right)
$$
然而，该算法具有高方差的缺点：

- **奖励分配不公：**一个轨迹的回报 $R(\tau)$ 会被应用到该轨迹的 **所有** 动作上。即使轨迹早期有一个很好的动作，但只要后期有一个坏动作导致最终回报很低，那个好动作也会被“惩罚”
- **缺少基准：**假设所有轨迹的回报都是正的（例如在游戏中得分总是正的），那么所有动作的概率都会被提升。我们真正关心的是一个动作比“平均水平”好多少，而不是它的绝对好坏

### 9.3 价值函数

对于奖励分配不公的问题：

- 一条轨迹最终的回报很高，并不能代表这条轨迹中的每一个动作都是好的。反之亦然
- 但我们又不能完全忽视轨迹的最终回报，因为我们的最终目标是让这个回合的结果是最优的
- 所以，**在评估单步价值时，我们需要在【单步回报】和【轨迹整体回报】间找到一种平衡**

因此，我们使用 $\Psi_t$ 表示各种可行的价值函数，并替换 $R(\tau)$，则策略梯度变为
$$
\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_{t=0}^{T-1}\Psi_t\nabla_\theta\log\pi_\theta(a_t|s_t)\right]
$$

#### 9.3.1 整条轨迹的累积折扣奖励

最初，最直观的想法是使用整条轨迹的总回报来评价其中的每一个动作
$$
\Psi_t=R(\tau)=\sum\limits_{t=0}^\infty \gamma^t r_t
$$

#### 9.3.2 $t$ 时刻后的累积折扣奖励

$$
\Psi_t=\sum\limits_{t'=t}^\infty \gamma^{t'-t} r_{t'}
$$

这就是原始的 REINFORCE 算法

#### 9.3.3 引入基线

假设在单次采样生成的估计中，$t$ 时刻后的累积奖励为 $\sum\limits_{t'=t}^\infty \gamma^{t'-t} r_{t'}$，如果这个值很高，那一定证明在某个 $s_t$ 下采取某个 $a_t$ 一定好吗？

答案是否定的，因为这里的“高”是一个绝对概念，而我们更想知道的是一个 **相对概念：这个动作究竟比别的动作好多少？**于是我们引入一个只与状态 $s_t$ 相关，而与动作 $a_t$ 无关的基线函数 $b(s_t)$，即
$$
\Psi_t=\sum\limits_{t'=t}^\infty [\gamma^{t'-t} r_{t'}-b(s_t)]
$$
值得说明的是，引入基线并不会改变梯度的期望值，而最常用的基线是状态价值函数 $v(s_t)$，这表示 **只有当一个动作带来的回报高于该状态下的平均水平 $v(s_t)$ 时，我们才显著地增加这个动作的概率，从而使得学习过程更加稳定和高效**

**减去基线可以显著降低梯度的方差**

> 证明：从回报中减去一个只与状态相关的基线不会改变策略梯度的期望值，即
> $$
> \mathbb{E}\left[ \sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t|s_t)\cdot b(s_t) \right]=0
> $$
> Proof.
>
> 首先关注某个特定时间步 $t$ 时，证明 $\mathbb{E}_{s_t,a_t\sim \pi_\theta}[\nabla_\theta\log \pi_\theta(a_t|s_t)\cdot b(s_t)]=0$，如此，对所有时间步求和，其期望值自然也为零
>
> 在任意时刻 $t$，状态 $s_t$ 遵循一个由策略 $\pi_\theta$ 决定的分布 $d_{\pi_\theta}(s_t)$。在该状态下，动作 $a_t$ 由策略 $\pi_\theta(a_t|s_t)$ 决定。因此，期望可以展开为：
> $$
> \begin{aligned}
> \mathbb{E}_{s_t,a_t\sim \pi_\theta}[\nabla_\theta\log \pi_\theta(a_t|s_t)\cdot b(s_t)]
> &=\sum_{s\in\mathcal{S}}d_{\pi_\theta}(s)\sum_{a\in\mathcal{A}}\pi_\theta(a|s)[\nabla_\theta\log\pi_\theta(a|s)\cdot b(s)]\\
> &=\sum_{s\in\mathcal{S}}d_{\pi_\theta}(s)\sum_{a\in\mathcal{A}}[\nabla_\theta\pi_\theta(a|s)b(s)]\\
> &=\sum_{s\in\mathcal{S}}d_{\pi_\theta}(s)b(s)\sum_{a\in\mathcal{A}}\nabla_\theta\pi_\theta(a|s)\\
> &=\sum_{s\in\mathcal{S}}d_{\pi_\theta}(s)b(s)\nabla_\theta\left[\sum_{a\in\mathcal{A}}\pi_\theta(a|s)\right]\\
> \end{aligned}
> $$
> 而 $\sum\limits_{a\in\mathcal{A}}\pi_\theta(a|s)=1$，所以得证最后式子为 0

#### 9.3.4 动作价值函数

$$
\Psi_t=q_\pi(s_t,a_t)
$$

#### 9.3.5 优势函数

优势函数定义为：
$$
A(s,a)=q_\pi(s,a)-v_\pi(s)
$$
其中 $q_\pi(s,a),v_\pi(s)$ 分别为动作价值与状态价值。优势函数的直观意义是：**在状态 $s$ 下，采取动作 $a$ 相比于遵循当前策略的平均水平有多好？**

- $A(s,a)>0$：说明动作 $a$ 比平均动作要好，我们应该增加选择它的概率
- $A(s,a)<0$：说明动作 $a$ 比平均动作要差，我们应该降低选择它的概率

所以
$$
\Psi_t=A(s_t,a_t)
$$

#### 9.3.6 状态价值的 TD error 

因为 $q_\pi(s,a)=\mathbb{E}_\pi[R_{t+1}+\gamma v_\pi(S_{t+1})|S_t=s,A_t=a]$，而 $v_\pi(s)$ 为常值，所以 $v_\pi(s)=\mathbb{E}_\pi[v_\pi(s)]$，代入优势函数：
$$
A(s,a)=\mathbb{E}_\pi[R_{t+1}+\gamma v_\pi(S_{t+1})|S_t=s,A_t=a]-v_\pi(s)
$$
在实际中，我们对样本进行采样，得到 $(s_t,a_t,s_{t+1},a_{t+1})$，于是我们对期望进行估计，得
$$
A_t(s_t,a_t)\approx(r_{t+1}+\gamma v_\pi(s_{t+1}))-v(s_t)=\text{TD-Error}
$$
即 **TD-Error 是优势函数的一个有偏但方差较低的单样本估计**

#### 9.3.7 广义优势估计（Generalized Advantage Estimation，GAE）

A2C 使用的单步 TD-Error 作为优势估计虽然有效，但引入了偏差。而 REINFORCE 使用的蒙特卡洛方法是无偏的，但方差极高
$$
\begin{aligned}
A_t^{(1)} &= \delta_t = -v(s_t) + r_t + \gamma v(s_{t+1})\leftarrow\text{one-step TD-Error}\\
A_t^{(2)} &= \delta_t + \gamma \delta_{t+1} = -v(s_t) + r_t + \gamma r_{t+1} + \gamma^2 v(s_{t+2})\\
A_t^{(3)} &= \delta_t + \gamma \delta_{t+1} + \gamma^2 \delta_{t+2} = -v(s_t) + r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \gamma^3 v(s_{t+3})\\
&\vdots\\
A_t^{(k)} &= \sum_{l=0}^{k-1} \gamma^l \delta_{t+l} = -v(s_t) + r_t + \gamma r_{t+1} + \cdots + \gamma^{k-1} r_{t+k-1} + \gamma^k v(s_{t+k})\leftarrow\text{multi-step TD-Error}\\
&\vdots\\
A_t^{\infty} &= \sum_{l=0}^{\infty}\gamma^l\delta_{t+l}= -v(s_t) + r_t + \gamma r_{t+1} + \cdots + \gamma^{k} r_{t+k} +\cdots\leftarrow\text{MC}
\end{aligned}
$$
然而，我们无法判断哪个 $k$ 最好，所以 GAE 提出：**应用所有 $k$ 步的估计，并赋予它们不同的权重**。最合理的加权方式是：我们最相信“眼见为实”的部分，所以对步数较少的估计（如 $A_t^{(1)}$）给予最高权重；对于更遥远的未来，不确定性越大，所以给予的权重应该越低，而 **指数衰减加权平均** 是实现这一思想的完美工具
$$
\begin{aligned}
A_t^{GAE} &= (1 - \lambda) (A_t^{(1)} + \lambda A_t^{(2)} + \lambda^2 A_t^{(3)} + ...)\\
&= (1 - \lambda) (\delta_t + \lambda(\delta_t + \gamma \delta_{t+1}) + \lambda^2(\delta_t + \gamma \delta_{t+1} + \gamma^2 \delta_{t+2}) + ...)\\
&= (1 - \lambda) (\delta_t(1 + \lambda + \lambda^2 + ...) + \gamma \delta_{t+1}(\lambda + \lambda^2 + ...) + \gamma^2 \delta_{t+2}(\lambda^2 + \lambda^3 + ...) + ...)\\
&= (1 - \lambda) (\delta_t(\frac{1}{1-\lambda}) + \gamma \delta_{t+1}(\frac{\lambda}{1-\lambda}) + \gamma^2 \delta_{t+2}(\frac{\lambda^2}{1-\lambda}) + ...)\\
&= \sum_{l=0}^\infty (\gamma \lambda)^l \delta_{t+l}
\end{aligned}
$$

> 乘 $(1-\lambda)$ 保证了权重和为 1：
> $$
> \text{WeightedSum}=A_t^{(1)}+\gamma A_t^{(2)}+\gamma^2A_t^{(3)}+\cdots=\sum_{k=1}^\infty\lambda^{k-1}A_t^{(k)}
> $$
> 所以以上为加权求和，而不是加权平均，
> $$
> \text{SumOfWeights}=1+\lambda+\lambda^2+\cdots=\frac{1}{1-\lambda}
> $$
> 所以乘 $(1-\lambda)$ 后为加权平均

其中，$\lambda \in [0, 1]$ 是在 GAE 中额外引入的一个超参数

- 当 $\lambda = 0$ 时, $A_t^{GAE} = \delta_t = R_{t} + \gamma V(s_{t+1}) - V(s_t)$ 为 One-step TD-Error
- 当 $\lambda = 1$ 时, $A_t^{GAE} = \sum_{l=0}^\infty \gamma^l r_{t+l} - V(s_t)$ 为 MC

### 9.4 A2C 算法

Actor-Critic 架构采用状态价值的 TD-Error 作为优势函数，即
$$
\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_{t=0}^{T-1}\delta_t\nabla_\theta\log\pi_\theta(a_t|s_t)\right]
$$
其包含两个核心：

- Actor：

  - 角色：策略网络 $\pi_\theta(a|s)$

  - 任务：负责观察状态 $s$，并根据当前策略选择一个动作 $a$

  - 学习方式：根据 Critic 给出的“评分”（即优势函数、TD-Error）来更新自己的参数 $\theta$，以使好的动作出现的概率更高，坏的动作出现的概率更低

- Critic：

  - 角色：价值网络 $V_\varphi(s)$

  - 任务：负责评价 Actor 在状态 $s$ 下的表现有多好，即估计状态价值 $v_\pi(s)$，不直接选择动作

  - 学习方式：通过观察环境的真实奖励 $r$ 和下一个状态 $s'$ 来学习，目标是让自己的价值估计越来越接近真实的回报

### 9.5 TRPO

A2C 算法对超参数极为敏感，实际应用中会出现训练不稳定的情况

TRPO 是在目标函数引入了重要性采样

TRPO 的核心思想是：我们希望最大化策略性能，但要 **加一个约束**，即每次更新后的新策略 $\pi_{\theta_{new}}$ 不能与旧策略 $\pi_{\theta_{old}}$ “偏离太远”，这个“区域”就是所谓的 **信任区域（Trust Region）**

TRPO的优化目标可以表示为：
$$
\max_{\theta} \quad \mathbb{E}\left[ \frac{\pi_{\theta}(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)} A_t \right] \\
\text{subject to} \quad \mathbb{E}[\text{KL}(\pi_{\theta_{old}}(\cdot|s_t)||\pi_{\theta}(\cdot|s_t))] \leq \delta
$$
TRPO的性能非常稳定，但它的主要缺点是**计算极其复杂**

### 9.6 PPO

PPO 通过裁剪实现了软约束

首先，我们需要两个策略网络：

1. **当前策略 $\pi_\theta(a|s)$：**我们正在训练和更新的 Actor 网络
2. **旧策略 $\pi_{\theta_{old}}(a|s)$：**执行更新前，我们保存一份当前策略的参数，作为“旧”策略，用于计算变化幅度

PPO 的目标函数是：
$$
J(\theta)=\mathbb{E}\left[\min\left(\frac{\pi_{\theta}(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)} A_t(s_t,a_t) ,\text{clip}\left(\frac{\pi_{\theta}(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)},1−\varepsilon,1+\varepsilon\right)A_t(s_t,a_t)\right)\right]
$$
其中，

- $A^t$ 为优势函数，其由 Critic 网络与广义优势估计得到

- $\dfrac{\pi_{\theta}(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}>1$ ：新策略更倾向于采取这个动作，反之不太倾向于采取这个动作

- $\text{clip}(f(\theta),1−\varepsilon,1+\varepsilon)$ ：这是一个“裁剪”函数，它会将函数 $f(\theta)$ 强行限制在 $[1−\varepsilon,1+\varepsilon]$ 这个区间内

- 当 ${A}_t > 0$（好动作）：

  - 目标变为 $\min\left(\dfrac{\pi_{\theta}(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)} {A}_t, (1+\varepsilon){A}_t\right)$

  - 我们希望通过增大 $\dfrac{\pi_{\theta}(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$ 来最大化这个目标（即提高好动作的概率）

  - 但是，由于 min 函数的存在，当 $\dfrac{\pi_{\theta}(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$ 增大到超过 $1+\varepsilon$ 时, 目标函数的值将被“裁剪”在 $(1+\varepsilon){A}_t$, 不会再继续增大了

- 当 ${A}_t < 0$（坏动作）：

  - 目标变为 $\min\left(\dfrac{\pi_{\theta}(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)} {A}_t, (1-\varepsilon){A}_t\right)$

  - 我们希望通过减小 $\dfrac{\pi_{\theta}(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$ 来最大化这个目标（即让负数更接近0）

  - 但是，当 $\dfrac{\pi_{\theta}(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$ 减小到低于 $1-\varepsilon$ 时, 目标函数的值将被“裁剪”在 $(1-\varepsilon){A}_t$

> 假设我们想计算一个函数 $f(x)$ 在分布 $p(x)$ 下的期望 $\mathbb{E}_{x\sim p}[f(x)]$，但我们只有从另一个分布 $q(x)$ 中采样的样本 $x_i$​，则有重要性采样：
> $$
> \mathbb{E}_{x\sim p}[f(x)] = \int p(x)f(x)dx = \int q(x) \frac{p(x)}{q(x)} f(x)dx = \mathbb{E}_{x\sim q} \left[ \frac{p(x)}{q(x)} f(x) \right]
> $$
> 其中，$\dfrac{p(x)}{q(x)}$ 重要性权重（Importance Weight），它修正了由于采样分布与目标分布不匹配所带来的偏差
>
> 在 PPO 中，这个权重正是我们上面提到的 $\dfrac{\pi_{\theta}(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$，这里的 $\pi_\theta$ 相当于目标分布 $p$，而 $\pi_{\theta_{old}}$ 相当于采样分布 $q$ 。PPO 正是利用重要性采样，才得以使用旧策略采集的数据来优化新策略，从而可以使用同一批数据进行多次迭代更新，极大地提高了数据利用率
>
> **注意**：重要性采样有一个前提，即两个分布不能相差太远。如果 $p,q$ 差异巨大，重要性权重的方差会变得非常大，导致估计结果极不稳定

