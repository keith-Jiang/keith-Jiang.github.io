# 蒙特卡洛方法（Monte Carlo）

- 与前面的方法不同，蒙特卡洛方法是 **model-free** 的方法，其 **依赖于数据而不是模型（即可以未知分布 system model）**

### 5.1 MC Basic

#### 5.1.1 算法说明

model-based 时，$q_{\pi_k}$ 是基于 $v_{\pi_k}$ 与 system model 用贝尔曼方程计算而得；model-free 时，利用定义 $q_{\pi_k}=\mathbb{E}[G_t|S_t=s,A_t=a]$ 计算。蒙特卡洛估计动作价值：

1. 从一对 $(s,a)$ 出发，通过策略 $\pi_k$ 得到有限多个 episode
2. 计算每一个 episode 的 return，假设有 $n$ 个 episode，则第 $i$ 个 episode 的记作 $g^{(i)}_{\pi_k}(s,a)$
3. 此时，基于大数定律，得到 $q_{\pi_k}=\mathbb{E}[G_t|S_t=s,A_t=a]\approx\dfrac{1}{N}\sum\limits_{i=1}^Ng^{(i)}_{\pi_k}(s,a)$

用估计的 $q_{\pi_k}$ 便可以替换策略迭代中应用 $v_{\pi_k}$ 计算 $q_{\pi_k}$ 的 policy evaluation，此时就不需要计算 $v_{\pi_k}$ 了

尽管这里的动作价值不是精准计算，最终也总能得到最优动作价值与最优策略，这与截断策略迭代相似

<img src="3.3.0.5_Monte_Carlo.assets/eb6772139702c60735e79068751e5e7.jpg" alt="eb6772139702c60735e79068751e5e7" style="zoom:67%;" />

#### 5.1.1 样例

<img src="3.3.0.5_Monte_Carlo.assets/image-20250902083659880.png" alt="image-20250902083659880" style="zoom:80%;" />

对于 $s_1$，

- 从 $(s_1,a_1)$ 出发，episode 为 $s_1 \xrightarrow{a_1} s_{1}\xrightarrow{a_{1}} s_1\xrightarrow{a_1}\cdots$​，所以 return 为
  $$
  q_{\pi_0}(s_1,a_1)=-1+\gamma(-1)+\gamma^2(-1)+\cdots=\frac{-1}{1-\gamma}
  $$

- 从 $(s_1,a_2)$ 出发，episode 为 $s_1 \xrightarrow{a_2} s_{2}\xrightarrow{a_{3}} s_5\xrightarrow{a_3}s_8\xrightarrow{a_2}s_9\xrightarrow{a_5}s_9\xrightarrow{a_5}\cdots$​，所以 return 为
  $$
  q_{\pi_0}(s_1,a_2)=0+\gamma 0+\gamma^2 0+\gamma^3(1)+\gamma^4(1)+\cdots=\frac{\gamma^3}{1-\gamma}
  $$

- 从 $(s_1,a_3)$ 出发，episode 为 $s_1 \xrightarrow{a_3} s_{4}\xrightarrow{a_{2}} s_5\xrightarrow{a_3}s_8\xrightarrow{a_2}s_9\xrightarrow{a_5}s_9\xrightarrow{a_5}\cdots$​，所以 return 为
  $$
  q_{\pi_0}(s_1,a_3)=0+\gamma 0+\gamma^2 0+\gamma^3(1)+\gamma^4(1)+\cdots=\frac{\gamma^3}{1-\gamma}
  $$

- 从 $(s_1,a_4)$ 出发，episode 为 $s_1 \xrightarrow{a_4} s_{1}\xrightarrow{a_{1}} s_1\xrightarrow{a_1}\cdots$​，所以 return 为
  $$
  q_{\pi_0}(s_1,a_4)=-1+\gamma(-1)+\gamma^2(-1)+\cdots=\frac{-1}{1-\gamma}
  $$

- 从 $(s_1,a_5)$ 出发，episode 为 $s_1 \xrightarrow{a_5} s_{1}\xrightarrow{a_{1}} s_1\xrightarrow{a_1}\cdots$​，所以 return 为
  $$
  q_{\pi_0}(s_1,a_5)=0+\gamma(-1)+\gamma^2(-1)+\cdots=\frac{-\gamma}{1-\gamma}
  $$

- 所以新策略可以为 $\pi_1(a_2|s_1)=1$ 或 $\pi_1(a_3|s_1)=1$

- 这里因为策略是确定性的，所以收集的 episode 数量较少，若 $\pi_0(a_2|s_1)=\pi_0(a_3|s_1)=0.5$，实际上 episode 数量会大大增加

### 5.2 MC Exploring Starts

当一个 episode 中出现状态-动作对，我们可以称为这是对这个状态-动作对的一个 visit

若我们计数第一次的 visit，称为 first-visit strategy；若我们计数每一次的 visit，称为 every-visit strategy，考虑到样本利用效率，后者更佳

假设有一个 episode：
$$
s_1 \xrightarrow{a_2} s_{2}\xrightarrow{a_{4}} s_1\xrightarrow{a_2}s_2\xrightarrow{a_3}s_5\xrightarrow{a_1}\cdots
$$
如果我们使用整个 episode 去估计 $(s_1,a_2)$ 的动作价值，这会造成一定计算资源的浪费（first-visit 也会浪费，因为后面又有一个 $(s_1,a_2)$ visit），这称为 initial-visit strategy。实际上，**MC Basic 方法就是 initial-visit policy** 。同理，我们也可以利用 visit 去估计 $(s_2,a_4),(s_2,a_3)$ 等的动作价值，以上 episode 可以分解为
$$
\begin{aligned}
s_1 \xrightarrow{a_2} s_{2}\xrightarrow{a_{4}} s_1\xrightarrow{a_2}s_2\xrightarrow{a_3}s_5\xrightarrow{a_1}\cdots &\quad \text{[original episode]}\\
s_{2}\xrightarrow{a_{4}} s_1\xrightarrow{a_2}s_2\xrightarrow{a_3}s_5\xrightarrow{a_1}\cdots &\quad \text{[subepisode starting from $(s_2,a_4)$]}\\
s_1\xrightarrow{a_2}s_2\xrightarrow{a_3}s_5\xrightarrow{a_1}\cdots &\quad \text{[subepisode starting from $(s_1,a_2)$]}\\
s_2\xrightarrow{a_3}s_5\xrightarrow{a_1}\cdots &\quad \text{[subepisode starting from $(s_2,a_3)$]}\\
s_5\xrightarrow{a_1}\cdots &\quad \text{[subepisode starting from $(s_5,a_1)$]}
\end{aligned}
$$
<img src="3.3.0.5_Monte_Carlo.assets/c3c2ad8f3632a638acb2614ea6d6cf8.jpg" alt="c3c2ad8f3632a638acb2614ea6d6cf8" style="zoom:67%;" />

**first-visit strategy（MC Basic）的缺点是 Agent 必须等到采样完所有 episode 后才能更新估计值，而 every-visit strategy 可以直接利用单一 episode 进行估计（需要 visit 出现多次，不然估计不准确），由此，策略可以由 episode by episode 进行改善**

### 5.3 MC $\varepsilon$-Greedy

为了解决 MC Exploring Starts 中每个 visit 数量不够充分的问题，我们引入 $\varepsilon$-greedy

#### 5.3.1 $\varepsilon$-greedy policy

- 该策略是一种随机策略，其极大可能选择 greedy action（动作价值最大的动作），极小可能选择其他动作

​	形式如下：
$$
\pi(a|s)= \begin{cases} 
1-\dfrac{\varepsilon}{|\mathcal{A}(s)|}(|\mathcal{A}(s)|-1), \quad& \text { for the greedy action, } \\ 
\dfrac{\varepsilon}{|\mathcal{A}(s)|}, \quad& \text { for the other }|\mathcal{A}(s)|-1 \text { actions, }
\end{cases}
$$
其中，$|\mathcal{A}(s)|$ 表示与 $s$ 相关的动作数量，$\varepsilon\in[0,1]$。当 $\varepsilon=0$ 时，该策略变为 greedy policy；当 $\varepsilon=1$ 时，该策略为等概率 $\dfrac{\varepsilon}{|\mathcal{A}(s)|}$ 选择每个动作（均匀分布）

greedy action 的概率总是大于其他动作的概率，因为
$$
1-\dfrac{\varepsilon}{|\mathcal{A}(s)|}(|\mathcal{A}(s)|-1)=1-\varepsilon+\dfrac{\varepsilon}{|\mathcal{A}(s)|}\geqslant \dfrac{\varepsilon}{|\mathcal{A}(s)|}
$$
在实现方面，我们可以在 [0,1] 以均匀分布生成一个随机数 $x$，若 $x\geqslant\varepsilon$，则选择 greedy action；否则从 $\mathcal{A}(s)$ 中以 $\dfrac{1}{|\mathcal{A}(s)|}$ 的概率选择动作，注意此时也可以选择到 greedy action。此时 greedy action 的选择概率为 $1-\varepsilon+\dfrac{\varepsilon}{|\mathcal{A}(s)|}$

#### 5.3.2 算法说明

- 与之前相似，只需要修改 MC Exploring Starts 中的 policy improvement 部分

将 greedy policies


$$
\pi_{k+1}(s) = \arg\max\limits_{\pi\in\Pi}\sum\limits_{a}\pi(a|s)q_{\pi_k}(s,a)\\

\pi_{k+1}(a|s)=\begin{cases}
				1,\quad &a=a_k^*(s)\\
				0,\quad &a\neq a_k^*(s)
\end{cases}
$$
修改为
$$
\pi_{k+1}(s) = \arg\max\limits_{\pi\in\Pi_\varepsilon}\sum\limits_{a}\pi(a|s)q_{\pi_k}(s,a)
$$
其中，$\Pi_\varepsilon$ 为给定 $\varepsilon$ 后所有 $\varepsilon$-greedy policies 的集合，于是我们将策略改为 $\varepsilon$-greedy，令 $a_k^*=\arg\max\limits_a q_{\pi_k}(s,a)$，其解为
$$
\pi_{k+1}(a|s)= \begin{cases}1-\dfrac{\varepsilon}{|\mathcal{A}(s)|}(|\mathcal{A}(s)|-1), \quad& a=a_k^* \\ 
\dfrac{\varepsilon}{|\mathcal{A}(s)|}, \quad&  a\neq a^*_k\end{cases}
$$
<img src="3.3.0.5_Monte_Carlo.assets/3071c40304da2de1399a68d772d3e0f.jpg" alt="3071c40304da2de1399a68d772d3e0f" style="zoom:67%;" />

#### 5.3.3 探索与利用

- **探索（Exploration）**：指 Agent 尝试尽可能多的不同行动，其目的是全面地评估和了解所有 action，以发现哪些可能是最优的

- **利用（Exploitation）**：指 Agent 根据当前已知的最佳信息，采取它认为能获得最高 return 的 action，这是一种“贪婪”的选择

##### 5.3.3.1 $\varepsilon$ 对探索的影响

- **$\varepsilon$ 值越大，策略的探索能力越强**

当 $\varepsilon=1$ 时，

- 策略的 **探索能力非常强**，Agent 在任何状态下选择任何一个行动的概率都是 0.2
- 给定一个足够长的 episode，其可以多次访问所有的状态-行动对，并且访问次数的分布非常均匀

当 $\varepsilon=0.5$ 时，

- 策略的 **探索能力较弱**。
- 虽然在足够长的时间里，所有的行动仍然有机会被访问到，但访问次数的分布会 **极其不均衡** 。例如，在一个有一百万步的 episode 中，某些 action 可能会被访问超过 25 万次，而其他大多数 action 可能只被访问了几百甚至几十次

所以在应用中，可以在训练初期将 $\varepsilon$ 值设得大一些，以增强探索能力，然后逐渐减小它确保获得最优策略

##### 5.3.3.2 $\varepsilon$ 对利用的影响

- **$\varepsilon$ 值增大**：当 $\varepsilon$ 值增大时，$\varepsilon$-greedy 策略的状态价值会下降，这表明策略的 **最优性变差了**。这是因为 $\varepsilon$ 值越大，智能体就越倾向于进行 **探索**，而不是利用
- **高 $\varepsilon$ 值下的行为**：在高 $\varepsilon$ 值（如 $\varepsilon=0.5$）下，Agent 从目标区域出发时，有很高的概率会进入周围的 forbidden areas，从而获得负面奖励

##### 5.3.3.3 $\varepsilon$ 值与最优贪婪策略的一致性

- $\varepsilon=0$：在这种情况下，策略是纯粹的 **贪婪策略**，它在所有策略中都是最优的
- **$\varepsilon$ 值很小（如 $\varepsilon=0.1$）**：此时，最优的 $\varepsilon$-greedy 策略与最优的贪婪策略是 **一致的**
- **$\varepsilon$ 值增大（如 $\varepsilon=0.3$）**：随着 $\varepsilon$ 值继续增大，所获得的 $\varepsilon$-greedy 策略与最优的贪婪策略就 **不一致了**，Agent 为了规避风险（负面奖励），会选择离开原本可以获得正向奖励的目标状态，这与贪婪策略的最优选择（留在原地）产生了根本性的矛盾

因此，为了让 $\varepsilon$-greedy 策略与最优贪婪策略保持一致，**$\varepsilon$ 的值必须足够小**