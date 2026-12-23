## PPO clip

PPO 的 clip 如下
$$
\min \left[\frac{\pi_\theta\left(o_t |q, o_{<t}\right)}{\pi_{\theta_{o l d}}\left(o_t |q, o_{<t}\right)} \hat{A}_t, \operatorname{clip}\left(\frac{\pi_\theta\left(o_t |q, o_{<t}\right)}{\pi_{\theta_{o l d}}\left(o_t |q, o_{<t}\right)}, 1-\varepsilon, 1+\varepsilon\right) \hat{A}_t\right]
$$

clip 后取 min 可以保证

- $\hat{A}_t>0$ 时，说明我们认为这是一个好动作，希望增加其概率，即增大重要性比率 $r_t(\theta)$
  - 此时 PPO 目标为 $\min(r_t\hat{A}_t,(1+\varepsilon)\hat{A}_t)$，而 $\hat{A}_t>0$，所以有 $\min(r_t,1+\varepsilon)$ ，当策略更新使得 $r_t$ 增大并超过 $1+\varepsilon$ 时被截断，说明取 min 可以保证目标函数有一个上限，即概率的增加是 **有节制** 的
- $\hat{A}_t<0$ 时，说明我们认为这是一个坏动作，希望减小其概率，即减小重要性比率 $r_t(\theta)$
  - 此时 PPO 目标为 $\min(r_t\hat{A}_t,(1-\varepsilon)\hat{A}_t)$，而 $\hat{A}_t<0$，所以有 $\max(r_t,1-\varepsilon)$ ，当策略更新使得 $r_t$ 减小并低于 $1-\varepsilon$ 时被截断，说明取 min 可以保证目标函数有一个下限，即概率的减小是 **有底线的** 的

<img src="assets/image-20250924172658254.png" alt="image-20250924172658254" style="zoom:67%;" />

## DAPO clip

解耦对称且固定的 clip 边界，采用 Clip-Higher 的方法提高了模型的低概率 token 的探索能力，缓解了熵坍缩问题。实际上，Clip-Higher  仅对 $\hat{A}_t>0$ 时 work，所以，**DAPO 可以看作按照 Advantage 二分类给不同 token 不同的 clip range**
$$
\min \left[\frac{\pi_\theta\left(o_t |q, o_{<t}\right)}{\pi_{\theta_{o l d}}\left(o_t |q, o_{<t}\right)} \hat{A}_t, \operatorname{clip}\left(\frac{\pi_\theta\left(o_t |q, o_{<t}\right)}{\pi_{\theta_{o l d}}\left(o_t |q, o_{<t}\right)}, 1-\varepsilon_{low}, 1+\varepsilon_{high}\right) \hat{A}_t\right]
$$
> - 当 $A>0$ 时，若想让 token 更新，则有 $1<\dfrac{\pi_\theta}{\pi_{\theta_{old}}}\leqslant 1+\varepsilon$ 。假设有两个 token，$o_1$ 的概率为 0.01，$o_2$ 的概率为 0.9，$\varepsilon=0.2$，则其上限即为
>   $$
>   \pi_\theta(o_1)\leqslant 0.012\\
>   \pi_\theta(o_2)\leqslant 1.08\\
>   $$
>   可以很清楚地看到，模型对于高概率 token 的上限是增长更快的，这种增长会使得高概率 token 在 $\varepsilon$ 变大时很容易达到天花板$\pi_\theta=1$，所以 **增大上界 $\varepsilon$ 可以极大地拓展低概率 token 的概率上限**，并增大其相对增幅
>
> - 当 $A<0$ 时，若想让 token 更新，则有 $1-\varepsilon\leqslant\dfrac{\pi_\theta}{\pi_{\theta_{old}}}< 1$ 。如果 $\varepsilon_{low}$ 很大（如 0.9），则说明在单次更新中，算法可以非常严厉地惩罚一个不好的 token，允许其概率比例一下子降低到原来的 10%。这种 **严厉的、一步到位的惩罚** 是危险的，因为一个 token 可能只是在当前这个特定的上下文中表现不好，但在其他未探索的上下文中可能是最优解。如果一次惩罚就让它的概率骤降到接近于 0，那么在未来的采样中，这个 token 就几乎没有机会再被选中了。当越来越多的 token 的概率趋近于 0 时，模型能采样的选择就越来越少，多样性急剧下降，导致了 **采样空间的崩溃** 。所以我们需要保持 $\varepsilon_{low}$ 较小，对一个“坏” token 进行 **温和的、有节制的** 惩罚，从而保持模型的探索能力

<img src="assets/image-20250924172902928.png" alt="image-20250924172902928" style="zoom:67%;" />

Clip-Higher 保证了在 $\hat{A}_t>0$ 时增大低概率 token 的上升空间（上限），而当 $\hat{A}_t<0$ 时维持现有下降空间不变

## TDPO clip

将 token 按照高熵与低熵分类，并根据其自身特点（高熵重推理，低熵重事实）设计不同的 clip 范围，即 **TDPO 可以看作按照 entropy 二分类给不同 token 不同的 clip range**
$$
\min\left[ \dfrac{\pi_{\theta}(o_{i,t} | q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} | q, o_{i,<t})}\hat{A}_{i,t}, \text{clip}\left( \dfrac{\pi_{\theta}(o_{i,t} | q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} | q, o_{i,<t})}, 1-\varepsilon(e_t^i), 1+\varepsilon(e_t^i)\right) \hat{A}_{i,t} \right]
$$
<img src="assets/image-20250924222838251.png" alt="image-20250924222838251" style="zoom:80%;" />

低于熵分位数的 token 划分为低熵 token，其 clip 的范围更大，即有 $r_t\in[0.7,1.3]$；其中的 Dual-clip 为当 $\hat{A}_t<0$ 时，对 $r_t$ 的上界也进行了限制（即 $r_t\leqslant c$）

> - 低概率 token（即高熵 token）是我们希望提升概率的，若对低概率 token 整体增加 clip range，那对于负样本就相当于增大其降低范围，这也容易让低概率 token 受到更大的惩罚，从而导致低概率 token 的概率降得更低，大大降低了模型的探索能力
>   - 所以我们对低概率 token 应该在上升时更加促进，下降时更加温和
> - 熵这个指标是否准确？推理 $\rightarrow$ 高熵，但是高熵 $\nrightarrow$ 推理

## GSPO clip

引入了重要性采样的长度归一化，从 token-level 的 clip 转向 sequence-level 的 clip，与 sequence-level 的重要性采样进行适配。注意，这里 $\varepsilon$ 的取值范围与 traditional clip 不同，通常在 $1 \times 10^{-4}$ 到 $4 \times 10^{-4}$ 之间
$$
\begin{aligned}
\min \left(\left(\prod_{t=1}^{|o_i|}\frac{\pi_\theta(o_{i,t}|q,o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}|q,o_{i,<t})}\right)^{\frac{1}{|o_i|}}, \operatorname{clip}\left(\left(\prod_{t=1}^{|o_i|}\frac{\pi_\theta(o_{i,t}|q,o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}|q,o_{i,<t})}\right)^{\frac{1}{|o_i|}}, 1-\varepsilon, 1+\varepsilon\right) \hat{A}_{i}\right)
\end{aligned}
$$

## DCPO clip

利用重要性采样估计与经典蒙特卡洛估计导出估计有效性的差异，基于该式对不同 token 设置不同 clip range

想法非常 nice，对于每个 token，我们对其 clip range 的期望可能是不同的，如果直接将其直接二分类并赋予不同的 clip range 显然细粒度过于粗了些
$$
\begin{aligned}
\mathrm{Var}_{x\sim q}\left[ f(x)\dfrac{p(x)}{q(x)} \right] - \mathrm{Var}_{x\sim p}[f(x)]
&= \mathbb{E}_{x\sim q}\left[\left( f(x)\dfrac{p(x)}{q(x)} \right)^2\right]-\left(\mathbb{E}_{x\sim q}\left[ f(x)\dfrac{p(x)}{q(x)} \right]\right)^2-\mathbb{E}_{x\sim p}[f^2(x)]+(\mathbb{E}_{x\sim p}[f(x)])^2\\
&=\mathbb{E}_{x\sim q}\left[f^2(x)\left( \dfrac{p(x)}{q(x)} \right)^2\right]-\mathbb{E}_{x\sim p}[f^2(x)]\\
&=\mathbb{E}_{x\sim p}\left[f^2(x)\left( \dfrac{p(x)}{q(x)} \right)\right]-\mathbb{E}_{x\sim p}[f^2(x)]\\
&=\mathbb{E}_{x\sim p}\left[f^2(x)\left( \dfrac{p(x)}{q(x)}-1 \right)\right]\\
&=\int f^2(x)\left( \dfrac{p(x)}{q(x)}-1 \right)p(x)\mathrm{d}x
\end{aligned}
$$
为了抑制这种方差膨胀，先前方法采用了固定的对称裁剪
$$
|r(x)-1|\leqslant \varepsilon
$$
其中 $r(x)=\dfrac{p(x)}{q(x)}$，但这会限制模型的 exploration 能力，从而影响模型训练。一个更优的方法是施加概率相关的约束
$$
|(r(x)-1)p(x)|\leqslant\varepsilon
$$
将 $p(x)=r(x)q(x)$ 代入方程，得
$$
-\varepsilon\leqslant (r(x)-1)r(x)q(x)\leqslant \varepsilon\to \begin{cases}
q(x)r^2(x)-q(x)r(x)+\varepsilon\geqslant 0\\
q(x)r^2(x)-q(x)r(x)-\varepsilon\leqslant 0
\end{cases}
$$
因为 $q(x)\in[0,1],\varepsilon\in[0,+\infty)$，由求根公式，又因为形式要以 1 为中心，则有
$$
\dfrac{1}{2}+\dfrac{1}{2}\sqrt{\max\left( 1-\dfrac{4\epsilon_{low}}{q(x)},0 \right)}\leqslant r(x)\leqslant \dfrac{1}{2}+\dfrac{1}{2}\sqrt{1+\dfrac{4\epsilon_{low}}{q(x)}}
$$
最终 clip range 为
$$
\max\left(1-\varepsilon_{low},\dfrac{1}{2}+\dfrac{1}{2}\sqrt{\max\left( 1-\dfrac{4\varepsilon_{low}}{q(x)},0 \right)}\right)\leqslant r(x)\leqslant \min\left(1+\varepsilon_{high},\dfrac{1}{2}+\dfrac{1}{2}\sqrt{1+\dfrac{4\varepsilon_{low}}{q(x)}}\right)
$$
这种动态自适应裁剪的方法允许在低概率区域进行更深入的策略探索，此外，文章将正向和负向优势的最大边界设置为 10，以防止裁剪边界过大导致过度训练

- DCPO 提到重要性采样估计会使得方差膨胀（原文为 “but the variance of such an estimate can be significantly inflated”），首先从统计学意义上重要性采样是为了降低方差而提出，而在我们将其应用到 LLM 中时，的确可能会导致方差膨胀的现象，是因为在 LLM 中应用重要性采样是为了提高数据使用效率，而不是选择一个合适的提议分布 $q(x)$ 去降低方差
- 但是其后面提到，为了限制方差膨胀，所以 PPO 使用 clip（原文为 “To mitigate this variance inflation, prior works constrain the probability ratio within a fixed clipping bound”），但是 PPO 的 clip 实际上不是来源于重要性采样估计方差减去经典蒙特卡洛估计方差这一式子，而是来源于 TRPO 的 KL 散度约束；此外，在该式中， PPO 并没有限制方差膨胀（因为上 clip 可以大于 1），PPO clip 降低方差更多的是来源于对更新幅度的限制

## BAPO clip

BAPO 观察到的三个现象：

- 负优势 token 主导梯度更新；若利用正优势、高概率 token 与负优势、低概率 token 更新，则模型分布会变得尖锐，反之平滑

  <img src="assets/image-20260112010849864.png" alt="image-20260112010849864" style="zoom:80%;" />

  <img src="assets/image-20260112010903820.png" alt="image-20260112010903820" style="zoom:80%;" />

- 重要性权重偏离 1 越远，对应的 token 概率越低，而这些低概率 token 通常具有更高的熵

  <img src="assets/image-20260112010917231.png" alt="image-20260112010917231" style="zoom:80%;" />

  <img src="assets/image-20260112012259800.png" alt="image-20260112012259800" style="zoom:80%;" />

- 提高 clip 上界可以引入更多低概率、正优势 token 参与更新，有效缓解了熵坍缩与模型性能；放宽 clip 下界可以引入更多低概率的负优势 token 参与更新，但这会加速熵坍缩、并降低模型性能

  <img src="assets/image-20260112011011589.png" alt="image-20260112011011589" style="zoom:80%;" />

BAPO 强制规定正优势信号对策略梯度的贡献比例，
$$
\frac{\left| \mathbb{E}_{A_t > 0, \pi_{\theta}^{rollout}} [ \text{min}(r_t A_t, \text{clip}(r_t, 0, c_{high}) A_t) ] \right|}{\left| \mathbb{E}_{A_t, \pi_{\theta}^{rollout}} [ \text{min}(r_t A_t, \text{clip}(r_t, c_{low}, c_{high}) A_t) ] \right|} \geq \rho_0
$$
并分别以 $\delta_1$ 和 $\delta_2$ 为步长逐渐增大 $c_{high}$ 和 $c_{low}$，得到最终的 clip range

> 因为 $\hat{A}_t>0$ 时，有 $\min(r_t,c_{high})$ ；而 $\hat{A}_t<0$ 时，有 $\max(r_t,c_{low})$，将分子处的下界设为 0，其实就只有正优势 token 对梯度有贡献

<img src="assets/image-20260112004029896.png" alt="image-20260112004029896" style="zoom:80%;" />

## ABC-GRPO clip

ABC-GRPO 说明了现在 GRPO 存在信用错配的问题，即仅依赖最终结果来给整个 response 的 token 予以信用分配：

<img src="assets/image-20260112115353767.png" alt="image-20260112115353767" style="zoom:80%;" />

其提到目前 GRPO 仅对两个象限进行 clip：

<img src="assets/image-20260112115521229.png" alt="image-20260112115521229" style="zoom:80%;" />

并提出对四个象限进行 clip：
$$
\tilde{r}_{i,t} = \begin{cases} \text{clip}(r_{i,t}, 1 - \epsilon_2, 1 + \epsilon_1), & if\  \hat{A}_i > 0 \\ \text{clip}(r_{i,t}, 1 - \epsilon_4, 1 + \epsilon_3), & if\  \hat{A}_i \leq 0 \end{cases}
$$

> GRPO 为
> $$
> \tilde{r}_{i,t} = \begin{cases} \text{clip}(r_{i,t}, 0, 1 + \epsilon), & if\  \hat{A}_i > 0 \\ \text{clip}(r_{i,t}, 1 - \epsilon, +\infty), & if\  \hat{A}_i \leq 0 \end{cases}
> $$

即目标函数为
$$
J_{\text{ABC-GRPO}}(\theta) = \mathbb{E}_{x \sim \mathcal{D}, \{y_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot|x)} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \tilde{r}_{i,t}(\theta) \hat{A}_i \right]
$$
其中 $r_{i,t} = \dfrac{\pi_\theta(y_{i,t}|x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t}|x, y_{i,<t})}$ 

- 正优势下界的作用：使得正优势 token 的概率不要过低（因为在一个 mini batch 中，即使某个 token 的 $\hat{A}>0$，它也可能被其他样本产生的强力梯度把概率压下去），保证了其下界，这样在后续 batch 中，它能更容易地被拉回到高概率区间
- 负优势上界的作用：使得负优势 token 的概率不能过高，这样降低时其他 token 会提升过高概率，可能会导致赋予一些次优 token 过多的概率

> 感觉 make sense，但效果有些难以置信的好

> 流程：
>
> 1. **采样（rollout）**：用当前的策略 $\pi_{\theta_{old}}$ 对一组 prompt 生成若干 response（一组 $G$ 个）
>
> 2. **优势计算（Advantage）**：计算这 $G$ 个 response 的 reward，通过组内归一化得到 $\hat{A}$。**注意：这组 $\hat{A}$ 在接下来的整个 Iteration 中是固定不动的**
>
> 3. **多轮优化（Epochs）**：我们通常会对这批数据重复跑 $K$ 个 Epoch
>
>    - **划分 Mini-batch / Micro-batch**：
>    - 在每一个 Micro-batch 内部：
>      - 计算 $r_{i,t} = \dfrac{\pi_{\theta_{current}}}{\pi_{\theta_{old}}}$。**注意：$\pi_{\theta_{current}}$ 随着梯度的更新在变，而 $\pi_{\theta_{old}}$ 永远是采样时的那个**
>      - 计算 Clipped Loss
>      - **反向传播 + 梯度累加**
>    - **Step 参数**：当累加够一个 Mini-batch 后，更新一次参数 $\theta$，使之变为 $\theta_{new}$
>
>    **循环**：在下一个 Micro-batch 里，使用的 $r_{i,t}$ 分子就是最新的 $\pi_{\theta_{new}}$ 了

## clip 偏差分析

重要性采样具有无偏性：$\mathbb{E}_{x\sim q(\cdot)}[\hat{\mu}_q]=\mathbb{E}_{x\sim q(\cdot)}\left[f(x)\frac{p(x)}{q(x)}\right]=\mathbb{E}_{x\sim p(\cdot)}[f(x)]=\mu$

引入 clip 可以减小方差，但是增大偏差，即
$$
\Bigg|\mathbb{E}_{x\sim q(\cdot)}\left[f(x)\frac{p(x)}{q(x)}\right]-\mathbb{E}_{x\sim q(\cdot)}\left[f(x)\cdot\text{clip}\left(\frac{p(x)}{q(x)},1-\varepsilon,1+\varepsilon\right)\right]\Bigg|> 0
$$
在 GRPO 中，第 $i$ 个样本在 $t$ 时刻的优势估计从 PPO 的基于 Critic 的 GAE 计算方式转换为基于组件相对奖励的蒙特卡洛估计：
$$
\hat{A}_{i, t}=\frac{r(q,o_i)-\operatorname{mean}(\lbrace r(q,o_i)\rbrace_{i=1}^G)}{\text{std}(\lbrace r(q,o_i)\rbrace_{i=1}^G)}=\hat{A}_i
$$
令

$$
\begin{aligned}
\mathcal{B}_{\text{token}}^+ &:= \{t : \hat{A}_t \ge 0, w_t(\theta) \le 1 + \epsilon\}, \\
\mathcal{B}_{\text{token}}^- &:= \{t : \hat{A}_t < 0, w_t(\theta) \ge 1 - \epsilon\}
\end{aligned}
$$

即上下边界没有被 clip 的部分，则被 clip 的部分为其补集 $\mathcal{B}_{\text{token}}^c$

已知
$$
J_{GRPO}(\theta) = \mathbb{E}_{q \sim \mathcal{D}, \{o_i\} \sim \pi_{old}} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|}\min \left( w_{i,t}(\theta) \hat{A}_{i,t}, \text{clip}(w_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon) \hat{A}_{i,t} \right)\right]
$$
其中 $w_{i,t}(\theta) = \dfrac{\pi_\theta(o_{i,t} | q, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t} | q, o_{i,<t})}$，而又有 $\dfrac{\nabla w_{i,t}(\theta)}{\nabla \log \pi_\theta} = w_{i,t}(\theta)$，所以有
$$
\begin{aligned}
\frac{\nabla J_{GRPO}(\theta)}{\nabla \log \pi_\theta} 
&= \mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \mathbb{1}_{t \in \mathcal{B}_{token}} w_{i,t}(\theta) \hat{A}_{i,t} \right]\\
&= \mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} (1-\mathbb{1}_{t \in \mathcal{B}_{token}^c}) w_{i,t}(\theta) \hat{A}_{i,t} \right]\\
&= \mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} w_{i,t}(\theta) \hat{A}_{i,t} \right]-\mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \mathbb{1}_{t \in \mathcal{B}_{token}^c}w_{i,t}(\theta) \hat{A}_{i,t} \right]\\
\end{aligned}
$$
然后，我们将 GRPO 估计的优势 $\hat{A}_{i,t}$ 拆解为：真实优势 + 估计误差
$$
\hat{A}_{i,t} = A_{i,t}^\pi + (\hat{A}_{i,t} - A_{i,t}^\pi)
$$
代回原式得
$$
\frac{\nabla \mathcal{J}_{\text{GRPO}}(\theta)}{\nabla \log \pi_\theta} = \underbrace{\mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} w_{i,t}(\theta) {A}_{i,t}^\pi \right]}_{\text{Off-Policy term}} + \underbrace{\mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} w_{i,t}(\theta) (\hat{A}_{i,t}-{A}_{i,t}^\pi) \right]}_{\text{Advantage Estimation Error Term}} - \underbrace{\mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \mathbb{1}_{t \in \mathcal{B}_{token}^c}w_{i,t}(\theta) \hat{A}_{i,t} \right]}_{ \text{Clipping Bias Term}}
$$


- Off-Policy Term：反映了当前策略 $\pi_\theta$ 与采样策略 $\pi_{\theta_{old}}$ 之间的分布差异，即衡量在“真实优势函数”下，由于分布偏移带来的梯度偏差，其中“真实优势” $A_{i,t}^\pi$ 实际上是一个理论上的参照值（即在无限采样下的期望相对奖励）

  > 训推一致性即为了解决该问题


  - **分布漂移：** 尽管重要性采样在理论上是无偏的，但它对 $w_{i,t}(\theta)$ 的二阶矩非常敏感，不管是统计意义上还是 AI 意义上，需要重要性权重较小。当 $\pi_\theta$ 偏离 $\pi_{\theta_{old}}$ 过远时，重要性权重的方差会爆炸。此时，基于 $G$ 个样本估算的梯度方向可能无法代表当前 $\pi_\theta$ 的真实下降方向

- Advantage Estimation Error Term：该项源于 **蒙特卡洛采样的组内 bias 与方差**

  > Shrinking bias——加权 per-prompt 的优势与 batch-prompt 的优势可以获得更准确的估计，降低方差

  - **小样本的 bias：** 
    $$
    \hat{A}_{i,t} \to A_{i,t}^\pi \quad \text{as} \quad G \to \infty
    $$
    当 $G$ 较小时（例如常见的 $G=8$ 或 $16$），组内平均值 $\text{mean}(r)$ 只是对真实 $V(q)$ 的一个高方差的估计，此时方差会转化为梯度噪声

  - **样本代表性缺失：** 如果一个 query 对应的 $G$ 个 response 都回答错误，GRPO 依然会强制将其中相对较好的回复判定为 $\hat{A} > 0$（0-1 reward 可能不存在这个问题，但是多 reward 可能会遇到）。这种“相对性”可能会导致模型在错误的方向上进行激励，产生 **正向激励的 bias**，导致 hacking
  - **分布性 bias：** 由于分母存在标准差 $\text{std}(r)$，当组内样本 reward 高度一致时，分母极小会导致优势函数数值爆炸；反之则会掩盖样本间的细微差异，这种非线性缩放引入了额外的估计 bias

- Clipping Bias Term：

  > dynamic clip


  - **信息丢失：** 当 $\hat{A}_{i,t}$ 很大且 $w_{i,t}$ 触发边界时，梯度被强行置零。这意味着那些 **信息量较大（学习步长最大）** 的样本可能被排除在参数更新之外，这种对高确定性信号的截断形成了 **系统性低估**
  - **信任区域不匹配：** 如果 $\varepsilon$ 设置得过小，clip 的偏差项会占主导，导致模型更新较慢；但是如果过大，则无法抑制 Off-Policy Term 的方差

**要求：第一项稳定，第二项最小，第三项保留信号尽量多**


> 若加入 KL 惩罚，则
> $$
> \mathbb{D}_{KL}(\pi_\theta(o_t | q, o_{i,<t}) || \pi_{ref}(o_t | q, o_{i,<t})) = \sum_{o_t \in \mathcal{V}} \pi_\theta(o_t | q, o_{i,<t}) \log \frac{\pi_\theta(a | q, o_{i,<t})}{\pi_{ref}(a | q, o_{i,<t})}
> $$
> 求导得
> $$
> \begin{aligned}
> \nabla \mathbb{D}_{KL}(\pi_\theta(o_t | q, o_{i,<t}) || \pi_{ref}(o_t | q, o_{i,<t}))
> &= \sum_{o_t \in \mathcal{V}} \left[ \nabla \pi_\theta(o_t | q, o_{i,<t}) \log \frac{\pi_\theta(a | q, o_{i,<t})}{\pi_{ref}(a | q, o_{i,<t})} + \pi_\theta(o_t | q, o_{i,<t}) \frac{\pi_{ref}(o_t | q, o_{i,<t})}{\pi_\theta(o_t | q, o_{i,<t})} \frac{\nabla \pi_\theta(o_t | q, o_{i,<t})}{\pi_{ref}(o_t | q, o_{i,<t})}  \right] \\
> &= \sum_{o_t \in \mathcal{V}} \nabla_\theta \pi_\theta(o_t | q, o_{i,<t}) \left( \log \frac{\pi_\theta(o_t | q, o_{i,<t})}{\pi_{ref}(o_t | q, o_{i,<t})} + 1 \right) \\
> \end{aligned}
> $$
> 引入 $\pi_{old}$ 作为采样分布进行重要性采样得：
> $$
> \begin{aligned}
> \nabla \mathbb{D}_{KL}(\pi_\theta(o_t | q, o_{i,<t}) || \pi_{ref}(o_t | q, o_{i,<t}))
> &= \sum_{o_t \in \mathcal{V}} \pi_{\theta_{old}}(o_t | q, o_{i,<t}) \frac{\pi_\theta(o_t | q, o_{i,<t})}{\pi_{\theta_{old}}(o_t | q, o_{i,<t})} \nabla_\theta \log \pi_\theta(o_t | q, o_{i,<t}) \left( \log \frac{\pi_\theta(o_t | q, o_{i,<t})}{\pi_{ref}(o_t | q, o_{i,<t})} + 1 \right) \\
> &= \mathbb{E}_{o_t \sim \pi_{\theta_{old}}(\cdot | q, o_{i,<t})} \left[ w_{i,t}(\theta) \nabla_\theta \log \pi_\theta(o_t | q, o_{i,<t}) \left( \log \frac{\pi_\theta(o_t | q, o_{i,<t})}{\pi_{ref}(o_t | q, o_{i,<t})} + 1 \right) \right]
> \end{aligned}
> $$
> 所以
> $$
> \frac{\nabla \mathcal{J}_{\text{GRPO}}(\theta)}{\nabla \log \pi_\theta} = \underbrace{\mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} w_{i,t}(\theta) {A}_{i,t}^\pi \right]}_{\text{Off-Policy term}} + \underbrace{\mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} w_{i,t}(\theta) (\hat{A}_{i,t}-{A}_{i,t}^\pi) \right]}_{\text{Advantage Estimation Error Term}} - \underbrace{\mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \mathbb{1}_{t \in \mathcal{B}_{token}^c}w_{i,t}(\theta) \hat{A}_{i,t} \right]}_{ \text{Clipping Bias Term}}-\beta\cdot \underbrace{\mathbb{E} \left[ w_{i,t}(\theta)  \left( \log \frac{\pi_\theta(o_t | q, o_{i,<t})}{\pi_{ref}(o_t | q, o_{i,<t})} + 1 \right)\right]}_{ \text{KL Regularization Term}}
> $$
> 对 KL 的分析：
>
> - **对 $w_{i,t}(\theta)$ 的二阶约束：** 因为 KL 项中同样带有 $w_{i,t}(\theta)$，所以当策略更新导致 $w_{i,t}$ 变大时，KL 项的梯度也会增加（甚至因为 log 项存在而增加更快），这在数学上抵消了 Off-Policy Term 由于权重方差爆炸带来的不稳定
> - **梯度存续性：**当触发 clip 时，梯度有效信号会消失一部分，而 KL 项不受 clip 的影响，其保持维持着梯度更新



## Token-Clip Takeaways

- **在尽可能保持强化学习训练稳定性的前提下，最大限度地保留采样数据中的有效信息**，即被裁剪的 token 越少越好，以避免宝贵训练信号的损失
- **clip 范围设置得越小，被裁剪的 token 比例越高**，这将导致参与训练的数据不确定性降低（信息量减少），训练过程中策略熵下降更快，模型收敛速度提升，训练也更加稳定，但最终收敛的性能未必更优。反之，**保留更多 token 会引入更高的不确定性，策略熵下降较慢，训练过程相对更慢，但有可能收敛至更好的性能**

## 想法

- clip 可以看作一种隐性的 KL 约束
- clip 会影响训练稳定性
- clip 会影响探索能力
- 解耦对称性是对的，因为贡献也不对称
- 能否动态调整 G？
- 重要性权重设为 1 真的可以？

