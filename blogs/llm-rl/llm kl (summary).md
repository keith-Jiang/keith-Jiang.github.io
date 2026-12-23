# 大模型中的 KL 散度

### Intro

在 LLM PPO 提出时，其发现 RL 训练过程中会导致分布坍塌，这个问题源于 LLM 对齐的 RL 目标函数存在缺陷：它不关心保留 LLM 的分布属性，并将一直惩罚将概率质量放在非最优序列上的 LM，直到 LLM 坍塌成一个退化分布。于是，OpenAI 引入 KL penalty in reward，控制 `post-trained model` 与  `ref_model` 距离不要太远

但是，DeepSeek 提出了 GRPO 算法，其将  KL penalty in reward 的范式转为 KL penalty in loss，并在 DeepSeek-V3.2 时又将 KL penalty 加入了重要性采样（这里虽然形式很像   KL penalty in reward，但实际上也是 KL penalty in loss，因为 KL loss 独自带有梯度）

此外，在 GRPO 算法后，DAPO、GSPO 等算法将 KL penalty 去掉，仍在 reasoning benchmark 上取得了很好的效果。所以，KL penalty 的作用到底是什么？有或没有会影响在 reasoning benchmark 上的结果吗？是会使得灾难性遗忘更少（陈丹琦团队否定）？或者上限更高？抑或稳定训练？

### Preliminaries

假设 $P(x)$ 是真实分布，$Q(x)$ 是近似分布（拟合分布），则定义如下

- **Forward KL**：
  $$
  \mathbb{D}_{KL}(P \| Q) = \mathbb{E}_{x \sim P} \left[ \log \frac{P(x)}{Q(x)} \right] = \sum_{x}P(x)\frac{P(x)}{Q(x)} = \int P(x) \log \frac{P(x)}{Q(x)} dx
  $$

- **Reverse KL**：
  $$
  \mathbb{D}_{KL}(Q \| P) = \mathbb{E}_{x \sim Q} \left[ \log \frac{Q(x)}{P(x)} \right] = \sum_{x}Q(x)\frac{Q(x)}{P(x)} = \int Q(x) \log \frac{Q(x)}{P(x)} dx
  $$

**Forward KL 具有 mass covering 特性**：

- 因为期望是基于 $P(x)$ 计算，所以我们只关心 $P(x)>0$ 的地方
- 假设有 $x$ 使得 $P(x)>0$，若预测概率 $Q(x)\to 0$，则有 $\dfrac{P(x)}{Q(x)}\to +\infty$，即 $\mathbb{D}_{KL}$ 迅速变大。所以，我们为了防止散度爆炸，会使得 **在所有 $P(x)>0$ 处有 $Q(x)$ 非 0 且不会太小**，即 $Q(x)$ 会覆盖 $P(x)$ 所有非 0 的地方，表现出 mass-covering 的特性

> 若最小化：
> $$
> \mathbb{D}_{KL}(P \| Q) = \mathbb{E}_{x \sim P} \left[ \log \frac{P(x)}{Q(x)} \right] = \mathbb{E}_{P}[\log P(x)] - \mathbb{E}_{P}[\log Q(x)]
> $$
> 因为 $P(x)$ 是固定的，所以第一项是常数（负熵）。最小化 Forward KL 等价于最大化：
> $$
> \mathcal{L}_{Forward} = \mathbb{E}_{x \sim P}[\log Q(x)]
> $$
> 假设 $Q(x)$ 为单峰高斯分布，即 $Q(x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left( -\frac{(x-\mu)^2}{2\sigma^2} \right)$，代入可得
> $$
> \mathcal{L}_{Forward} = \mathbb{E}_{P} \left[ -\frac{1}{2}\log(2\pi\sigma^2) - \frac{(x-\mu)^2}{2\sigma^2} \right]
> $$
> 对 $\mu$ 和 $\sigma^2$ 求偏导并令其为 0：
>
> - 对 $\mu$ ： $\frac{\partial}{\partial \mu} \mathcal{L}_{Foward} = 0 \implies \mu^* = \mathbb{E}_{x \sim P}[x]$
> - 对 $\sigma^2$ ： $\frac{\partial}{\partial \sigma^2} \mathcal{L}_{Forward} = 0 \implies \sigma^{2*} = \mathbb{E}_{x \sim P}[(x-\mu^*)^2]$
>
> **结论：** Forward KL 的最优解要求 $Q(x)$ 的均值和方差必须等于 $P(x)$ 的均值和方差
>
> - 若 $P(x)$ 是两个相距很远的峰（例如 -10 与 10），则 $\mu^* = 0$
> - 而由于 $P(x)$ 在 $\pm 10$ 内都有质量，为了匹配 $P$ 的全局方差，$\sigma^*$ 会变得非常大
> - 所以 $Q(x)$ 变得非常宽，即 $Q(x)$ 必须扩展其概率质量以覆盖 $P$ 的所有区域

<img src="assets/image-20260122232326020.png" alt="image-20260122232326020" style="zoom:80%;" />

**Reverse KL 具有 mode seeking 特性**：

- 因为期望是基于 $Q(x)$ 计算，所以我们只关心 $Q(x)>0$ 的地方
- 假设有 $x$ 使得 $Q(x)>0$，若此时真实分布 $P(x)\to 0$，则有 $\dfrac{Q(x)}{P(x)}\to +\infty$，即 $\mathbb{D}_{KL}$ 迅速变大。所以，我们为了防止散度爆炸，会使得 **在所有 $P(x)\to 0$ 处有 $Q(x)=0$**，即既然真实分布没在那出现，那拟合分布也绝不能在那出现，表现出 mode-covering 的特性

<img src="assets/image-20260122234011457.png" alt="image-20260122234011457" style="zoom:80%;" />

### SFT（Forward KL）

**SFT 即为最小化 forward KL：**
$$
\begin{aligned}
J_{SFT}(\theta;x)
&=-\mathbb{E}_{y\sim \pi^*(\cdot|x)}[\log \pi_\theta(y|x)]\\
&=-\sum_y \pi^*(y|x)\log \pi_\theta(y|x)\\
&=\left(\sum_y \pi^*(y|x)\log \pi^*(y|x)-\sum_y \pi^*(y|x)\log \pi_\theta(y|x) \right)-\sum_y \pi^*(y|x)\log \pi^*(y|x)\\
&=D_{KL}[\pi^*(\cdot|x)||\pi_\theta(\cdot|x)]+\mathcal{H}(\pi^*(\cdot|x))
\end{aligned}
$$
其中，$\mathcal{H}(\pi^*(\cdot|x))$ 与 $\pi_\theta$ 无关

SFT 的目标是最小化 $J_{SFT}$，等价于最大化 $\mathbb{E}_{y\sim \pi^*(\cdot|x)}[\log \pi_\theta(y|x)]$，这里的 $\pi^*$ 通常是 teacher 分布，在 SFT 中，这通常是一个确定性的分布，即 $\pi^*(y|x) = 1$ 当 $y=y^*$（ground truth）时，否则为 $0$

我们利用自回归模型的概率链式法则：
$$
\log \pi_\theta(y|x) = \log \left( \prod_{t=1}^T \pi_\theta(y_t|x, y_{<t}) \right) = \sum_{t=1}^T \log \pi_\theta(y_t|x, y_{<t})
$$
然后，我们将这个分解代入 $J_{SFT}$ 的目标函数：
$$
\begin{aligned} \mathbb{E}_{y\sim \pi^*(\cdot|x)}[\log \pi_\theta(y|x)] &= \mathbb{E}_{y\sim \pi^*(\cdot|x)} \left[ \sum_{t=1}^T \log \pi_\theta(y_t|x, y_{<t}) \right] \\ &= \sum_{t=1}^T \mathbb{E}_{y\sim \pi^*(\cdot|x)} \left[ \log \pi_\theta(y_t|x, y_{<t}) \right] \end{aligned}
$$
在标准的 SFT 中，$\pi^*$ 是一个 delta 分布，只在 $y = y^*$ 处有概率。因此，期望 $\mathbb{E}_{y\sim \pi^*}$ 简化为在 $y^*$ 处取值：
$$
\sum_{t=1}^T \log \pi_\theta(y^*_t|x, y^*_{<t})
$$
所以 SFT 损失的 token-level 形式为
$$
J_{SFT}(\theta;x)=-\sum_{t=1}^T \log \pi_\theta(y^*_t|x, y^*_{<t})
$$

**Forward KL 具有 mass-covering 的特性**——策略会尽量覆盖参考分布的支撑集

### RL（Reverse KL）

**RL 即为最小化 reverse KL：**
$$
\begin{aligned}
J_{RL}(\theta;x)
&=\mathbb{E}_{y\sim\pi_\theta(\cdot|x)}[r(x,y)]-\beta\cdot D_{KL}[\pi_\theta(\cdot|x)||\pi_{\theta_0}(\cdot|x)]
\end{aligned}
$$
因为 $\pi^{*}(y|x) = \dfrac{1}{Z(x)}\pi_{\theta_{0}}(y|x)\exp(r(x,y)/\beta)$，所以我们能反解出 
$$
\begin{aligned}
r(x,y) 
&= \beta \left( \log \pi^{*}(y|x) - \log \pi_{\theta_{0}}(y|x) + \log Z(x) \right)\\
&=\beta\log\left(\frac{\pi^{*}(y|x)}{\pi_{\theta_{0}}(y|x)} \right)+\beta\log Z(x)
\end{aligned}
$$
其中 $Z(x) = \sum\limits_y \pi_{\theta_0}(y|x)\exp(r(x, y)/\beta)$

> 假设 RL 通用目标为
> $$
> \begin{aligned}
> J_{RL}(\theta;x)
> &=\mathbb{E}_{y\sim\pi_\theta(\cdot|x)}[r(x,y)]-\beta\cdot D_{KL}[\pi_\theta(\cdot|x)||\pi_{\theta_0}(\cdot|x)]+\eta\cdot \mathcal{H}(\pi_\theta(\cdot|x))
> \end{aligned}
> $$
> 有
> $$
> \begin{aligned}
> J_{RL}(\theta;x)
> &=\mathbb{E}_{y\sim\pi_\theta(\cdot|x)}[r(x,y)]-\beta\cdot D_{KL}[\pi_\theta(\cdot|x)||\pi_{\theta_0}(\cdot|x)]+\eta\cdot \mathcal{H}(\pi_\theta(\cdot|x))\\
> &=\mathbb{E}_{y\sim\pi_\theta(\cdot|x)}[r(x,y) -\beta \left(\log \pi_\theta(y|x) - \log \pi_{\theta_0}(y|x)\right) - \eta \log \pi_\theta(y|x)]\\
> &=\mathbb{E}_{y\sim\pi_\theta(\cdot|x)}[r(x,y) -(\beta+\eta) \log \pi_\theta(y|x) +\beta \log \pi_{\theta_0}(y|x)]\\
> &=-(\beta+\eta)\mathbb{E}_{y\sim\pi_\theta(\cdot|x)}\left[\log \pi_\theta(y|x)-\frac{r(x,y)}{(\beta+\eta)}- \frac{\beta}{\beta+\eta}\log\pi_{\theta_0}(y|x)\right]\\
> &=-(\beta+\eta)\mathbb{E}_{y\sim\pi_\theta(\cdot|x)}\left[\log \pi_\theta(y|x)- \log\left(\pi_{\theta_0}(y|x)^{\frac{\beta}{\beta+\eta}}\exp\left(\frac{r(x,y)}{(\beta+\eta)}\right)\right)\right]\\
> &==-(\beta+\eta)\mathbb{E}_{y\sim\pi_\theta(\cdot|x)}\left[\log \pi_\theta(y|x)- \log g_{\beta, \eta}(y|x)\right]\\
> &=-(\beta+\eta)\mathbb{E}_{y\sim\pi_\theta(\cdot|x)}\left[\log \pi_\theta(y|x)- \left(\log \pi^*_{\beta, \eta}(y|x) + \log Z_{\beta, \eta}(x)\right)\right]\\
> &=-(\beta+\eta)\mathbb{E}_{y\sim\pi_\theta(\cdot|x)}\left[\log \pi_\theta(y|x)- \log \pi^*_{\beta, \eta}(y|x)\right] + (\beta+\eta)\mathbb{E}_{y\sim\pi_\theta(\cdot|x)}\left[\log Z_{\beta, \eta}(x)\right]\\
> &=-(\beta+\eta)\mathbb{E}_{y\sim\pi_\theta(\cdot|x)}\left[\log \pi_\theta(y|x)- \log \pi^*_{\beta, \eta}(y|x)\right] + \log Z_{\beta, \eta}(x) \quad \text{对于固定的 $x$ 来说，$Z(x)$是一个不依赖于 $y$ 的常数} \\
> &=-(\beta+\eta)\cdot D_{KL}[\pi_\theta(\cdot|x)||\pi_{\beta,\eta}^*(\cdot|x)] + \log Z_{\beta, \eta}(x)
> \end{aligned}
> $$
> 其中
> $$
> Z_{\beta,\eta}(x) = \sum\limits_y g_{\beta,\eta}(y|x) = \sum\limits_y \left(\pi_{\theta_0}(y|x)^{\frac{\beta}{\beta+\eta}}\exp\left(\frac{r(x,y)}{(\beta+\eta)}\right)\right)\\
> \pi^*_{\beta, \eta}(y|x)=\dfrac{1}{Z_{\beta, \eta}(x)}g_{\beta, \eta}(y|x)=\dfrac{1}{Z_{\beta, \eta}(x)}\left(\pi_{\theta_0}(y|x)^{\frac{\beta}{\beta+\eta}}\exp\left(\frac{r(x,y)}{(\beta+\eta)}\right)\right)
> $$
>
> - 仅有 KL 正则化，即 $\eta = 0$，有
>   $$
>   \pi^*(y|x) \propto g_{\beta,0}(y) = \pi_{\theta_0}(y|x)^{\frac{\beta}{\beta+0}} \exp \left( \frac{r(x,y)}{\beta + 0} \right) = \pi_{\theta_0}(y|x) \exp \left( \frac{r(x,y)}{\beta} \right)
>   $$
>
> - 仅有熵正则化，即 $\beta = 0$​，有
>   $$
>   \pi^*(y|x) \propto g_{0,\eta}(y) = \pi_{\theta_0}(y)^{\frac{0}{0+\eta}} \exp \left( \frac{r(x,y)}{0 + \eta} \right) = \exp \left( \frac{r(x,y)}{\eta} \right)
>   $$
>   这表明在没有 $\pi_{\theta_0}$ 约束时，最优解是一个基于指数奖励的玻尔兹曼分布

带回 $J_{RL}$​，得
$$
\begin{aligned}
J_{RL}(\theta;x)
&=\mathbb{E}_{y\sim\pi_\theta(\cdot|x)}[r(x,y)]-\beta\cdot D_{KL}[\pi_\theta(\cdot|x)||\pi_{\theta_0}(\cdot|x)]\\
&=\mathbb{E}_{y\sim\pi_\theta(\cdot|x)}\left[ \beta\log\left(\frac{\pi^{*}(y|x)}{\pi_{\theta_{0}}(y|x)} \right)+\beta\log Z(x) \right]-\beta\cdot D_{KL}[\pi_\theta(\cdot|x)||\pi_{\theta_0}(\cdot|x)]\\
&=\beta\cdot \mathbb{E}_{y\sim\pi_\theta(\cdot|x)}\left[ \log\left(\frac{\pi^{*}(y|x)}{\pi_{\theta_{0}}(y|x)} \right)\right]+\beta\log Z(x) -\beta\cdot D_{KL}[\pi_\theta(\cdot|x)||\pi_{\theta_0}(\cdot|x)]\\
&=\beta\sum_y \pi_\theta(y|x)\log\left(\frac{\pi^{*}(y|x)}{\pi_{\theta_{0}}(y|x)} \right)+\beta\log Z(x)-\beta\sum_y \pi_\theta(y|x)\log\left(\frac{\pi_\theta(y|x)}{\pi_{\theta_{0}}(y|x)} \right)\\
&=-\beta\sum_y \pi_\theta(y|x)\log\left(\frac{\pi_{\theta}(y|x)}{\pi^{*}(y|x)} \right)+\beta\log Z(x)\\
&=-\beta\cdot D_{KL}[\pi_\theta(\cdot|x)||\pi^*(\cdot|x)]+\beta\log Z(x)
\end{aligned}
$$
其中 $\log Z(x)$ 与 $\pi_\theta$ 无关

**Reverse KL 倾向于 mode seeking 的特性**——策略会集中在参考分布的高概率区域，可能牺牲多样性

### KL 推导

我们先把 KL 散度也写成期望形式：
$$
D_{KL}[\pi_\theta||\pi_{\theta_0}] = \mathbb{E}_{y\sim\pi_\theta} [\log \pi_\theta(y|x) - \log \pi_{\theta_0}(y|x)]
$$
代入原式，合并期望：
$$
J_{RL}(\theta;x) = \mathbb{E}_{y\sim\pi_\theta(\cdot|x)} \left[ r(x,y) - \beta \left( \log \pi_\theta(y|x) - \log \pi_{\theta_0}(y|x) \right) \right]
$$
现在，我们使用概率链式法则来分解 $\log \pi(y|x)$ 项：
$$
\log \pi_\theta(y|x) - \log \pi_{\theta_0}(y|x) = \sum_{t=1}^T \left( \log \pi_\theta(y_t|x, y_{<t}) - \log \pi_{\theta_0}(y_t|x, y_{<t}) \right)
$$
将这个和式代入 $J_{RL}$：
$$
\begin{aligned}
J_{RL}(\theta;x) 
&= \mathbb{E}_{y\sim\pi_\theta(\cdot|x)} \left[ r(x,y) - \beta \sum_{t=1}^T \left( \log \pi_\theta(y_t|x, y_{<t}) - \log \pi_{\theta_0}(y_t|x, y_{<t}) \right) \right]\\
&= \mathbb{E}_{y\sim\pi_\theta(\cdot|x)} \left[ r(x,y) + \beta \sum_{t=1}^T ( -\log \pi_\theta(y_t|x, y_{<t})) - \beta \sum_{t=1}^T(-\log \pi_{\theta_0}(y_t|x, y_{<t}) ) \right]\\
&= \mathbb{E}_{y\sim\pi_{\theta_{old}}(\cdot|x)} \left[ \frac{\pi_\theta(y|x)}{\pi_{\theta_{old}}(y|x)} \left( r(x,y) - \beta \sum_{t=1}^T \log \frac{\pi_\theta(y_t|x, y_{<t})}{\pi_{\theta_0}(y_t|x, y_{<t})} \right) \right]
\end{aligned}\tag{1}\\
$$
根据 KL 散度的定义，我们有：

$$
D_{KL}[\pi_\theta(y|x) || \pi_{\theta_0}(y|x)] = \mathbb{E}_{y \sim \pi_\theta(\cdot|x)} \left[ \log \frac{\pi_\theta(y|x)}{\pi_{\theta_0}(y|x)} \right]
$$
对于自回归模型（如 LLM），一个序列的概率等于每一步条件概率的乘积：

$$
\pi(y|x) = \prod_{t=1}^T \pi(y_t | y_{<t}, x)
$$
所以有
$$
D_{KL}[\pi_\theta(y|x) || \pi_{\theta_0}(y|x)] = \mathbb{E}_{y \sim \pi_\theta(\cdot|x)} \left[ \sum_{t=1}^T \log \frac{\pi_\theta(y_t | y_{<t}, x)}{\pi_{\theta_0}(y_t | y_{<t}, x)} \right] =\sum_{t=1}^T \mathbb{E}_{y \sim \pi_\theta(\cdot|x)} \left[ \log \frac{\pi_\theta(y_t | y_{<t}, x)}{\pi_{\theta_0}(y_t | y_{<t}, x)} \right]
$$
让我们来仔细分析求和中的任意一项 $Term_t$：

$$
Term_t = \mathbb{E}_{y \sim \pi_\theta(\cdot|x)} \left[ \log \frac{\pi_\theta(y_t | y_{<t}, x)}{\pi_{\theta_0}(y_t | y_{<t}, x)} \right]
$$
这里的期望 $\mathbb{E}_{y \sim \pi_\theta(\cdot|x)}$ 是对整个轨迹 $y = (y_1, ..., y_T)$ 求的，但是方括号中的表达式只依赖于 $y_{<t}$ 和 $y_t$，它与 $y_{>t}$ ( $t$ 时刻之后的所有 token) 无关

由全概率公式 $\mathbb{E}[Y]=\mathbb{E}_X[E(Y|X)]$​，得
$$
Term_t = \mathbb{E}_{y_{<t} \sim \pi_\theta(\cdot|x)} \left[ \mathbb{E}_{y_t \sim \pi_\theta(\cdot|x,y_{<t})} \left[ \mathbb{E}_{y_{>t} \sim \pi_\theta(\cdot|x,y_{\le t})} \left[\log \frac{\pi_\theta(y_t | y_{<t}, x)}{\pi_{\theta_0}(y_t | y_{<t}, x)} \right] \right] \right]
$$
最内层的期望变量是 $y_{>t}$，但是内部函数不包含任何 $y_{>t}$，所以对于 $y_{>t}$​，内部函数为一个常量，即
$$
\mathbb{E}_{y_{>t} \sim \pi_\theta(\cdot|x, y_{\le t})} \left[\log \frac{\pi_\theta(y_t | y_{<t}, x)}{\pi_{\theta_0}(y_t | y_{<t}, x)} \right]=\log \frac{\pi_\theta(y_t | y_{<t}, x)}{\pi_{\theta_0}(y_t | y_{<t}, x)}
$$
所以有
$$
Term_t = \mathbb{E}_{y_{<t} \sim \pi_\theta(\cdot|x)} \left[ \mathbb{E}_{y_t \sim \pi_\theta(\cdot|x,y_{<t})} \left[ \log \frac{\pi_\theta(y_t | y_{<t}, x)}{\pi_{\theta_0}(y_t | y_{<t}, x)} \right] \right]
$$
观察内部函数，可以发现
$$
\mathbb{E}_{y_t \sim \pi_\theta(\cdot|x,y_{<t})} \left[ \log \frac{\pi_\theta(y_t | y_{<t}, x)}{\pi_{\theta_0}(y_t | y_{<t}, x)} \right]=D_{KL}[\pi_\theta(\cdot|x,y_{<t})||\pi_{\theta_0}(\cdot|x,y_{<t})]
$$
所以
$$
Term_t = \mathbb{E}_{y_{<t} \sim \pi_\theta(\cdot|x)} \left[ D_{KL}[\pi_\theta(\cdot|x,y_{<t})||\pi_{\theta_0}(\cdot|x,y_{<t})] \right]
$$
综上
$$
D_{KL}[\pi_\theta(y|x) || \pi_{\theta_0}(y|x)] = \sum_{t=1}^T \mathbb{E}_{y_{<t} \sim \pi_\theta(\cdot|x)} \left[ D_{KL}[\pi_\theta(\cdot|x,y_{<t})||\pi_{\theta_0}(\cdot|x,y_{<t})] \right]
$$
对 $y_{<t}$ 求期望，和对完整的 $y$ 求期望，结果是完全一样的（因为 $y_t$ 及之后的部分会被自动积分/求和掉），即

$$
\mathbb{E}_{y_{<t} \sim \pi_\theta(\cdot|x)} [ f(y_{<t}) ] = \mathbb{E}_{y \sim \pi_\theta(\cdot|x)} [ f(y_{<t}) ]
$$
所以
$$
\begin{aligned}
D_{KL}[\pi_\theta(y|x) || \pi_{\theta_0}(y|x)] 
&= \sum_{t=1}^T \mathbb{E}_{y \sim \pi_\theta(\cdot|x)} \left[ D_{KL}[\pi_\theta(\cdot|x,y_{<t})||\pi_{\theta_0}(\cdot|x,y_{<t})] \right]\\
&=\mathbb{E}_{y \sim \pi_\theta} \left[ \sum_{t=1}^T D_{KL}[\pi_\theta(\cdot|x,y_{<t})||\pi_{\theta_0}(\cdot|x,y_{<t})] \right]
\end{aligned}
$$
即 RL 的通用目标为
$$
\begin{aligned}
J_{RL}(\theta;x) 
&= \mathbb{E}_{y\sim\pi_\theta(\cdot|x)} \left[ r(x,y) - \beta \sum_{t=1}^T D_{KL}[\pi_\theta(\cdot|x,y_{<t})||\pi_{\theta_0}(\cdot|x,y_{<t})] \right]\\
&= \mathbb{E}_{y\sim\pi_\theta(\cdot|x)} \left[ r(x,y) + \beta \sum_{t=1}^T \mathcal{H}(\pi_\theta(\cdot|x,y_{<t}))-\beta \sum_{t=1}^T CE(\pi_\theta(\cdot|x,y_{<t}),\pi_{\theta_0}(\cdot|x,y_{<t}))\right]\\
&= \mathbb{E}_{y\sim\pi_{\theta_{old}}(\cdot|x)} \left[ \frac{\pi_\theta(y|x)}{\pi_{\theta_{old}}(y|x)} \left( r(x,y) + \beta \sum_{t=1}^T \mathcal{H}(\pi_\theta(\cdot|x,y_{<t}))-\beta \sum_{t=1}^T CE(\pi_\theta(\cdot|x,y_{<t}),\pi_{\theta_0}(\cdot|x,y_{<t}))\right) \right]
\end{aligned}\tag{2}
$$
**对于公式 (1) 与 公式 (2)**，虽然在期望 $\mathbb{E}_{y \sim \pi_\theta}$ 内部的两个 KL 惩罚项对于 **单次采样 $y$** 来说是 **不相等** 的，但它们在 $\pi_\theta$ 分布下的 **期望是相等**的（都等于序列级的 $D_{KL}$）。因此，两个 $J_{RL}$ 的表达式是等价的

对于单次采样，我们设 $y = (y_1, ..., y_T)$ 是一个从 $\pi_\theta$ 中采样得到的 **具体序列**

- 公式 (1) 的单次采样惩罚项 $K_1(y)$​：
  $$
  K_1(y) = \beta \sum_{t=1}^T \left( \log \pi_\theta(y_t|x, y_{<t}) - \log \pi_{\theta_0}(y_t|x, y_{<t}) \right)
  $$

- 公式 (2) 的单次采样惩罚项 $K_2(y)$​：
  $$
  K_2(y) = \beta \sum_{t=1}^T D_{KL}[\pi_\theta(\cdot|x,y_{<t})||\pi_{\theta_0}(\cdot|x,y_{<t})]
  $$

**核心区别：点估计 vs 分布估计**

| **对比维度**     | **惩罚项1**                                                  | **惩罚项2**                                                  |
| ---------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **计算对象**     | **一个标量**                                                 | **一个分布**                                                 |
| **计算内容**     | $t$ 时刻 **实际采样的词 $y_t$** 的 log-prob 差异             | $t$ 时刻给定前缀 $y_{<t}$ 后，两个策略在 **整个词汇表** 上的KL散度 |
| **计算可行性**   | **计算可行**，模型只需要计算一个 token $y_t$ 的概率          | **计算极其昂贵**，模型需要在词汇表的所有词 token $v$ 上计算概率，然后求期望 |
| **统计性质**     | 序列KL散度的 **高方差蒙特卡洛估计（k1 估计）**               | 序列 KL 散度的 **另一种估计**（它本身是一个期望之和）        |
| **在RL中的角色** | **PPO算法的实现**，这是在单次采样后实际计算并用于梯度更新的值 | **理论分析**，用于证明序列KL和单步KL之间的关系               |

- 对于公式 (2) ，其是一个理论公式，熵和交叉熵本身也为期望，计算可行性差。它可以拆分为 **奖励期望+熵和-交叉熵和**，分别理解即

  - **最大化奖励**：策略 $\pi_\theta$ 应学会生成能从奖励模型 $r$ 中获得高分的序列 $y$
  - **最大化熵**：鼓励策略 $\pi_\theta$ 保持其输出的 **多样性**，防止模式崩溃（Mode Collapse）
  - **最小化交叉熵**：要求 $\pi_\theta$ 生成的样本 **必须让 Reference 模型 $\pi_{\theta_0}$ 也觉得合理**，也即 **最小化 Reference 模型上的困惑度**

- 对于公式 (1) ，其是理论公式推向实际应用的过渡，其通过蒙特卡洛估计实现计算的可行性

  - $-\log \pi_\theta(y_t|x, y_{<t})$ 估计熵

  - $-\log \pi_{\theta_0}(y_t|x, y_{<t})$ 估计交叉熵

### KL 散度的 k1、k2、k3 估计

详情请参考：https://xihuai18.github.io/reinforcement-learning/2025/12/01/kl-estimators-cn.html

这个 blog 从 RL 是最小化 reverse KL 散度（即 RL with KL penalty）的假设出发，详细讲述了 k1、k2、k3 估计在 on-policy 与 off-policy 的情况下，哪些是更好、更合理的；并且清楚地说明了 KL penalty in reward 和 KL penalty in loss 的区别

<img src="assets/image-20251214132505708.png" alt="image-20251214132505708" style="zoom:80%;" />

<img src="assets/image-20251214132645093.png" alt="image-20251214132645093" style="zoom:80%;" />

> 个人观点：
>
> 但是并未解释到底是否需要 KL penalty，如果没有的话，RL 是最小化反向 KL 散度的假设就不成立

### RL 分解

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

### Reference

- https://xihuai18.github.io/reinforcement-learning/2025/12/01/kl-estimators-cn.html
- [[2510.18874\] Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting](https://arxiv.org/abs/2510.18874)
- https://www.mlpod.com/732.html

