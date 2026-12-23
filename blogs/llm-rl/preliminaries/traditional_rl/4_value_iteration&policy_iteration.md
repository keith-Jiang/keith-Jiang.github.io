# 值迭代与策略迭代——解贝尔曼最优方程

### 4.1 值迭代（value iteration）

- **压缩映射原理的直接应用，直接解贝尔曼最优方程，即 $v_{k+1}=\max\limits_{\pi\in\Pi}(r_\pi+\gamma P_\pi v_k)$**，分为两步

#### 4.1.1 策略更新（policy update）

- **先求右式的最大值**

- **$\pi_{k+1}=\arg \max\limits_\pi(r_\pi+\gamma P_\pi v_k)$**

等式形式如下：
$$
\begin{align}
    \pi_{k+1}(s)&= \arg\max\limits_{\pi}\sum\limits_{a}\pi(a|s)\left[ \sum\limits_{r}p(r|s,a)r+\gamma \sum\limits_{s'}p(s'|s,a)v_{k}(s')\right]\\
    		  &= \arg\max\limits_{\pi}\sum\limits_{a}\pi(a|s)q_{k}(s,a)
\end{align}
$$
要求该式，可直接取贪婪策略（greedy policy）如下，
$$
\pi_{k+1}(a|s)=\begin{cases}
				1,\quad &a=a_k^*(s)\\
				0,\quad &a\neq a_k^*(s)
\end{cases}
$$
其中，$a_k^*(s)=\arg\max\limits_{a}q_k(a,s)$，即选取了状态 $s$ 下动作价值最大的动作

#### 4.1.2 值更新（value update）

- $v_{k+1}=r_{\pi_{k+1}}+\gamma P_{\pi_{k+1}} v_k$

**$v_k$ 仅是某次迭代未收敛的值，并非状态价值，不满足贝尔曼方程（$v_k=r_{\pi_{k+1}}+\gamma P_{\pi_{k+1}v_k},v_k=r_{\pi_{k}}+\gamma P_{\pi_{k}v_k}$）；同样，$q_k$ 也不是动作价值**

等式形式如下：
$$
\begin{align}
    v_{k+1}&= \sum\limits_{a}\pi_{k+1}(a|s)\left[ \sum\limits_{r}p(r|s,a)r+\gamma \sum\limits_{s'}p(s'|s,a)v_{k}(s')\right]\\
    	   &= \sum\limits_{a}\pi_{k+1}(a|s)q_k(s,a)
\end{align}
$$
若取贪婪策略，则 $v_{k+1}(s)=\max\limits_{a}q_k(s,a)$

**流程总结：$v_k(s)\to q_k(s,a)\to \text{new greedy policy}\ \pi_{k+1}(a|s)\to \text{new value}\  v_{k+1}=\max\limits_{a}q_k(s,a)$** 

<img src="3.3.0.4_value_iteration&policy_iteration.assets/961937fbb19e9674f15503b7c3f85c2.jpg" alt="961937fbb19e9674f15503b7c3f85c2" style="zoom: 50%;" />

给出一个初始值（每个状态初值都一样），遍历每个状态，再遍历每个动作，根据目前值计算动作值（注意这里的动作价值不是严格定义里的，因为后面的 $v_k$ 并非动作价值，仅是一个值而已），

1. 第一步：利用贪婪策略选择动作值最大的动作
2. 第二步：更新状态值，实际上这里的状态值就是之前动作值

#### 4.1.3 样例

<img src="3.3.0.4_value_iteration&policy_iteration.assets/image-20250901100447609.png" alt="image-20250901100447609" style="zoom:80%;" />

对于每一个状态与每一个动作，有

<img src="3.3.0.4_value_iteration&policy_iteration.assets/image-20250901100553895.png" alt="image-20250901100553895" style="zoom:80%;" />

- $k=0$ 时，设初值 $v_0(s_1)=v_0(s_2)=v_0(s_3)=v_0(s_4)=0$，于是

  <img src="3.3.0.4_value_iteration&policy_iteration.assets/image-20250901100705692.png" alt="image-20250901100705692" style="zoom:80%;" />

  由贪婪策略得，$\pi_1(a_5|s_1)=1,\pi_1(a_3|s_2)=1,\pi_1(a_2|s_3)=1,\pi_1(a_5|s_4)=1$，此时 $v_1(s_1)=0,v_1(s_2)=1,v_1(s_3)=1,v_1(s_4)=1$

- $k=1$ 时，将状态值代入，得

  <img src="3.3.0.4_value_iteration&policy_iteration.assets/image-20250901101002567.png" alt="image-20250901101002567" style="zoom:80%;" />

  由贪婪策略得，$\pi_2(a_1,s_1)=1,\pi_2(a_3,s_2)=1,\pi_2(a_2,s_3)=1,\pi_2(a_5,s_4)=1$，此时 $v_2(s_1)=\gamma 1,v_2(s_2)=1+\gamma 1,v_2(s_3)=1+\gamma 1,v_2(s_4)=1+\gamma 1$

- 可得最优策略

### 4.2 策略迭代（policy iteration）

- **不直接解决 $v_{k+1}=\max\limits_{\pi\in\Pi}(r_\pi+\gamma P_\pi v_k)$**，分为两步

#### 4.2.1 策略评估（policy evaluation）

- **根据给定的策略计算该策略下的状态价值：$v_{\pi_k}=r_{\pi_k}+\gamma P_{\pi_k}v_{\pi_k}$**

等式形式（利用迭代法求解贝尔曼方程，因为每个策略都有其对应的贝尔曼方程，这是在求该策略下每个状态的状态价值）：
$$
\begin{align}
    v_{\pi_{k}}^{(j+1)}(s)&= \sum\limits_{a}\pi_{k}(a|s)\left[ \sum\limits_{r}p(r|s,a)r+\gamma \sum\limits_{s'}p(s'|s,a)v_{\pi_k}^{(j)}(s')\right]\\
    v_{\pi_{k}}^{(j+1)}&=r_\pi+\gamma P_\pi v_{\pi_{k}}^{(j)},\quad k=0,1,2,\cdots
\end{align}
$$
当 $j>T$ 或 $||v_{\pi_{k}}^{(j+1)}-v_{\pi_k}^{(j)}||<\varepsilon$ 时迭代停止

#### 4.2.2 策略改进（policy improvement）

- $\pi_{k+1}=\arg\max\limits_{\pi}(r_\pi+\gamma P_\pi v_{\pi_k})$

等式形式：
$$
\begin{align}
\pi_{k+1}(s)&= \arg \max\limits_{\pi}\sum\limits_a\pi(a|s)\left[ \sum\limits_{r}p(r|s,a)r+\gamma \sum\limits_{s'}p(s'|s,a)v_{\pi_k}(s')\right]\\
			&= \arg\max\limits_\pi\sum\limits_{a}\pi(a|s)q_{\pi_k}(s,a)
\end{align}
$$
其中，$q_{\pi_k}(s,a)$为对应策略 $\pi_k$ 的动作价值，令 $a_k^*(s)=\arg\max\limits_a q_{\pi_k}(s,a)$ 可以得到贪婪策略如下：
$$
\pi_{k+1}(a|s)=\begin{cases}
				1,\quad &a=a_k^*(s)\\
				0,\quad &a\neq a_k^*(s)
\end{cases}
$$

> 引理：如果 $\pi_{k+1}=\arg\max\limits_{\pi}(r_\pi+\gamma P_\pi v_{\pi_k})$，则 $v_{\pi_{k+1}}\geqslant v_{\pi_k}$
>
> Proof.
>
> 因为 $v_{\pi_{k+1}},v_{\pi_k}$ 为状态价值，所以其满足贝尔曼方程：
> $$
> v_{\pi_{k+1}}=r_{\pi_{k+1}}+\gamma P_{\pi_{k+1}}v_{\pi_{k+1}}\\
> v_{\pi_{k}}=r_{\pi_{k}}+\gamma P_{\pi_{k}}v_{\pi_{k}}
> $$
> 而 $\pi_{k+1}=\arg\max\limits_{\pi}(r_\pi+\gamma P_\pi v_{\pi_k})$，说明 $r_{\pi_{k+1}}+\gamma P_{\pi_{k+1}}v_{\pi_k} \geqslant r_{\pi_{k}}+\gamma P_{\pi_{k}}v_{\pi_k}$
>
> 所以 
> $$
> \begin{aligned}
> v_{\pi_k}-v_{\pi_{k+1}}&=(r_{\pi_{k}}+\gamma P_{\pi_{k}}v_{\pi_k})-(r_{\pi_{k+1}}+\gamma P_{\pi_{k+1}}v_{\pi_{k+1}})\\
> &\leqslant (r_{\pi_{k+1}}+\gamma P_{\pi_{k+1}}v_{\pi_k})-(r_{\pi_{k+1}}+\gamma P_{\pi_{k+1}}v_{\pi_{k+1}})\\
> &\leqslant \gamma P_{\pi_{k+1}}(v_{\pi_k}-v_{\pi_{k+1}})\leqslant \gamma^2 P^2_{\pi_{k+1}}(v_{\pi_k}-v_{\pi_{k+1}})\leqslant \cdots\leqslant \gamma^n P^n_{\pi_{k+1}}(v_{\pi_k}-v_{\pi_{k+1}})
> \end{aligned}
> $$
> 当 $n\to\infty$ 时，右式趋于 0，得证

> 定理：策略迭代最终会收敛，得到最优状态价值与最优策略
>
> Proof.
>
> 我们引出值迭代的序列 $\lbrace v_k\rbrace_{k=0}^{\infty}$，有
> $$
> v_{k+1}=f(v_k)=\max\limits_\pi(r_\pi+\gamma P_\pi v_k)
> $$
> 我们已知 $k\to \infty$ 时，有 $v_k\to v^*$
>
> $k=0$ 时，对于任意 $\pi_0$，总能找到 $v_0$ 使得 $v_{\pi_0}\geqslant v_0$
>
> 假设 $k\geqslant 0$ 时，总有 $v_{\pi_k}\geqslant v_k$，由数学归纳法，我们需要证明 $k+1$ 时，有 $v_{\pi_{k+1}}\geqslant v_{k+1}$
> $$
> \begin{aligned}
> v_{\pi_{k+1}}-v_{k+1}&=(r_{\pi_{k+1}}+\gamma P_{\pi_{k+1}}v_{\pi_{k+1}})-\max\limits_\pi(r_\pi+\gamma P_\pi v_k)\\
> &\geqslant (r_{\pi_{k+1}}+\gamma P_{\pi_{k+1}}v_{\pi_{k}})-\max\limits_\pi(r_\pi+\gamma P_\pi v_k)\\
> &= (r_{\pi_{k+1}}+\gamma P_{\pi_{k+1}}v_{\pi_{k}})-(r_{\pi_k'}+\gamma P_{\pi_k'} v_k)\quad (\text{假设 }\pi_k'=\arg\max\limits_\pi(r_\pi+\gamma P_\pi v_k))\\
> &\geqslant (r_{\pi_{k}'}+\gamma P_{\pi_{k}'}v_{\pi_{k}})-(r_{\pi_k'}+\gamma P_{\pi_k'} v_k)\\
> &=\gamma P_{\pi_k'}(v_{\pi_k}-\pi_k)
> \end{aligned}
> $$
> 因为 $P_{\pi_{k}'}$ 非负，且 $v_{\pi_k}\geqslant v_k$，所以得证 $v_{\pi_{k+1}}\geqslant v_{k+1}$
>
> 由夹逼定理知 $v_{\pi_k}$ 收敛于 $v^*$

**上面的证明过程也说明了策略迭代的收敛速度快于值迭代**

**流程总结：$\pi_{k}\to v_{\pi_k}\to \pi_{k+1} \to v_{\pi_{k+1}}\to \cdots$** 

<img src="3.3.0.4_value_iteration&policy_iteration.assets/db788a216ee692da36a688e1bedcb6c-1706605076487-3.jpg" alt="db788a216ee692da36a688e1bedcb6c" style="zoom:67%;" />

给定一个初始策略，

- 第一步：遍历每个状态，利用迭代法解贝尔曼方程求解每个状态的状态价值
- 第二步：遍历每个状态，再遍历每个动作，根据状态价值计算动作价值，而每个状态利用贪婪策略选择动作价值最大的动作，组成一个新的策略

#### 4.2.3 样例

<img src="3.3.0.4_value_iteration&policy_iteration.assets/image-20250901135942344.png" alt="image-20250901135942344" style="zoom:80%;" />

- $k=0$ 时，$v_{\pi_0}(s_1)=-1+\gamma v_{\pi_0}(s_1),v_{\pi_0}(s_2)=0+\gamma v_{\pi_0}(s_1)$，设初值为 0，由迭代法有

  <img src="3.3.0.4_value_iteration&policy_iteration.assets/image-20250901140317103.png" alt="image-20250901140317103" style="zoom:80%;" />

  解得 $v_{\pi_0}(s_1)=-10,v_{\pi_0}(s_2)=-9$

  <img src="3.3.0.4_value_iteration&policy_iteration.assets/image-20250901140425694.png" alt="image-20250901140425694" style="zoom:80%;" />

  代入可得

  <img src="3.3.0.4_value_iteration&policy_iteration.assets/image-20250901140444647.png" alt="image-20250901140444647" style="zoom:80%;" />

  于是 $\pi_1(a_r|s_1)=0,\pi_1(a_0|s_2)=1$

- 得到最优策略

### 4.3 截断策略迭代（truncated policy iteration）

$$
\begin{aligned}
&\text{policy iteration:}\  \pi_0\to v_{\pi_0}\to\pi_1\to v_{\pi_1}\to v_2\to v_{\pi_2}\to\cdots\\
&\text{value iteration:}\qquad\quad v_0\to\pi'_1\to v_1\to \pi'_2\to v_2\to \cdots
\end{aligned}
$$

<img src="3.3.0.4_value_iteration&policy_iteration.assets/ad7ddf15da12ace09a37be030b276dd.jpg" alt="ad7ddf15da12ace09a37be030b276dd" style="zoom: 50%;" />

前三步中，值迭代和策略迭代相同，第四步中值迭代求解 $v_{\pi_1}$ 只用了 1 步，而策略迭代用了无穷步，截断策略迭代在之中达到了一个 tradeoff，即 **截断策略迭代在 policy evaluation 中只迭代 $j$ 步**

<img src="3.3.0.4_value_iteration&policy_iteration.assets/d12363f1ff55069317ab8b207d6f92c.jpg" alt="d12363f1ff55069317ab8b207d6f92c" style="zoom: 50%;" />

<img src="3.3.0.4_value_iteration&policy_iteration.assets/217b27caf1317c5961060667820117a.jpg" alt="217b27caf1317c5961060667820117a" style="zoom:67%;" />

<img src="3.3.0.4_value_iteration&policy_iteration.assets/image-20250901142134035.png" alt="image-20250901142134035" style="zoom:80%;" />