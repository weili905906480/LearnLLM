# RoPE 逐行算例与 rotate_half「前后对调」原理详解

> 对应源码：`model/model_minimind.py`
> - `precompute_freqs_cis`：[model_minimind.py:112-128](../model/model_minimind.py#L112-L128)
> - `apply_rotary_pos_emb` + `rotate_half`：[model_minimind.py:130-134](../model/model_minimind.py#L130-L134)

本文回答两个问题：

1. `precompute_freqs_cis` / `apply_rotary_pos_emb` 每一行代码做了什么，**代码行、解释、数值严格一一对应**。
2. `rotate_half` 那句「后半段取负、前半段原样、前后对调」背后是什么数学原理。

---

## 0. 统一约定（全文只用这一套参数）

为了让每一行都能手算，全文使用一套玩具配置，**中途不更换**：

| 参数 | 取值 |
|---|---|
| `dim`（= head_dim） | **4**（`dim//2 = 2` 对维度） |
| `rope_base` | **10000** |
| `end`（最大位置数） | **8**（位置 0~7） |
| 追踪的目标位置 | **pos = 1** |
| 该位置的输入向量 `q` | `[1, 2, 3, 4]` |

全文用到的三角函数值（四舍五入到 3 位小数）：

```
cos(1.0) = 0.540    sin(1.0) = 0.841
cos(0.01) = 1.000   sin(0.01) = 0.010
```

> 真实配置是 `dim=96`、`base=rope_theta=1e6`，公式完全同构，仅维度数不同，见文末 §5。

---

## 1. `precompute_freqs_cis` 逐行算例

### 1.1 第 113 行：算逆频率

```python
freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0
```

**解释**：算出 `dim//2` 个逆频率 `freqs[i] = base^(-2i/dim)`，同时给 `attn_factor` 默认值 `1.0`。

**逐步数值**（dim=4, base=10000）：

| 子表达式 | 结果 |
|---|---|
| `torch.arange(0, 4, 2)` | `[0, 2]` |
| `[: (4 // 2)]` = `[:2]` | `[0, 2]`（不变） |
| `.float() / 4` | `[0.0, 0.5]` |
| `10000 ** [0.0, 0.5]` | `[1.0, 100.0]` |
| `1.0 / [1.0, 100.0]` | `[1.0, 0.01]` |

→ **`freqs = [1.0, 0.01]`，`attn_factor = 1.0`**。

两个频率对：`θ0 = 1.0`（转得快）、`θ1 = 0.01`（转得慢）。

### 1.2 第 114–123 行：YaRN 缩放（默认跳过）

```python
if rope_scaling is not None:
    ...
```

**解释**：默认 `rope_scaling=None`（`inference_rope_scaling=False`），整块跳过，`freqs` 保持 `[1.0, 0.01]` 不变。YaRN 只在开启长度外推时才参与，本算例不涉及。

### 1.3 第 124 行：位置索引

```python
t = torch.arange(end, device=freqs.device)
```

**数值**：`t = [0, 1, 2, 3, 4, 5, 6, 7]`（8 个位置）。

### 1.4 第 125 行：外积得到旋转角矩阵

```python
freqs = torch.outer(t, freqs).float()
```

**解释**：外积 `freqs[pos, i] = pos × freqs[i]`，得到「位置 × 频率对」的旋转角，形状 `[8, 2]`。

**数值**（完整 8 行）：

```
         i=0     i=1
pos=0    0.0     0.00
pos=1    1.0     0.01    ← 我们关注这行
pos=2    2.0     0.02
pos=3    3.0     0.03
pos=4    4.0     0.04
pos=5    5.0     0.05
pos=6    6.0     0.06
pos=7    7.0     0.07
```

→ 位置 1 的两个旋转角：**θ0 = 1.0 rad，θ1 = 0.01 rad**。

### 1.5 第 126 行：取 cos 并复制一份

```python
freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
```

**解释**：对旋转角取 cos，再沿最后一维**复制一份**（2 → 4），把「频率对」展开到 `head_dim` 维。复制的原因见 §3（半分割配对）。

**数值**（取 pos=1 那一行）：

```
cos(freqs[1]) = [cos(1.0), cos(0.01)] = [0.540, 1.000]
cat → [0.540, 1.000, 0.540, 1.000]
× 1.0 → 不变
```

→ **`freqs_cos[1] = [0.540, 1.000, 0.540, 1.000]`**。

### 1.6 第 127 行：取 sin 并复制一份

```python
freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
```

**数值**：

```
sin(freqs[1]) = [sin(1.0), sin(0.01)] = [0.841, 0.010]
cat → [0.841, 0.010, 0.841, 0.010]
```

→ **`freqs_sin[1] = [0.841, 0.010, 0.841, 0.010]`**。

---

## 2. `apply_rotary_pos_emb` 逐行算例

输入：`q = [1, 2, 3, 4]`，`cos = freqs_cos[1]`，`sin = freqs_sin[1]`（即 §1 算出的两个向量）。

### 2.1 第 131 行：rotate_half

```python
def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
```

**数值**：

```
x[..., 4//2:] = x[..., 2:] = [3, 4] → 取负 = [-3, -4]
x[..., :2]                   = [1, 2]
cat → [-3, -4, 1, 2]
```

→ **`rotate_half(q) = [-3, -4, 1, 2]`**。

### 2.2 第 132 行：Q 的旋转

```python
q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
```

**解释**：`q*cos` 实现「cosθ × 恒等」，`rotate_half(q)*sin` 实现「sinθ × 旋转90°」，相加即完整旋转。`unsqueeze_dim=1` 让 `[S, 4]` 的 cos/sin 广播到 `[B, S, heads, 4]`；`.to(q.dtype)` 转回 q 的精度。

**数值**：

```
q * cos            = [1,2,3,4] × [0.540, 1.000, 0.540, 1.000] = [0.540, 2.000, 1.620, 4.000]
rotate_half(q)*sin = [-3,-4,1,2] × [0.841, 0.010, 0.841, 0.010] = [-2.523, -0.040, 0.841, 0.020]
相加               = [-1.983, 1.960, 2.461, 4.020]
```

→ **`q_embed = [-1.983, 1.960, 2.461, 4.020]`**。

### 2.3 验证：对照逐对二维旋转

配对方式是「跨半区」：第 0 对 `(q_0, q_2) = (1, 3)` 用 `θ0=1.0`，第 1 对 `(q_1, q_3) = (2, 4)` 用 `θ1=0.01`：

```
q_0' = 1·cos(1.0) - 3·sin(1.0) = 1×0.540 - 3×0.841 =  0.540 - 2.523 = -1.983  ✓（= 结果第 0 位）
q_1' = 2·cos(0.01) - 4·sin(0.01) = 2×1.000 - 4×0.010 =  2.000 - 0.040 =  1.960  ✓（= 结果第 1 位）
q_2' = 1·sin(1.0) + 3·cos(1.0) = 1×0.841 + 3×0.540 =  0.841 + 1.620 =  2.461  ✓（= 结果第 2 位）
q_3' = 2·sin(0.01) + 4·cos(0.01) = 2×0.010 + 4×1.000 =  0.020 + 4.000 =  4.020  ✓（= 结果第 3 位）
```

四个位置全部对上，说明「向量化的旋转」与「逐对二维旋转」是同一件事。

### 2.4 第 133–134 行：K 的旋转与返回

```python
k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
return q_embed, k_embed
```

**解释**：与 Q 完全同构，只是换成 K。**V 不参与**——RoPE 只给 Q/K 注入位置信息，让 `Q·Kᵀ` 内积自带「相对位置差」。

---

## 3. rotate_half「前后对调」的数学原理

`rotate_half` 那句「后半段取负、前半段原样、前后对调」不是拍脑袋的写法，它背后是一个 2D 几何事实：**「取负再对调」就是对每个二维向量做 90° 旋转**。

### 3.1 目标：每个 pair 要做一次二维旋转

RoPE 把 `head_dim` 拆成 `dim//2` 对坐标，每对 `(a, b)` 要绕原点旋转角度 θ：

$$a' = a\cos\theta - b\sin\theta$$
$$b' = a\sin\theta + b\cos\theta$$

写成 2×2 旋转矩阵：

$$R(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}$$

对每对都要做这件事，但不能用 `for` 循环一对一对算（GPU 上极慢），于是要构造一种「逐元素运算一次算完所有对」的向量化写法。`rotate_half` 就是为这个目的构造出来的。

### 3.2 关键分解：旋转矩阵 = cosθ·恒等 + sinθ·旋转90°

把旋转矩阵拆开：

$$R(\theta) = \cos\theta \cdot \underbrace{\begin{bmatrix}1&0\\0&1\end{bmatrix}}_{I \ \text{恒等}} \;+\; \sin\theta \cdot \underbrace{\begin{bmatrix}0&-1\\1&0\end{bmatrix}}_{J \ \text{旋转90°}}$$

其中 `J = [[0,-1],[1,0]]` 是「逆时针旋转 90°」的矩阵。验证 `J` 对向量 `(a, b)` 的作用：

$$J\begin{bmatrix}a\\b\end{bmatrix} = \begin{bmatrix}0&-1\\1&0\end{bmatrix}\begin{bmatrix}a\\b\end{bmatrix} = \begin{bmatrix}-b\\a\end{bmatrix}$$

**`(a, b) → (-b, a)`，这正是「取负 + 对调」。** 所以：

> **`rotate_half` = 对每个 pair 做一次 90° 旋转。**

于是原旋转公式变成：

$$R(\theta)\cdot\begin{bmatrix}a\\b\end{bmatrix} = \cos\theta\cdot\begin{bmatrix}a\\b\end{bmatrix} + \sin\theta\cdot\begin{bmatrix}-b\\a\end{bmatrix}$$

翻译成代码就是那句 `q * cos + rotate_half(q) * sin`：

- `q * cos` 实现了 **cosθ · I**（恒等方向）
- `rotate_half(q) * sin` 实现了 **sinθ · J**（90° 旋转方向）
- 两项相加 = 完整的任意角度旋转

### 3.3 复数视角：这就是「乘以 e^{iθ}」

把 pair `(a, b)` 看成一个复数 `z = a + i·b`：

- 旋转 90° = 乘以虚数单位 i：

$$i \cdot (a + bi) = ai + bi^2 = -b + ai \quad\Rightarrow\quad (a,b)\to(-b,a)$$

这就是 `rotate_half` 的单对效果（函数名 `precompute_freqs_cis` 里的 `cis` 正是复数极坐标记号 `cis(θ)=cosθ+i·sinθ=e^{iθ}`）。

- 旋转任意角度 θ = 乘以单位复数 `e^{iθ} = cosθ + i·sinθ`：

$$\underbrace{z\cdot e^{i\theta}}_{\text{旋转}} = \cos\theta \cdot \underbrace{z}_{\text{恒等}} + \sin\theta \cdot \underbrace{i\,z}_{\text{旋转90°}}$$

和 §3.2 的矩阵分解**完全是一回事**——`cosθ·(本身) + sinθ·(转90°)`。Euler 公式把「旋转」线性化成了「恒等」和「转90°」两个基，代码里的 `* cos` 和 `rotate_half * sin` 就是这两个基。

### 3.4 为什么是「后半段」取负，而不是别的半段？

取决于**配对方式（pairing convention）**。`rotate_half` 里 `J` 作用的对象必须恰好是「一对」里的实部和虚部。本实现用的是 **GPT-NeoX / LLaMA 的半分割配对**：

- 前 48 维 = 各对的**实部** `a_0 ... a_47`
- 后 48 维 = 各对的**虚部** `b_0 ... b_47`
- 配对是 `(a_i, b_i) = (x_i, x_{i+48})`

所以向量 `x = [a_0,...,a_47, b_0,...,b_47]` 里，实部整体在前半、虚部整体在后半。做「乘以 i」即 `(a,b)→(-b,a)`，就是把虚部 `b` 取负放到前半、实部 `a` 放到后半：

```python
torch.cat((-x[..., d//2:],  # -b（后半取负，挪到前面）
            x[..., :d//2]), #  a（前半原样，挪到后面）
           dim=-1)
```

若换成交错配对（RoPE 原论文的 `(x_{2i}, x_{2i+1})`），`rotate_half` 就得写成「奇数位取负、相邻对调」，而不是「后半段取负」。**取负哪一半，完全由配对方式决定**；本代码选半分割，所以取负的是后半段。

### 3.5 用 §0 的玩具例子跑一遍

`q = [1,2,3,4]`，半分割配对：

| 对 | 实部 a | 虚部 b | 角度 |
|---|---|---|---|
| 0 | x0 = 1 | x2 = 3 | θ0 = 1.0 |
| 1 | x1 = 2 | x3 = 4 | θ1 = 0.01 |

**第一步 `rotate_half(q)` = 对每对乘以 i：**

```
rotate_half([1,2,3,4]) = [-3,-4,1,2]
即  pair0 (1,3) → (-3, 1)   ← 90° 旋转
    pair1 (2,4) → (-4, 2)   ← 90° 旋转
```

**第二步 `q*cos + rotate_half(q)*sin` = cosθ·本身 + sinθ·转90°：**

对 pair0 `(a,b)=(1,3)`，θ0=1.0，cos=0.540，sin=0.841：

```
a' = cosθ·a + sinθ·(-b) = 0.540·1 + 0.841·(-3) = 0.540 - 2.523 = -1.983
b' = cosθ·b + sinθ·a  = 0.540·3 + 0.841·1    = 1.620 + 0.841 =  2.461
```

对 pair1 `(2,4)`，θ1=0.01，cos=1.000，sin=0.010：

```
a' = 1.000·2 + 0.010·(-4) = 1.960
b' = 1.000·4 + 0.010·2    = 4.020
```

结果 `[-1.983, 1.960, 2.461, 4.020]`，与 §2 逐元素算的完全一致。

### 3.6 为什么费这么大劲用这个技巧？

如果不用 `rotate_half`，想对 48 对坐标各做一次二维旋转，要么：

1. 显式 `for` 循环每对 → GPU 串行，极慢；
2. 构造 48 个 2×2 旋转矩阵做批量矩阵乘 → 需要 gather/scatter，同样低效且浪费显存。

而 `rotate_half` 把「旋转」拆成 `cosθ·I + sinθ·J` 后，整件事退化成 **3 个逐元素运算 + 2 个乘法**：一次 `cat`（取负+对调）、两次 `*`、一次 `+`，全部是内存连续、可并行、无跨维访存的操作。这就是它成为 LLaMA/DeepSeek/Qwen 标准写法的原因——**把 2D 旋转线性化，用最小的向量化成本实现所有对的并行旋转**。

---

## 4. 一句话总结

> `rotate_half` 的「取负+对调」就是 2D 空间里「逆时针转 90°」（= 复平面乘 i）；而 RoPE 的完整旋转 `R(θ) = cosθ·I + sinθ·J` 恰好可以写成「cosθ 倍的自己 + sinθ 倍的转90°」，所以 `q*cos + rotate_half(q)*sin` 就是对的。

---

## 5. 真实配置数值对照（仅此一处单独标注，不与算例混用）

玩具例子用 `dim=4, base=10000` 是为了能手算；**真实配置是 `dim=96, base=rope_theta=1e6`**。代入同一行公式 `freqs[i] = base^(-2i/96)`：

$$\text{freqs}[i] = 10^{-6 \cdot 2i/96} = 10^{-i/8}$$

| i | 频率 | i | 频率 |
|---|---|---|---|
| 0 | 1.0 | 8 | 0.1 |
| 1 | 0.75 | 16 | 0.01 |
| 2 | 0.562 | 24 | 0.001 |
| … | … | 47 | 1.33e-6 |

即真实配置下每 8 对维度频率下降 10 倍——这是「高频维度管近距离、低频维度管远距离」的定量体现。剩下的计算流程（外积、取 cos/sin、复制、rotate_half、相乘相加）和玩具例子**完全同构，只是维度从 4 变成 96**。
