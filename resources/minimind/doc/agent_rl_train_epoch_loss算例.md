# agent rl_train_epoch 一个 step 的 loss 计算算例（天气查询多轮场景）

本文用一个贴近真实训练的天气查询场景，把 `train_agent.py` 里 `rl_train_epoch`（第 428–621 行）的**一个训练 step** 从 rollout 到 `loss.backward()` 完整走一遍，每一步给出张量形状和具体数值。重点是 agent 特有的**多轮 + 工具观察 token** 如何进入 loss。

> 相关文档：函数整体讲解见 [[train_agent详解]]；奖励计算见 [[agent_calculate_rewards数值算例]]；GRPO（非 agent）版本 loss 见 [[grpo_train_epoch_loss算例]]。

---

## 一、设定

```python
B = 1, G = 2, N = B*G = 2        # batch=1，每组采样 2 条
loss_type = "cispo"（默认）
beta = 0.1
epsilon_high = 5.0
aux_loss = 0（非 MoE）
accumulation_steps = 1
pad_token_id = 0, eos_token_id = 2
max_total_len 足够大，本 step 不截断
```

一个 step 的数据流（`rl_train_epoch` 里的注释编号）：

```
取 batch → rollout（多轮+工具观察） → packing（拼 prompt+response、pad）
   → reward → policy 前向 → ref 前向 → completion_mask
   → advantage → KL/ratio → 逐 token loss → mask 归一化 → backward
```

> 本文 logprob 为示意值（量级略高于真实，便于阅读；相对大小关系是真实的）。

---

## 二、场景：一条 prompt 的两条 rollout

**prompt**（`apply_chat_template` 渲染后，token 化 23 个 token）：

```
<|im_start|>system
你是一个乐于助人的AI助手<|im_end|>
<|im_start|>user
北京今天天气怎么样？<|im_end|>
<|im_start|>assistant
```

**gen0（好样本，多轮调用工具）**，来自 `rollout_single` 的两轮循环（第 221–279 行）：

| 轮次 | 内容 | token 化 | mask | old_logps |
|---|---|---|---|---|
| 第1轮生成 | `<tool_call>{"name":"get_current_weather","arguments":{"location":"北京"}}</tool_call>` | `<tool_call>` `{"name":"get_current_weather"` `,"arguments":{"location":"北京"}}` `</tool_call>`（4个） | 1 1 1 1 | -0.60 -0.50 -0.70 -0.40 |
| 工具观察 | `{"city":"北京","temperature":"28°C","condition":"晴"}` | `{"city":"北京"` `,"temperature":"28°C"` `,"condition":"晴"}`（3个） | 0 0 0 | 0.0 0.0 0.0 |
| 第2轮生成 | `北京今天28°C，晴，适合跑步。` | `北京` `今天` `28` `°C` `，晴，适合跑步` `。`（6个） | 1 1 1 1 1 1 | -0.80 -0.60 -0.30 -0.50 -0.90 -0.40 |

> 工具观察 token 的 `mask=0`、`old_logps=0.0` 是 `rollout_single` 第 276–278 行填的——环境返回不算模型生成、不参与 loss。

**gen1（坏样本，单轮直接短答）**：

| 轮次 | 内容 | token 化 | mask | old_logps |
|---|---|---|---|---|
| 第1轮生成 | `不知道。` | `不` `知道` `。`（3个） | 1 1 1 | -0.70 -0.50 -0.90 |

---

## 三、逐阶段追踪

### 阶段 1：取 batch（第 439–444 行）

```python
messages_batch = [messages]            # 1 条
tools_batch    = [ [get_current_weather] ]
gt_batch       = [ ["28°C"] ]
```

### 阶段 2：rollout 输出（第 448–449 行）

`rollout_batch` 把两条 rollout 摊平成列表（长度 = N = 2）：

```python
prompt_ids_batch      = [ [23个prompt token], [23个prompt token] ]
response_ids_batch    = [ [4+3+6=13个token], [3个token] ]
response_masks_batch  = [ [1,1,1,1, 0,0,0, 1,1,1,1,1,1], [1,1,1] ]
response_old_logps_batch = [ [-.6,-.5,-.7,-.4, 0,0,0, -.8,-.6,-.3,-.5,-.9,-.4], [-.7,-.5,-.9] ]
```

### 阶段 3：packing 拼接 + pad（第 451–481 行）

```python
ids       = p + r                           # prompt_ids + response_ids
mask      = [0]*len(p) + m                  # prompt=0，response 保持原 mask
old_logps = [0.0]*max(len(p)-1,0) + old_lp  # prompt 预测位置补 0
```

拼接后两条长度不同，pad 到 `max_len=36`：

```
gen0 (36 token):
  prompt(23)     | 第1轮生成(4) | 工具观察(3) | 第2轮生成(6)
  mask: 0...0    | 1 1 1 1      | 0 0 0       | 1 1 1 1 1 1

gen1 (26 token + 10 pad):
  prompt(23) | 生成(3) | [PAD]×10
  mask: 0..0 | 1 1 1   | 0 0 0 0 0 0 0 0 0 0
```

堆叠成张量：

```python
input_ids           [2,36]   # gen1 尾部 pad_token_id=0
full_response_masks [2,36]   # prompt=0 / 生成=1 / 观察=0 / pad=0
full_mask           [2,36]   # attention：非 pad=1，pad=0
old_per_token_logps [2,35]   # 错位"预测位置"，prompt 部分 22 个 0
```

> `old_per_token_logps` 长度 `max_len-1=35`：模型位置 t 的 logits 预测 t+1 的 token，所以 prompt 的 23 个 token 只有 22 个预测位置，全部补 0.0。

### 阶段 4：reward（第 484 行）

沿用 [[agent_calculate_rewards数值算例]] 的结果：

```python
rewards = [3.0, -0.5]
```

### 阶段 5：策略前向 π_θ（第 491–496 行）

```python
logits = res.logits[:, :-1, :]            # [2, 35, vocab]
per_token_logps = F.log_softmax(logits,-1).gather(2, input_ids[:,1:].unsqueeze(-1)).squeeze(-1)   # [2, 35]
```

只列参与 loss 的 token（prompt 内部和观察位置 `mask=0`，被屏蔽）：

| 样本 | token | old_logps | per_token_logps(π_θ) |
|---|---|---|---|
| gen0 | `<tool_call>` | -0.60 | -0.55 |
| | `{"name":...` | -0.50 | -0.45 |
| | `,"arguments":...` | -0.70 | -0.65 |
| | `</tool_call>` | -0.40 | -0.38 |
| | `北京` | -0.80 | -0.70 |
| | `今天` | -0.60 | -0.55 |
| | `28` | -0.30 | -0.25 |
| | `°C` | -0.50 | -0.45 |
| | `，晴，适合跑步` | -0.90 | -0.80 |
| | `。` | -0.40 | -0.35 |
| gen1 | `不` | -0.70 | -0.65 |
| | `知道` | -0.50 | -0.48 |
| | `。` | -0.90 | -0.88 |

### 阶段 6：参考前向 π_ref（第 499–500 行）

```python
ref_per_token_logps = compute_per_token_logps(ref_model, input_ids, 35, attention_mask=full_mask)   # [2, 35]
```

| 样本 | token | ref_per_token_logps(π_ref) |
|---|---|---|
| gen0 | `<tool_call>` | -0.50 |
| | `{"name":...` | -0.42 |
| | `,"arguments":...` | -0.60 |
| | `</tool_call>` | -0.35 |
| | `北京` | -0.68 |
| | `今天` | -0.52 |
| | `28` | -0.24 |
| | `°C` | -0.44 |
| | `，晴，适合跑步` | -0.78 |
| | `。` | -0.33 |
| gen1 | `不` | -0.60 |
| | `知道` | -0.45 |
| | `。` | -0.85 |

### 阶段 7：completion_mask（第 502–516 行）

```python
completion_mask = full_response_masks[:, 1:]                  # [2, 35]，错位对齐到"预测位置"
is_eos = (input_ids[:,1:]==2) & completion_mask.bool()        # 无 EOS → 全 False
eos_idx = [34, 34]                                             # 默认取末位
completion_mask = completion_mask * (pos <= eos_idx)           # 不变
```

参与 loss 的位置：gen0 有 4+6=10 个（第1轮生成 4 + 第2轮生成 6），gen1 有 3 个。

```python
token_counts = [10, 3]
valid_rows   = [True, True]
```

### 阶段 8：GRPO 组内优势（第 537–547 行）

```python
grouped_rewards = [[3.0, -0.5]]
mean_r = 1.25
std_r  = sqrt(((3.0-1.25)² + (-0.5-1.25)²)/2) = 1.75
advantages = [(3.0-1.25)/1.7501, (-0.5-1.25)/1.7501] = [+0.9999, -0.9999] ≈ [+1.0, -1.0]
```

### 阶段 9：KL 与 ratio（第 549–556 行）

```python
kl_div       = ref_per_token_logps - per_token_logps
per_token_kl = exp(kl_div) - kl_div - 1      # k3 估计器，恒 ≥0
ratio        = exp(per_token_logps - old_per_token_logps)
```

| 样本 | token | ratio = exp(π_θ−old) | per_token_kl |
|---|---|---|---|
| gen0 | `<tool_call>` | exp(0.05)=1.051 | 0.0013 |
| | `{"name":...` | 1.051 | 0.0005 |
| | `,"arguments":...` | 1.051 | 0.0013 |
| | `</tool_call>` | exp(0.02)=1.020 | 0.0005 |
| | `北京` | exp(0.10)=1.105 | 0.0002 |
| | `今天` | 1.051 | 0.0005 |
| | `28` | 1.051 | 0.0001 |
| | `°C` | 1.051 | 0.0001 |
| | `，晴，适合跑步` | 1.105 | 0.0002 |
| | `。` | 1.051 | 0.0002 |
| gen1 | `不` | 1.051 | 0.0013 |
| | `知道` | exp(0.02)=1.020 | 0.0005 |
| | `。` | 1.020 | 0.0005 |

> `ratio` 对好/坏样本都 >1（当前策略 logprob 略高于旧策略），真正拉开梯度的是 `advantages` 的正负号。

### 阶段 10：cispo 逐 token loss（第 557–562 行）

```python
clamped_ratio = clamp(ratio, max=5.0).detach()      # 本例都不超 5，无裁剪
per_token_loss = -(clamped_ratio * advantages.unsqueeze(1) * per_token_logps - beta * per_token_kl)
```

`advantages.unsqueeze(1) = [[+1.0], [-1.0]]` 广播到 `[2, 35]`。

**gen0（A=+1.0）**：

| token | ratio·A·logπ | −β·kl | per_token_loss |
|---|---|---|---|
| `<tool_call>` | 1.051×1×(−0.55)=−0.578 | −0.00013 | +0.578 |
| `{"name":...` | 1.051×(−0.45)=−0.473 | −0.00005 | +0.473 |
| `,"arguments":...` | 1.051×(−0.65)=−0.683 | −0.00013 | +0.683 |
| `</tool_call>` | 1.020×(−0.38)=−0.388 | −0.00005 | +0.388 |
| `北京` | 1.105×(−0.70)=−0.774 | −0.00002 | +0.774 |
| `今天` | 1.051×(−0.55)=−0.578 | −0.00005 | +0.578 |
| `28` | 1.051×(−0.25)=−0.263 | −0.00001 | +0.263 |
| `°C` | 1.051×(−0.45)=−0.473 | −0.00001 | +0.473 |
| `，晴，适合跑步` | 1.105×(−0.80)=−0.884 | −0.00002 | +0.884 |
| `。` | 1.051×(−0.35)=−0.368 | −0.00002 | +0.368 |

**gen1（A=−1.0）**：

| token | ratio·A·logπ | −β·kl | per_token_loss |
|---|---|---|---|
| `不` | 1.051×(−1)×(−0.65)=+0.683 | −0.00013 | −0.683 |
| `知道` | 1.020×(−1)×(−0.48)=+0.490 | −0.00005 | −0.490 |
| `。` | 1.020×(−1)×(−0.88)=+0.898 | −0.00005 | −0.898 |

> 好样本 per_token_loss 全正、坏样本全负；反向传播时好样本 logπ 被拉高、坏样本被压低。

### 阶段 11：聚合 scalar loss（第 572–576 行）

```python
policy_loss = ((per_token_loss * completion_mask).sum(1) / token_counts.clamp(min=1)).mean()
loss = (policy_loss + aux_loss) / accumulation_steps
loss.backward()
```

| 样本 | Σ per_token_loss | ÷token_count | 每条均值 |
|---|---|---|---|
| gen0 | 0.578+0.473+0.683+0.388+0.774+0.578+0.263+0.473+0.884+0.368 = **+5.462** | ÷10 | +0.546 |
| gen1 | −0.683−0.490−0.898 = **−2.071** | ÷3 | −0.690 |

```python
policy_loss = (+0.546 + (-0.690)) / 2 = -0.072
loss        = -0.072          # aux_loss=0，accumulation_steps=1
```

---

## 四、完整变量轨迹

| 阶段 | 变量 | 值 |
|---|---|---|
| rollout | `response_masks_batch` | gen0 含观察 0，gen1 全 1 |
| | `response_old_logps_batch` | 采样时 π_old 的 logprob |
| packing | `input_ids` | `[2,36]`，gen1 pad 10 |
| | `full_response_masks` | `[2,36]`，prompt=0/生成=1/观察=0/pad=0 |
| | `old_per_token_logps` | `[2,35]`，prompt 位置补 0 |
| reward | `rewards` | `[3.0, -0.5]` |
| 前向 | `per_token_logps` / `ref_per_token_logps` | 各 `[2,35]` |
| mask | `completion_mask` | `[2,35]`，仅 10 / 3 个位置为 1 |
| | `token_counts` | `[10, 3]` |
| 优势 | `advantages` | `[+1.0, -1.0]` |
| KL/ratio | `per_token_kl` / `ratio` | 见阶段 9 |
| loss | `per_token_loss` | gen0 全正、gen1 全负 |
| 聚合 | **`loss`** | **≈ −0.072** |

---

## 五、和 grpo_train_epoch 的三个关键区别

1. **工具观察 token 存在于 `response_mask`（mask=0）**：占序列长度、参与 `old_logps` 错位，但不产生 loss。普通文本 GRPO 的 `response_mask` 只有「生成=1 / pad=0」，没有「观察=0」这一档。

2. **rollout 通过 `rollout_engine` 抽象**：采样由 `TorchRolloutEngine` 或 `SGLangRolloutEngine` 完成（`rollout_engine.rollout`），多轮循环（调工具 → 观察 → 再生成）写在 `rollout_single` 里，而不是 `generate` 一次到底。

3. **packing 在训练侧重做 + `max_total_len` 截断**：agent 版把多轮的 `prompt_ids + response_ids` 拼成完整序列再 pad（第 454–481 行），且超 `max_total_len` 时从尾部截断；普通 GRPO 直接用 `generate` 的 `output_ids` 分 prompt/completion。

---

## 六、一句话总结

agent 版 `rl_train_epoch` 一个 step：rollout 引擎多轮采样（含工具观察 token，mask=0）→ packing 拼 prompt+response 并 pad → 算 reward → 三个模型前向得 π_θ/π_ref/π_old → 组内标准化 advantage → `ratio=exp(π_θ−π_old)`、`per_token_kl=k3(π_ref−π_θ)` → cispo 逐 token loss `-(clamp(ratio)·A·logπ − β·kl)` → 乘 `completion_mask` 只统计「模型生成」token 求均值 → 得 `policy_loss ≈ -0.072` 再 `backward()`。
