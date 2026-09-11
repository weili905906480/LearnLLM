# agent calculate_rewards 数值算例：一条工具调用奖励的完整追踪（batch=1, num_generations=2）

本文用 `batch=1`、`num_generations=2` 的具体小例子，把 `train_agent.py` 里的 `calculate_rewards`（第 338–425 行）从头走一遍。与 `train_grpo.py` 的同名函数不同，agent 版的奖励有**「有工具调用 / 无工具调用」两条分支**：有工具调用时用「工具执行结果 + Ground-Truth」打分，无工具调用时用「格式规则 + 外部 Reward Model」打分。

> 相关文档：函数整体讲解见 [[train_agent详解]]；reward 之后如何变成 advantage → loss 见 [[agent_rl_train_epoch_loss算例]]；GRPO（非 agent）版本奖励见 [[calculate_rewards数值算例]]。

---

## 一、设定

```python
B = 1   # batch_size
G = 2   # num_generations
N = B * G = 2   # rewards 张量长度
```

输入参数（来自 `rl_train_epoch` 第 449 / 484 行）：

```python
prompts            = [ "<|im_start|>system\n...\n<|im_start|>user\n北京今天天气怎么样？...<|im_end|>\n<|im_start|>assistant\n" ]  # 长度 B=1
completions        = [ c0, c1 ]                                          # 每条 rollout 的最终输出（最后一轮生成文本）
gt_batch           = [ ["28°C"] ]                                        # GT 标准答案
tools_batch        = [ [get_current_weather 工具] ]                      # 本样本可用工具
num_gen            = 2
turn_outputs_batch = [ [第1轮, 第2轮], [第1轮] ]                          # 每条 rollout 每一轮的生成文本
unfinished_batch   = [ False, False ]                                    # 最后一轮是否仍在调工具
reward_model       = None                                                # 本例关掉外部 RM，专注规则分支
```

两条采样（延续 [[agent_rl_train_epoch_loss算例]] 的天气场景）：

```python
# c0（好样本：正确调用工具 + 命中 GT）
#   第1轮生成：<tool_call>{"name":"get_current_weather","arguments":{"location":"北京"}}</tool_call>
#   工具观察： {"city":"北京","temperature":"28°C","humidity":"65%","condition":"晴"}
#   第2轮生成：北京今天28°C，晴，湿度65%，适合跑步。
c0 = "北京今天28°C，晴，湿度65%，适合跑步。"          # completions 里存的是「最后一轮生成文本」

# c1（坏样本：不调工具，直接给个 4 字符短答案）
c1 = "不知道。"
```

---

## 二、函数签名与返回格式（先给结论）

```python
def calculate_rewards(prompts, completions, gt_batch, tools_batch, num_gen,
                      reward_model=None, device="cuda",
                      turn_outputs_batch=None, unfinished_batch=None) -> torch.Tensor:
```

| 项 | 值 |
|---|---|
| 返回类型 | `torch.Tensor` |
| 形状 | `[B * num_gen]` = `[2]` |
| dtype | `torch.float32`（`torch.zeros` 默认） |
| device | `args.device` |
| 元素语义 | `rewards[k]` 对应 `completions[k]`，是「标签扣分 + 分支奖励」之和，clip 到 [-3, 3] |
| 布局 | 第 i 个 prompt 的第 j 条在 `index = i*G + j` |

本算例最终返回 `tensor([3.0, -0.5])`。

---

## 三、逐行追踪

### 第 0 步：初始化（第 369 行）

```python
rewards = torch.zeros(len(completions), device=device)   # shape [2]，全 0.0
```

### 第 1 步：循环头 + 提取「回答」（第 370–381 行）

对每条 rollout，先把每轮生成文本里 `</think>` 之前（思考段）剥掉得到 `turn_answers`，最终答案 `answer` 取最后一轮。

**idx=0（c0）**：

```python
sample_idx   = 0 // 2 = 0
tools        = tools_batch[0]                           # [get_current_weather]
turn_outputs = ["<tool_call>{...}</tool_call>", "北京今天28°C，晴，湿度65%，适合跑步。"]
turn_answers = ["<tool_call>{...}</tool_call>", "北京今天28°C，晴，湿度65%，适合跑步。"]  # 无 </think>，原样
answer       = turn_answers[-1] = "北京今天28°C，晴，湿度65%，适合跑步。"
valid_names  = {"get_current_weather"}
tool_calls   = parse_tool_calls(第1轮) + parse_tool_calls(第2轮)
             = [{"name":"get_current_weather","arguments":{"location":"北京"}}] + []
             = [{"name":"get_current_weather","arguments":{"location":"北京"}}]   # 1 个
```

`parse_tool_calls`（第 133–149 行）用正则 `r'<tool_call>(.*?)</tool_call>'` 抓每个块并 `json.loads`，第 1 轮命中 1 个、第 2 轮无。

**idx=1（c1）**：

```python
sample_idx   = 1 // 2 = 0                               # 同一个 prompt
tools        = tools_batch[0]
turn_outputs = ["不知道。"]
turn_answers = ["不知道。"]
answer       = "不知道。"
valid_names  = {"get_current_weather"}
tool_calls   = parse_tool_calls("不知道。") = []          # 无 <tool_call>，空列表
```

### 第 2 步：标签扣分（第 383 行，两条分支都算）

```python
reward -= 0.5 * sum(abs(turn.count('<tool_call>') - turn.count('</tool_call>')) for turn in turn_answers)
```

- **idx=0**：第 1 轮 `<tool_call>`=1、`</tool_call>`=1 → 差 0；第 2 轮 0、0 → 差 0。`sum=0`，`reward -= 0`。
- **idx=1**：只有一轮 "不知道。"，两者都是 0 → `sum=0`，`reward -= 0`。

两条的 `reward` 此刻都仍是 0.0。

---

### 第 3 步：idx=0 走「有工具调用」分支（第 403–424 行）

`tool_calls` 非空 → 进 `else` 分支：

```python
gt = gt_batch[0]                    # ["28°C"]
valid_call_count = 0
for tool_call in tool_calls:
    name, raw = "get_current_weather", {"location":"北京"}
    check = CHECK_ARGS.get(name)     # lambda a: bool(a.get("location"))
    valid_call_count += int(bool(name in valid_names and check and check(raw)))
    # name in valid_names → True；check({"location":"北京"}) → bool("北京") → True
    # → valid_call_count = 1
```

**逐项累加 `rewards[0]`**：

| 行 | 项目 | 计算 | 结果 | rewards[0] 累计 |
|---|---|---|---|---|
| 383 | 标签扣分 | 0 处不配对 | -0.0 | 0.0 |
| 416 | 工具对齐 | `tool_gap = abs(1-1) + max(0,1-1) = 0` → `+0.5` | +0.5 | 0.5 |
| 421 | GT 分 | `final_text` 命中 `"28°C"` → `+2.5×1/1` | +2.5 | 3.0 |
| 422 | 未完成扣分 | `unfinished=False` 跳过 | -0.0 | 3.0 |
| 423 | 重复惩罚 | `rep_penalty=0.0` | -0.0 | 3.0 |

关键中间量展开：

```python
# 第 419 行：final_text 取最后一个 </tool_call> 之后的内容（工具执行完的最终回答）
final_text = "" if unfinished else (answer.split('</tool_call>')[-1] if '</tool_call>' in answer else answer)
# unfinished=False，answer 里无 '</tool_call>' → final_text = answer = "北京今天28°C，晴，湿度65%，适合跑步。"

# 第 420 行：GT 命中校验
verified = validate_gt_in_text(final_text, ["28°C"])
```

`validate_gt_in_text("北京今天28°C，晴，湿度65%，适合跑步。", ["28°C"])`（第 317–336 行）：

```python
text = "北京今天28°C，晴，湿度65%，适合跑步。"
nums = [28.0, 65.0]                       # 正则 (?<![\w.])[-+]?\d+... 提取独立数字
对 GT "28°C"：
  s = "28°C"，s.lower() = "28°c"
  "28°c" in text.lower() → True           # 字符串包含命中
→ verified = {"28°C"}，len(verified) = 1
```

```python
# 第 421 行
if gt: reward += 2.5 * len(verified) / len(gt)   # 2.5 * 1/1 = +2.5
```

`rep_penalty("北京今天28°C，晴，湿度65%，适合跑步。")`（第 56–77 行）：分词后 3-gram 无重复 → 重复率 0 → `rep_penalty = 0.0`。

**idx=0 结束：`rewards[0] = 3.0`（clip 后仍 3.0，已到上限）**。

---

### 第 4 步：idx=1 走「无工具调用」分支（第 385–401 行）

`tool_calls` 为空 → 进 `if not tool_calls` 分支：

```python
# 第 386 行：长度分
reward += 0.5 if 5 <= len(response.strip()) <= 800 else -0.5
# response = "不知道。"，len("不知道。".strip()) = 4 < 5 → -0.5
```

| 行 | 项目 | 计算 | 结果 | rewards[1] 累计 |
|---|---|---|---|---|
| 383 | 标签扣分 | 0 | -0.0 | 0.0 |
| 386 | 长度分 | `len("不知道。")=4 < 5` | -0.5 | -0.5 |
| 387–391 | 思考分 | 无 `</think>`，整段跳过 | — | -0.5 |
| 392–399 | RM 分 | `reward_model=None`，跳过 | — | -0.5 |
| 400 | 重复惩罚 | `rep_penalty("不知道。")` 分词仅 2 个 < n=3 → 0.0 | -0.0 | -0.5 |

`rep_penalty("不知道。")` 展开：

```python
toks = ["不知道", "。"]          # \w+ 连续匹配"不知道"，标点"。"单列，共 2 个
grams = []                       # len(toks)=2 < 3，滑不出三元组
rep_penalty = 0.0                # grams 为空 → 直接返回 0.0
```

**idx=1 结束：`rewards[1] = -0.5`（clip 后仍 -0.5）**。

---

### 第 5 步：Clip 与返回（第 401 / 424 / 425 行）

```python
rewards[idx] = max(min(reward, 3.0), -3.0)
```

```python
rewards = tensor([3.0, -0.5])
```

---

## 四、返回数据格式（完整）

```python
return rewards
# 类型   : torch.Tensor
# 形状   : [B * num_gen] = [2]
# dtype  : torch.float32
# device : args.device
# 值     : tensor([3.0, -0.5])
# 布局   : rewards[0]=prompt0 的第 0 条(c0，调工具命中GT)，rewards[1]=prompt0 的第 1 条(c1，短答案)
```

---

## 五、返回后如何被消费（`rl_train_epoch` 第 544–547 行）

`calculate_rewards` 返回后，训练循环立即做**组内标准化**：

```python
grouped = rewards.view(-1, 2)                  # [[3.0, -0.5]]
mean_r  = (3.0 + (-0.5)) / 2 = 1.25
std_r   = sqrt(((3.0-1.25)² + (-0.5-1.25)²)/2) = 1.75
advantages = (rewards - mean_r) / (std_r + 1e-4)
          = [1.75, -1.75] / 1.7501
          = [+0.9999, -0.9999] ≈ [+1.0, -1.0]
```

即 c0 优势 **+1.0**（抬升生成概率）、c1 优势 **-1.0**（压低概率）。同一条 prompt 的两条回答互相对比，而非全局比较——这正是 GRPO 不需要 Critic 网络的核心。

---

## 六、两条分支奖励速查表

| 分支 | 奖励项 | 触发条件 | 分值 |
|---|---|---|---|
| 通用 | 标签扣分 | 每轮 `<tool_call>` 与 `</tool_call>` 数量差 | -0.5 × 差值 |
| 无工具 | 长度分 | 回答长度 ∈ [5, 800] | +0.5 / -0.5 |
| 无工具 | 思考长度分 | `<think>` 内容 ∈ [20, 300] | +1.0 / -0.5 |
| 无工具 | 思考闭合分 | `</think>` 恰好 1 次 | +0.25 / -0.25 |
| 无工具 | RM 分 | `reward_model.get_score(messages, answer)` | [-3, 3] |
| 无工具 | 重复惩罚 | `-rep_penalty(answer)` | [0, 0.5] 从总分减去 |
| 有工具 | 工具对齐 | `tool_gap=0` 则 +0.5，否则 -0.5×gap | ± |
| 有工具 | GT 分 | 最终回答命中 GT 比例 ×2.5 | [0, 2.5] |
| 有工具 | 未完成扣分 | 最后一轮仍在调工具 | -0.5 |
| 有工具 | 重复惩罚 | `-rep_penalty(final_text)` | [0, 0.5] 从总分减去 |

关键设计：**两条分支互斥**——按「是否解析出 `tool_call`」分流。有工具调用时不再看长度/思考格式，而是看「调得对不对（参数合法性）+ 结果对不对（GT 命中）」；无工具调用时退回纯文本的格式 + RM 打分。

---

## 七、一句话总结

agent 版 `calculate_rewards` 对每条 rollout 按「是否调用了工具」分流打分：有工具用 `工具对齐分 + GT 命中分 + 未完成/重复惩罚`，无工具用 `长度/思考格式分 + RM 分 + 重复惩罚`，总分 clip 到 [-3, 3]。本例 c0（正确调用 `get_current_weather` 并命中 GT）得 **+3.0**、c1（4 字符短答案）得 **-0.5**，组内标准化后 advantage 为 `[+1.0, -1.0]`。
