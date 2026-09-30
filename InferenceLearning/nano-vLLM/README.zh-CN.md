> 本文是 [README.md](README.md) 的中文翻译，内容与上游英文版对应。

<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

一个从零实现、轻量级的 vLLM。

## 核心特性

* 🚀 **快速的离线推理** —— 推理速度可与 vLLM 媲美
* 📖 **代码可读性高** —— 约 1200 行 Python 代码，实现干净清晰
* ⚡ **优化特性齐全** —— 前缀缓存（Prefix Caching）、张量并行（Tensor Parallelism）、Torch 编译、CUDA Graph 等

## 安装

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

## 模型下载

如需手动下载模型权重，使用以下命令：
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## 快速上手

用法参见 `example.py`。其 API 与 vLLM 接口保持一致，仅在 `LLM.generate` 方法上有细微差异：
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## 性能基准

基准测试参见 `bench.py`。

**测试配置：**
- 硬件：RTX 4070 Laptop（8GB 显存）
- 模型：Qwen3-0.6B
- 总请求数：256 条序列
- 输入长度：在 100–1024 tokens 之间随机采样
- 输出长度：在 100–1024 tokens 之间随机采样

**性能结果：**
| 推理引擎 | 输出 Tokens | 耗时（秒） | 吞吐量（tokens/s） |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Star 历史

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)
