# llama/ 本地模型推理脚本

本目录存放 Qwen3 本地 CPU 推理脚本，两条技术路线：

- **Transformers**：`qwen3_infer_cpu.py`（0.6B 小模型，依赖 torch + transformers）
- **llama.cpp / GGUF**：其余 3 个脚本（8B 量化模型，依赖 **llama-cpp-python**）

## 依赖环境（重要）

`llama-cpp-python` 安装在**全局 Python 3.14**（`C:\Python314`），**不在当前 venv 里**。

| 环境 | 位置 | llama-cpp-python |
|------|------|------------------|
| **全局 Python 3.14** | `C:\Python314` | ✅ 0.3.34 |
| venv 3.10 | `02-nanochat/code/.venv` | ❌ 无 |
| Python 3.12 | `D:\Users\KBT61\AppData\Local\Programs\Python\Python312` | ❌ 无 |

全局 Python 3.14 里的相关依赖版本：

```
llama_cpp_python  0.3.34
torch             2.9.1+cpu
transformers      5.12.1
fastapi           0.139.2
uvicorn           0.51.0
```

## 运行方式

GGUF 脚本必须用 **Python 3.14** 运行（当前 shell 的 `python` 指向 venv 3.10，没有 llama-cpp-python）。在项目根目录 `E:/Project/LLM/LearnLLM` 下执行：

```bash
# 方式一：py 启动器（推荐）
py -3.14 llama/qwen3_8b_gguf_infer_cpu.py

# 方式二：绝对路径
/c/Python314/python.exe llama/qwen3_8b_gguf_infer_cpu.py
```

## 脚本清单

| 脚本 | 作用 | 依赖 |
|------|------|------|
| `qwen3_infer_cpu.py` | 0.6B Transformers 纯 CPU 推理 | torch + transformers |
| `qwen3_8b_gguf_infer_cpu.py` | 8B GGUF 单次推理 | llama-cpp-python |
| `qwen3_8b_local_agent.py` | 8B 本地 Agent（问答/文件/RAG） | llama-cpp-python |
| `qwen3_8b_web_service.py` | 8B 本地 Web/OpenAI 兼容服务 | llama-cpp-python + fastapi + uvicorn |
| `minicpm5_2b_gguf_infer.py` | MiniCPM5-2B GGUF 单次推理 | llama-cpp-python |
| `minicpm5_2b_web_service.py` | MiniCPM5-2B 本地 Web/OpenAI 兼容服务 | llama-cpp-python + fastapi + uvicorn |
| `restart_qwen3_8b_web_service.ps1` | 一键重启 qwen3 Web 服务 | PowerShell |
| `restart_minicpm5_2b_web_service.ps1` | 一键重启 MiniCPM5-2B Web 服务 | PowerShell |

模型位于 `llama/models/`：

```
models/
├── Qwen3-0.6B/                    # HF 格式，qwen3_infer_cpu.py 使用
├── Qwen3-8B-GGUF/
│   └── Qwen3-8B-Q4_K_M.gguf       # 4.68GB，GGUF 脚本使用
└── MiniCPM5-2B-GGUF/
    └── MiniCPM5-2B-Q4_K_M.gguf    # ~1.6GB，minicpm5_2b_gguf_infer.py 使用
```
