"""
使用 llama.cpp / llama-cpp-python 在本机 CPU 上加载 MiniCPM5-2B 的 GGUF Q4_K_M 量化模型并做一次推理。

运行位置：建议在项目根目录 E:/Project/LLM/LearnLLM 下运行。

运行命令：
    py -3.14 llama/minicpm5_2b_gguf_infer.py

依赖说明：
    本脚本使用 llama-cpp-python（llama.cpp 的 Python 绑定）。
    它已安装在全局 Python 3.14（C:\\Python314），不在当前 venv 里，详见 llama/README.md。
    如果 import 报错，请确认是用 py -3.14 运行，而不是当前 shell 默认的 venv python。

模型文件：
    llama/models/MiniCPM5-2B-GGUF/MiniCPM5-2B-Q4_K_M.gguf

说明：
    - MiniCPM5-2B 是标准 LlamaForCausalLM 架构，llama.cpp 可直接加载，无需自定义算子。
    - 这里用 create_chat_completion，让 llama.cpp 自动套用 GGUF 内置的 chat template，
      避免手写对话模板出错。
    - CPU 上 2B 模型比 8B 快不少，但首次仍建议控制 max_tokens。
"""

from __future__ import annotations

from pathlib import Path


# GGUF 模型的本地路径（相对项目根目录）。
# 如果从其他目录运行，可以改成绝对路径。
MODEL_PATH = Path(
    "llama/models/MiniCPM5-2B-GGUF/MiniCPM5-2B-Q4_K_M.gguf"
)


# CPU 推理上下文长度。
# 2B 模型内存占用小，2048 足够；需要更长上下文可调大，但会占用更多内存。
N_CTX = 2048


# CPU 线程数。本机 Ryzen 7 5800 约 16 个逻辑 CPU，先用 12 留点余量。
N_THREADS = 12


# 生成的新 token 数。CPU 首测先设短一点。
MAX_TOKENS = 128


# 测试问题，后续可直接修改。
PROMPT = "你是什么模型，你有 Agent 能力吗？"


def main() -> None:
    """加载本地 GGUF 模型，并执行一次 CPU 推理。"""

    # llama-cpp-python 不是 transformers 的一部分，需要单独安装。
    # 把 import 放到 main 里，是为了在依赖缺失时给出更清晰的提示。
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise SystemExit(
            "未检测到 llama-cpp-python。\n"
            "它已安装在全局 Python 3.14（C:\\Python314），请用下面命令运行：\n\n"
            "    py -3.14 llama/minicpm5_2b_gguf_infer.py\n\n"
            "如果还没安装，请先执行：\n"
            "    /c/Python314/python.exe -m pip install llama-cpp-python"
        ) from exc

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"没有找到模型文件：{MODEL_PATH}\n"
            "请先下载 MiniCPM5-2B-GGUF 的 Q4_K_M 文件到 llama/models/MiniCPM5-2B-GGUF/ 目录。"
        )

    print("使用 llama.cpp / llama-cpp-python 加载 GGUF 模型")
    print(f"模型路径：{MODEL_PATH}")
    print(f"上下文长度 n_ctx：{N_CTX}")
    print(f"CPU 线程数 n_threads：{N_THREADS}")
    print(f"最大生成 token 数：{MAX_TOKENS}")

    # 初始化 llama.cpp 模型。
    # n_gpu_layers=0：明确使用纯 CPU，不把层卸载到 GPU（本机 GT 730 跑不了）。
    llm = Llama(
        model_path=str(MODEL_PATH),
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        n_gpu_layers=0,
        verbose=False,
    )

    print("\n========== Prompt ==========")
    print(PROMPT)
    print("\n正在生成，CPU 上请稍候...\n")

    # 用 create_chat_completion 让 llama.cpp 套用 GGUF 内置的 chat template。
    # 采样参数沿用 MiniCPM5-2B 官方推荐：temperature=1.0, top_p=0.95。
    output = llm.create_chat_completion(
        messages=[{"role": "user", "content": PROMPT}],
        max_tokens=MAX_TOKENS,
        temperature=1.0,
        top_p=0.95,
    )

    answer = output["choices"][0]["message"]["content"].strip()

    print("========== 模型回答 ==========")
    print(answer)


if __name__ == "__main__":
    main()
