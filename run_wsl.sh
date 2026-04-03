#!/bin/bash
# WSL 环境运行脚本包装器
# 用法: ./run_wsl.sh <python_script>
# 例如: ./run_wsl.sh scripts/tokenize_data.py

# 初始化 conda
source ~/miniconda3/etc/profile.d/conda.sh

# 激活 GenAI 环境
conda activate GenAI

# 运行脚本
uv run python "$@"
