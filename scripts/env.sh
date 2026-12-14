#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# few-env-eval 环境脚本
#
#   用法：  source scripts/env.sh
#
# 作用：
#   1. 把 Hugging Face 缓存指向 **项目内** data/hf-cache（不污染 ~/.cache/huggingface）
#   2. 把 NLTK_DATA 指向 **项目内** data/nltk_data（IFEval 打分用的 punkt / punkt_tab，
#      只影响 nltk 的查找路径，不触发 nltk.download()）
#   3. 保留外部已有的 HF_TOKEN（不写死任何 token 明文）
#   4. 提示本仓库专用的 python / lm_eval 可执行文件路径
#
# 注意：本文件必须用 source 执行，否则导出的变量不会影响当前 shell。
# ---------------------------------------------------------------------------

# --- 仓库根目录（跟随本文件位置，可在任意 cwd 下 source） -------------------
FEW_ENV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export FEW_ENV_ROOT

# --- 项目内 HF 缓存 --------------------------------------------------------
# 允许外部覆盖：如果调用者已经显式设置了 FEW_HF_HOME，就用它。
: "${FEW_HF_HOME:=${FEW_ENV_ROOT}/data/hf-cache}"
export HF_HOME="${FEW_HF_HOME}"

# hub / datasets 的缓存目录默认由 HF_HOME 派生，但 datasets 5.x 里显式写明更稳。
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}"

# --- 遥测 / 传输 ----------------------------------------------------------
export HF_HUB_DISABLE_TELEMETRY=1
# 如需强制离线校验：export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

# --- 项目内 NLTK 数据（IFEval 打分依赖） -----------------------------------
# 只影响 nltk 的查找路径：nltk.data.path 会把这里排在前面，于是
# punkt / punkt_tab 都从项目内读，不再触发 nltk.download()（评测机断网时必失败）。
# 数据由 scripts/prepare_data.py 预置（curl 官方 zip + 本地解压 + chmod go-w）。
: "${FEW_NLTK_DATA:=${FEW_ENV_ROOT}/data/nltk_data}"
export NLTK_DATA="${FEW_NLTK_DATA}"

# --- HF_TOKEN：只保留外部已有的值，绝不在这里写明文 -----------------------
if [ -z "${HF_TOKEN:-}" ] && [ -z "${HUGGING_FACE_HUB_TOKEN:-}" ]; then
    echo "[env.sh] 警告：HF_TOKEN 未设置。GPQA (idavidrein/gpqa) 是 gated 数据集，" \
         "请在 https://huggingface.co/datasets/idavidrein/gpqa 同意条款后导出 HF_TOKEN。" >&2
else
    echo "[env.sh] HF_TOKEN 已就绪（长度 ${#HF_TOKEN}，不打印明文）"
fi

# --- 本仓库的 python / lm_eval --------------------------------------------
export FEW_PY="${FEW_ENV_ROOT}/envs/venv-lmeval/bin/python"
export FEW_LM_EVAL="${FEW_ENV_ROOT}/envs/venv-lmeval/bin/lm_eval"

if [ -x "${FEW_PY}" ]; then
    echo "[env.sh] HF_HOME     = ${HF_HOME}"
    echo "[env.sh] NLTK_DATA   = ${NLTK_DATA}"
    echo "[env.sh] python      = ${FEW_PY}"
    echo "[env.sh] lm_eval     = ${FEW_LM_EVAL}"
    if [ ! -d "${NLTK_DATA}/tokenizers/punkt_tab" ]; then
        echo "[env.sh] 警告：${NLTK_DATA}/tokenizers/punkt_tab 不存在，" \
             "IFEval 打分阶段会失败；请先跑 \$FEW_PY scripts/prepare_data.py" >&2
    fi
    echo "[env.sh] 下一步：\$FEW_PY scripts/prepare_data.py && \$FEW_PY scripts/verify_data.py"
else
    echo "[env.sh] 错误：找不到 ${FEW_PY}，请确认 envs/venv-lmeval 存在。" >&2
fi
