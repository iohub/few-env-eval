#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# few-env-eval · LiveCodeBench v6 评测入口（vendored lcb_runner + 本地 raw jsonl）
#
#   用法：
#     bash scripts/run_lcb.sh --dry-run                       # 只打印将执行的命令（脱敏）
#     bash scripts/run_lcb.sh --smoke                         # 前 3 题 × n=1，只生成
#     bash scripts/run_lcb.sh --smoke --evaluate              # 前 3 题 × n=1，生成 + 评测
#     bash scripts/run_lcb.sh --smoke --evaluate \
#          --continue-existing-with-eval                      # 只评测（复用已有生成，不重复调用模型）
#     bash scripts/run_lcb.sh --full --evaluate                # 1055 题 × n=10（榜单口径）
#
#   常用选项：
#     --smoke | --full     3 题 × n=1（LCB_LIMIT=3）/ 全量 × n=10、temperature 0.2、top_p 0.95
#     --evaluate            生成后跑官方沙箱评测（会给一个 pass@1）；--no-evaluate（默认）只生成
#     --continue-existing-with-eval
#                           复用已有 output/<repr>/*.json 的生成结果，只跑评测（省钱）
#     --max-tokens N        单题生成预算（默认 16384，见下方「为什么是 16384」）
#     --reasoning-effort V  minimal|low|medium|high|max；off = 不下发该字段（默认取 configs/llm.env）
#     --n N                 每题采样数（smoke 默认 1，full 默认 10）
#     --temperature T       覆盖采样温度（smoke 默认取 configs/llm.env=1.0，full 默认 0.2）
#     --top-p P             覆盖 top_p（默认 0.95，与榜单口径一致）
#     --concurrency N       生成并发（= lcb_runner --multiprocess，默认 1 = 顺序）
#     --num-process-evaluate N  评测进程数（默认 2，macOS 上开太大容易打满内存）
#     --timeout S           评测单测试用例超时秒数（默认 10；上游默认 6）
#     --openai-timeout S    单个模型请求的超时秒数（默认 900）
#     --release-version V   release_v6 / release_v5 … / v6（默认 release_v6）
#     --limit N             覆盖题目数上限（等价于 LCB_LIMIT=N；0 = 不限）
#     --run-name NAME       输出子目录名（默认 UTC 时间戳）
#     --out-dir DIR         输出根目录（默认 outputs/lcb）
#     --dry-run             只打印命令，不发请求、不建目录、不写 run_meta.json
#
#   ── 为什么必须 vendored lcb_runner，而不是自己写打分 ────────────────────────
#   LiveCodeBench 的分数来自它自己的执行沙箱（lcb_runner/evaluation/testing_util.py：
#   子进程 + SIGALRM + reliability_guard），自己实现等于换了一把尺子，分数不可比。
#   但上游的取数入口 `load_dataset("livecodebench/code_generation_lite", trust_remote_code=True)`
#   走 HF dataset script，datasets 5.2.0 已拒绝执行 → 必须打 patch 改成本地 jsonl
#   （third_party/LiveCodeBench/lcb_runner/benchmarks/code_generation.py 里的
#   [few-env-eval patch: local-jsonl-loader]，只在 LCB_LOCAL_DATA_DIR 存在时生效）。
#
#   ── 为什么是 16384（max_tokens）────────────────────────────────────────────
#   该网关把 reasoning 与 content 放在同一个 max_tokens 预算里，而 LiveCodeBench
#   只从 content 里抽 ```python 代码块。实测（前 3 题 × n=1，temperature=1.0，
#   reasoning_effort=max，每种预算各跑 2 次 = 6 个样本）：
#     --max_tokens 2000  → 6 个样本里 1 个 content 为空（1873_D，那次 eval 没跑）；
#                          同一题直连实测 completion_tokens=5045（reasoning 4892）> 2000，
#                          说明只要推理跑长就必然空 → 结果随采样抖动，**不可用**；
#     --max_tokens 16384 → 6/6 样本都有代码块，两次 pass@1 都是 1.0。
#   上游默认值恰好是 2000（parser.py: "--max_tokens", default=2000），直接用会随机假 0，
#   所以本脚本默认 16384。全量榜单口径的推理模型通常更高，可用 --max-tokens 调。
#
#   ── 依赖 ──────────────────────────────────────────────────────────────────
#   envs/venv-lmeval 里只额外装了 openai（SDK）与 pebble（生成并发用的
#   utils/multiprocess.py 需要）；**没有 torch / vllm / transformers**：
#     · parser.py 顶层的 `import torch` 已改为可选导入（只在 vllm 路径用）；
#     · prompts/*.py 顶层的 `from anthropic import ...` 已改为可选导入。
#   密钥来源：configs/llm.env（gitignored），只以 OPENAI_KEY 环境变量注入，
#             不进命令行、不进日志、不进 run_meta.json（只留前 6 位 + 长度）。
# ---------------------------------------------------------------------------
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# --- 默认值 ----------------------------------------------------------------
MODE="smoke"                       # smoke | full
EVALUATE=0
CONTINUE_MODE=""                   # "" | --continue_existing | --continue_existing_with_eval
MAX_TOKENS=16384                   # 实测可用值，理由见文件头
REASONING_EFFORT_OVERRIDE=""       # 空 = 用 configs/llm.env
N_OVERRIDE=""
TEMPERATURE_OVERRIDE=""
TOP_P="0.95"
MULTIPROCESS=1                     # 生成并发
NUM_PROC_EVAL=2
EVAL_TIMEOUT=10
OPENAI_TIMEOUT=900
RELEASE="release_v6"
LIMIT_EXPLICIT=""
RUN_NAME=""
OUT_DIR="${ROOT_DIR}/outputs/lcb"
DRY_RUN=0

LCB_DIR="${ROOT_DIR}/third_party/LiveCodeBench"
LCB_DATA_DIR="${ROOT_DIR}/data/raw/livecodebench_v6"

die()  { printf '\033[31m[run_lcb][错误]\033[0m %s\n' "$*" >&2; exit 2; }
warn() { printf '\033[33m[run_lcb][警告]\033[0m %s\n' "$*" >&2; }
log()  { printf '[run_lcb] %s\n' "$*"; }

usage() { awk 'NR>1 && /^set -uo pipefail/{exit} NR>1{sub(/^# ?/, ""); print}' "${BASH_SOURCE[0]:-$0}"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --smoke)        MODE="smoke" ;;
        --full)         MODE="full" ;;
        --evaluate)     EVALUATE=1 ;;
        --no-evaluate)  EVALUATE=0 ;;
        --continue-existing)            CONTINUE_MODE="--continue_existing" ;;
        --continue-existing-with-eval)  CONTINUE_MODE="--continue_existing_with_eval"; EVALUATE=1 ;;
        --max-tokens)   [ $# -ge 2 ] || die "--max-tokens 需要参数"; MAX_TOKENS="$2"; shift ;;
        --max-tokens=*) MAX_TOKENS="${1#*=}" ;;
        --reasoning-effort) [ $# -ge 2 ] || die "--reasoning-effort 需要参数（off = 不下发）"; REASONING_EFFORT_OVERRIDE="$2"; shift ;;
        --reasoning-effort=*) REASONING_EFFORT_OVERRIDE="${1#*=}" ;;
        --n)            [ $# -ge 2 ] || die "--n 需要参数"; N_OVERRIDE="$2"; shift ;;
        --n=*)          N_OVERRIDE="${1#*=}" ;;
        --temperature)  [ $# -ge 2 ] || die "--temperature 需要参数"; TEMPERATURE_OVERRIDE="$2"; shift ;;
        --temperature=*) TEMPERATURE_OVERRIDE="${1#*=}" ;;
        --top-p)        [ $# -ge 2 ] || die "--top-p 需要参数"; TOP_P="$2"; shift ;;
        --top-p=*)      TOP_P="${1#*=}" ;;
        --concurrency)  [ $# -ge 2 ] || die "--concurrency 需要参数"; MULTIPROCESS="$2"; shift ;;
        --concurrency=*) MULTIPROCESS="${1#*=}" ;;
        --num-process-evaluate) [ $# -ge 2 ] || die "--num-process-evaluate 需要参数"; NUM_PROC_EVAL="$2"; shift ;;
        --num-process-evaluate=*) NUM_PROC_EVAL="${1#*=}" ;;
        --timeout)      [ $# -ge 2 ] || die "--timeout 需要参数"; EVAL_TIMEOUT="$2"; shift ;;
        --timeout=*)    EVAL_TIMEOUT="${1#*=}" ;;
        --openai-timeout) [ $# -ge 2 ] || die "--openai-timeout 需要参数"; OPENAI_TIMEOUT="$2"; shift ;;
        --openai-timeout=*) OPENAI_TIMEOUT="${1#*=}" ;;
        --release-version) [ $# -ge 2 ] || die "--release-version 需要参数"; RELEASE="$2"; shift ;;
        --release-version=*) RELEASE="${1#*=}" ;;
        --limit)        [ $# -ge 2 ] || die "--limit 需要参数"; LIMIT_EXPLICIT="$2"; shift ;;
        --limit=*)      LIMIT_EXPLICIT="${1#*=}" ;;
        --run-name)     [ $# -ge 2 ] || die "--run-name 需要参数"; RUN_NAME="$2"; shift ;;
        --run-name=*)   RUN_NAME="${1#*=}" ;;
        --out-dir)      [ $# -ge 2 ] || die "--out-dir 需要参数"; OUT_DIR="$2"; shift ;;
        --out-dir=*)    OUT_DIR="${1#*=}" ;;
        --dry-run)      DRY_RUN=1 ;;
        -h|--help)      usage; exit 0 ;;
        *)              die "未知参数：$1（用 --help 查看用法）" ;;
    esac
    shift
done

# --- smoke / full 的具体口径 ----------------------------------------------
if [ "$MODE" = "smoke" ]; then
    LIMIT="${LIMIT_EXPLICIT:-3}"
    N="${N_OVERRIDE:-1}"
else
    LIMIT="${LIMIT_EXPLICIT:-0}"          # 0 = 不加 LCB_LIMIT，全量
    N="${N_OVERRIDE:-10}"
fi

# 数值参数校验（--top-p 允许小数，其余必须是正整数）
require_uint() { # $1=参数名 $2=值
    [[ "$2" =~ ^[0-9]+$ ]] || die "--$1 必须是非负整数，收到：$2"
}
require_uint max-tokens "$MAX_TOKENS"
require_uint n "$N"
require_uint concurrency "$MULTIPROCESS"
require_uint num-process-evaluate "$NUM_PROC_EVAL"
require_uint timeout "$EVAL_TIMEOUT"
require_uint openai-timeout "$OPENAI_TIMEOUT"
require_uint limit "$LIMIT"
[[ "$TOP_P" =~ ^[0-9]*\.?[0-9]+$ ]] || die "--top-p 必须是数字，收到：$TOP_P"

# --- 环境：项目内 HF/NLTK 路径 + 端点配置 ----------------------------------
set -a; source "${SCRIPT_DIR}/env.sh" >/dev/null 2>&1 || true; set +a
[ -x "${FEW_PY:-}" ] || die "找不到 FEW_PY=${FEW_PY:-<空>}，请确认 envs/venv-lmeval 存在"

LLM_ENV="${ROOT_DIR}/configs/llm.env"
[ -f "$LLM_ENV" ] || die "缺少 $LLM_ENV。请执行：cp configs/llm.env.example configs/llm.env 并填入真实 key"
# shellcheck disable=SC1090
set -a; source "$LLM_ENV"; set +a

: "${FEW_EVAL_MODEL:?configs/llm.env 缺少 FEW_EVAL_MODEL}"
: "${FEW_EVAL_API_BASE:?configs/llm.env 缺少 FEW_EVAL_API_BASE}"
[ -n "${FEW_EVAL_API_KEY:-}" ] || die "configs/llm.env 缺少 FEW_EVAL_API_KEY"

API_BASE="${FEW_EVAL_API_BASE%/}"
CHAT_URL="${API_BASE}/chat/completions"
ENDPOINT_HOST="${API_BASE#*://}"; ENDPOINT_HOST="${ENDPOINT_HOST%%/*}"

TEMPERATURE="${TEMPERATURE_OVERRIDE:-${FEW_EVAL_TEMPERATURE:-1.0}}"
[ "$MODE" = "full" ] && [ -z "$TEMPERATURE_OVERRIDE" ] && TEMPERATURE="0.2"
[[ "$TEMPERATURE" =~ ^[0-9]*\.?[0-9]+$ ]] || die "--temperature 必须是数字，收到：$TEMPERATURE"
REASONING_EFFORT="${REASONING_EFFORT_OVERRIDE:-${FEW_EVAL_REASONING_EFFORT:-}}"
case "$REASONING_EFFORT" in off|none|false|-|0|Off|OFF) REASONING_EFFORT="" ;; esac

# 便于打印的「人性化」值
if [ "$LIMIT" = "0" ]; then LIMIT_DESC="全量"; else LIMIT_DESC="$LIMIT"; fi
if [ "$EVALUATE" = "1" ]; then EVAL_DESC="生成 + 评测"; else EVAL_DESC="只生成（--evaluate 开启评测）"; fi

# --- vendored 代码与数据自检 ----------------------------------------------
[ -d "$LCB_DIR/lcb_runner" ] || die "缺少 vendored 代码：${LCB_DIR}/lcb_runner。
  请执行：git clone --depth 1 https://github.com/LiveCodeBench/LiveCodeBench.git third_party/LiveCodeBench
  （third_party/ 已 gitignored，不要提交；克隆后需重新应用 4 处 patch，见 README）"
[ -f "$LCB_DATA_DIR/test.jsonl" ] || die "缺少本地数据：${LCB_DATA_DIR}/test.jsonl（先用 scripts/prepare_data.py 准备）"

# openai SDK / pebble 是否就绪（缺了在真正发请求时才炸，这里提前拦）
"${FEW_PY}" - <<'PYCHK' || die "缺少 LCB 运行依赖（需要 openai + pebble）；请执行：${FEW_PY} -m pip install -r requirements-eval.txt"
import importlib.util
import sys
missing = [m for m in ("openai", "pebble") if importlib.util.find_spec(m) is None]
if missing:
    print(f"[run_lcb][错误] 缺少 python 包：{', '.join(missing)}", file=sys.stderr)
    sys.exit(1)
PYCHK

# 模型必须在 lm_styles.LanguageModelStore 里（名字必须与服务端 id 完全一致）；
# 顺带取出 model_repr，后面用来定位产物目录。
MODEL_CHECK="$(
  PYTHONPATH="$LCB_DIR" "${FEW_PY}" - "$FEW_EVAL_MODEL" <<'PYMODEL' 2>&1
import sys
from lcb_runner.lm_styles import LanguageModelStore
name = sys.argv[1]
lm = LanguageModelStore.get(name)
if lm is None:
    print(f"MISSING\t候选里没有 {name!r}", file=sys.stderr)
    sys.exit(1)
print(f"{lm.model_repr}\t{lm.model_style.value}")
PYMODEL
)" || die "模型 ${FEW_EVAL_MODEL} 不在 lcb_runner/lm_styles.py 的 LanguageModelList 里。
  ⚠ model_name 必须与服务端 /models 的 id 完全一致（含 -1017 后缀），
    少了后缀会被网关静默路由到别的模型，分数不可比。
  需要在 lm_styles.py 的 LanguageModelList 里加一条（LMStyle.OpenAIChat）。"
MODEL_REPR="${MODEL_CHECK%%$'\t'*}"
MODEL_STYLE="${MODEL_CHECK##*$'\t'}"
[ -n "$MODEL_REPR" ] || die "无法解析 model_repr（LanguageModelStore 查询输出异常）：$MODEL_CHECK"

# --- 环境变量注入（key 只走环境变量，绝不进命令行） ------------------------
export OPENAI_KEY="$FEW_EVAL_API_KEY"          # oai_runner.py: OpenAI(api_key=os.getenv("OPENAI_KEY"))
export OPENAI_BASE_URL="$API_BASE"             # openai SDK 默认读它，再拼 /chat/completions
export OPENAI_API_KEY="$FEW_EVAL_API_KEY"      # 兜底：SDK 若忽略 OPENAI_KEY 时仍能认证
export LCB_LOCAL_DATA_DIR="$LCB_DATA_DIR"      # 本项目 patch：直读本地 raw jsonl
export LCB_REASONING_EFFORT="$REASONING_EFFORT" # 本项目 patch：透传 reasoning_effort
[ "$LIMIT" != "0" ] && export LCB_LIMIT="$LIMIT" || unset LCB_LIMIT
export PYTHONPATH="$LCB_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1                        # 全程不联网拉数据集
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# --- 产物目录 --------------------------------------------------------------
# lcb_runner 用相对路径 "output/<model_repr>/<scenario>_<n>_<temp>.json"
# （utils/path_utils.py），工作目录固定为 $LCB_DIR；把 $LCB_DIR/output 软链到
# 本次运行的目录，产物就落在仓库 outputs/lcb/<run_tag>/ 下，不污染 vendored 树。
RUN_TAG="${RUN_NAME:-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_DIR="${OUT_DIR}/${RUN_TAG}"
LOG="${RUN_DIR}/run.log"

# --- 组装命令 --------------------------------------------------------------
CMD=( "${FEW_PY}" -m lcb_runner.runner.main
      --model "$FEW_EVAL_MODEL"
      --scenario codegeneration
      --release_version "$RELEASE"
      --n "$N"
      --temperature "$TEMPERATURE"
      --top_p "$TOP_P"
      --max_tokens "$MAX_TOKENS"
      --multiprocess "$MULTIPROCESS"
      --openai_timeout "$OPENAI_TIMEOUT" )
[ "$EVALUATE" = "1" ] && CMD+=( --evaluate --num_process_evaluate "$NUM_PROC_EVAL" --timeout "$EVAL_TIMEOUT" )
[ -n "$CONTINUE_MODE" ] && CMD+=( "$CONTINUE_MODE" )

printf -v CMD_PRETTY '%q ' "${CMD[@]}"

redact_key() { local k="${1:-}"; [ -n "$k" ] || { printf '<空>'; return; }; printf '%s…(%d 字符)' "${k:0:6}" "${#k}"; }

log "模式          : ${MODE}（题目上限 LCB_LIMIT=${LIMIT_DESC}，n=${N}）"
log "场景/版本     : codegeneration / ${RELEASE}"
log "模型          : ${FEW_EVAL_MODEL}（model_repr=${MODEL_REPR}，style=${MODEL_STYLE}）"
log "端点          : ${CHAT_URL}"
log "api_key       : $(redact_key "$FEW_EVAL_API_KEY")（仅经 OPENAI_KEY 注入）"
log "max_tokens    : ${MAX_TOKENS}（reasoning 与 content 共享该预算；2000 会假 0，见文件头）"
log "temperature   : ${TEMPERATURE}  top_p=${TOP_P}"
log "reasoning     : ${REASONING_EFFORT:-<不下发>}"
log "并发 / 评测   : 生成 multiprocess=${MULTIPROCESS}；评测 num_process_evaluate=${NUM_PROC_EVAL} timeout=${EVAL_TIMEOUT}s"
log "评测          : ${EVAL_DESC}${CONTINUE_MODE:+（复用已有生成：${CONTINUE_MODE}）}"
log "数据          : ${LCB_DATA_DIR}（LCB_LOCAL_DATA_DIR，不联网）"
log "工作目录      : ${LCB_DIR}"
log "产物目录      : ${RUN_DIR}/${MODEL_REPR}"

if [ "$DRY_RUN" = "1" ]; then
    if [ "$LIMIT" = "0" ]; then LCB_LIMIT_SHOW="<不设，全量>"; else LCB_LIMIT_SHOW="$LIMIT"; fi
    log "[dry-run] 将执行（工作目录 ${LCB_DIR}）："
    log "  OPENAI_KEY=$(redact_key "$FEW_EVAL_API_KEY") OPENAI_BASE_URL=${API_BASE} \\"
    log "  LCB_LOCAL_DATA_DIR=${LCB_DATA_DIR} LCB_LIMIT=${LCB_LIMIT_SHOW} LCB_REASONING_EFFORT=${REASONING_EFFORT:-<不设>} \\"
    log "  ${CMD_PRETTY}"
    log "  # 产物：${RUN_DIR}/${MODEL_REPR}/  （output -> ${RUN_DIR} 软链）"
    log "  # 元信息：${RUN_DIR}/run_meta.json；日志：${LOG}"
    log "[dry-run] 未发出任何请求，未创建目录，未写 run_meta.json。"
    exit 0
fi

mkdir -p "$RUN_DIR" "$RUN_DIR/$MODEL_REPR"
ln -sfn "$RUN_DIR" "${LCB_DIR}/output"      # 绝对路径软链，每次运行重建

STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
T0=$(date -u +%s)

log "开始跑 lcb_runner（日志：${LOG}）"
( cd "$LCB_DIR" && exec "${CMD[@]}" ) 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}

T1=$(date -u +%s)
ENDED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
DURATION=$((T1 - T0))

# --- run_meta.json（永不含 key）-------------------------------------------
FEW_LCB_RUN_DIR="$RUN_DIR" FEW_LCB_RUN_TAG="$RUN_TAG" FEW_LCB_MODE="$MODE" \
FEW_LCB_LIMIT="$LIMIT" FEW_LCB_MODEL="$FEW_EVAL_MODEL" FEW_LCB_MODEL_REPR="$MODEL_REPR" \
FEW_LCB_RELEASE="$RELEASE" FEW_LCB_DATA_DIR="$LCB_DATA_DIR" \
FEW_LCB_ENDPOINT="$API_BASE" FEW_LCB_HOST="$ENDPOINT_HOST" FEW_LCB_N="$N" \
FEW_LCB_TEMPERATURE="$TEMPERATURE" FEW_LCB_TOP_P="$TOP_P" FEW_LCB_MAX_TOKENS="$MAX_TOKENS" \
FEW_LCB_REASONING="$REASONING_EFFORT" FEW_LCB_MULTIPROCESS="$MULTIPROCESS" \
FEW_LCB_NUM_PROC_EVAL="$NUM_PROC_EVAL" FEW_LCB_EVAL_TIMEOUT="$EVAL_TIMEOUT" \
FEW_LCB_EVALUATE="$EVALUATE" FEW_LCB_STARTED="$STARTED_AT" FEW_LCB_ENDED="$ENDED_AT" \
FEW_LCB_DURATION="$DURATION" FEW_LCB_EXIT_CODE="$RC" FEW_LCB_KEYSIZE="${#FEW_EVAL_API_KEY}" \
FEW_LCB_KEYPREFIX="${FEW_EVAL_API_KEY:0:6}" FEW_LCB_ROOT="$ROOT_DIR" \
FEW_LCB_CMD="$CMD_PRETTY" FEW_LCB_LOG="$LOG" \
    "${FEW_PY}" "${SCRIPT_DIR}/write_lcb_run_meta.py"

echo
log "用时 ${DURATION}s（退出码 ${RC}）"
log "产物：${RUN_DIR}/${MODEL_REPR}/"
ls -1 "${RUN_DIR}/${MODEL_REPR}" 2>/dev/null | sed 's/^/  · /'
if [ "$EVALUATE" = "1" ]; then
    "${FEW_PY}" - "$RUN_DIR/$MODEL_REPR" <<'PYSUM' || true
import glob, json, sys
d = sys.argv[1]
evals = sorted(glob.glob(d + "/*_eval.json"))
if evals:
    m = json.load(open(evals[-1]))
    # lcb_runner 落盘的是 [metrics, results, final_metadata] 三元组，metrics 在 [0]
    head = m[0] if isinstance(m, list) else m
    print(f"[run_lcb] pass@1 = {head.get('pass@1')}   ({evals[-1].split('/')[-1]})")
else:
    print("[run_lcb] 未找到 *_eval.json（评测未产生指标，或尚未开启 --evaluate）")
alls = sorted(glob.glob(d + "/*_eval_all.json"))
if alls:
    rows = json.load(open(alls[-1]))
    ok = sum(1 for r in rows if r.get("pass@1") == 1.0)
    bad = [r["question_id"] for r in rows if r.get("pass@1") != 1.0]
    print(f"[run_lcb] 通过 {ok}/{len(rows)} 题；未通过：{bad if bad else '无'}")
PYSUM
fi
log "元信息：${RUN_DIR}/run_meta.json"
[ "$RC" -eq 0 ] || warn "lcb_runner 退出码非 0，请看日志：${LOG}"
exit "$RC"
