#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# few-env-eval 评测主入口（OpenAI 兼容网关 / chat-completions 后端）
#
#   用法：
#     bash scripts/run_eval.sh --dry-run                        # 只打印将执行的命令（脱敏）
#     bash scripts/run_eval.sh --smoke                          # 三任务各 3 条（默认）
#     bash scripts/run_eval.sh --smoke --tasks ifeval           # 只跑 IFEval 冒烟
#     bash scripts/run_eval.sh --full                           # 三任务全量
#
#   常用选项：
#     --tasks a,b,c        任务列表（逗号或空格分隔；默认 aime25,gpqa_diamond_cot_zeroshot,ifeval）
#     --smoke | --full     每任务 --limit 3 / 全量
#     --concurrency N      并发（= model_args num_concurrent，默认 3）
#     --timeout S          单请求超时秒数（默认 1800）
#     --out-dir DIR        输出根目录（默认 outputs/）
#     --max-gen-toks N     覆盖【所有任务】的 max_gen_toks（透传 --gen_kwargs max_gen_toks=N）；
#                          一旦给出就顶掉下面的 per-task 预设表
#     --no-preset          禁用 per-task 预设表，退回「各任务 yaml / model_args 兜底」
#     --reasoning-effort V 覆盖 reasoning_effort；`off` 表示不下发该字段（默认取 configs/llm.env）
#     --temperature T      覆盖 temperature（默认取 configs/llm.env）
#     --run-name NAME      输出子目录名（默认 UTC 时间戳）
#     --dry-run            只打印命令，不发请求、不写 run_meta.json
#     --skip-precheck      跳过 output_type 预检
#     --online             关闭 HF_HUB_OFFLINE（默认离线）
#
#   单题生成预算（max_gen_toks）怎么定 —— per-task 预设表：
#     reasoning 模型会把 max_tokens 先全部花在 reasoning_content 上，预算不够时
#     content 直接是空串（不是 None），指标于是「假 0」。所以不能一刀切，按任务给：
#       ifeval                     16384   任务 yaml 自带 1280，实测被推理吃光；8192 仍截断
#       aime25                     32768   = 任务 yaml 原值，实测 3/3 且 content 完整
#       gpqa_diamond_cot_zeroshot  16384   任务 yaml 没写 max_gen_toks，兜底只有 256
#     优先级：--max-gen-toks（CLI） > 预设表 > 任务 yaml / model_args 的 _max_gen_toks。
#     --smoke 与 --full 用同一张表（否则冒烟分数没有预测价值）；--no-preset 可退回原始口径。
#     每个任务实际生效的值都会打印在日志里，并写进 _tasks.tsv 与 run_meta.json。
#
#   为什么必须用 local-chat-completions：
#     该网关的 /completions 是 Responses-API 转发（无 choices、无 logprobs），
#     因此 loglikelihood / multiple_choice 类任务【必然失败】。脚本在开跑前做
#     output_type 预检，遇到非 generate_until 的任务直接报错退出（不浪费调用）。
#
#   为什么不需要 tokenizer / transformers：
#     lm_eval 0.4.13 的 LocalChatCompletion 默认 tokenizer_backend=None
#     （models/openai_completions.py:189 的默认值），TemplateAPI.__init__ 在
#     tokenizer_backend 为 None 时直接 self.tokenizer=None、tokenized_requests=False
#     （models/api_models.py:198-200），tok_encode 原样返回字符串
#     （models/openai_completions.py:283-291）。所以：
#       · 千万不要传 tokenizer_backend=auto —— 那会去探测 /tokenizer_info（404）
#         然后回退 huggingface，进而 import transformers + 拉 HF repo，必然失败。
#       · 必须带 --apply_chat_template：它不会“套模板”，只是把 messages 序列化成
#         JsonChatStr(json.dumps(...))（models/api_models.py:338-350），供
#         _create_payload 断言 messages 是 list[dict]（openai_completions.py:236-242）。
#
#   密钥来源：configs/llm.env（已被 .gitignore 忽略），只导出为 OPENAI_API_KEY，
#             不进入命令行参数，不进日志，不进 run_meta.json。
# ---------------------------------------------------------------------------
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# --- 默认值 ----------------------------------------------------------------
MODE="smoke"                       # smoke | full
TASKS_RAW="aime25,gpqa_diamond_cot_zeroshot,ifeval"
CONCURRENCY=3
TIMEOUT=1800                       # 秒，单请求；reasoning + 长输出很慢
OUT_DIR="${ROOT_DIR}/outputs"
LIMIT_EXPLICIT=""
MAX_GEN_TOKS=""
NO_PRESET=0                        # 1 = 不用 per-task 预设表
REASONING_EFFORT_OVERRIDE=""
TEMPERATURE_OVERRIDE=""
RUN_NAME=""
DRY_RUN=0
SKIP_PRECHECK=0
OFFLINE_MODE=1

die()  { printf '\033[31m[run_eval][错误]\033[0m %s\n' "$*" >&2; exit 2; }
warn() { printf '\033[33m[run_eval][警告]\033[0m %s\n' "$*" >&2; }
log()  { printf '[run_eval] %s\n' "$*"; }

usage() { sed -n '2,40p' "${BASH_SOURCE[0]:-$0}" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
    case "$1" in
        --smoke)        MODE="smoke" ;;
        --full)         MODE="full" ;;
        --tasks)        [ $# -ge 2 ] || die "--tasks 需要参数（逗号或空格分隔）"; TASKS_RAW="$2"; shift ;;
        --tasks=*)      TASKS_RAW="${1#*=}" ;;
        --concurrency)  [ $# -ge 2 ] || die "--concurrency 需要参数"; CONCURRENCY="$2"; shift ;;
        --concurrency=*) CONCURRENCY="${1#*=}" ;;
        --timeout)      [ $# -ge 2 ] || die "--timeout 需要参数"; TIMEOUT="$2"; shift ;;
        --timeout=*)    TIMEOUT="${1#*=}" ;;
        --out-dir)      [ $# -ge 2 ] || die "--out-dir 需要参数"; OUT_DIR="$2"; shift ;;
        --out-dir=*)    OUT_DIR="${1#*=}" ;;
        --limit)        [ $# -ge 2 ] || die "--limit 需要参数"; LIMIT_EXPLICIT="$2"; shift ;;
        --limit=*)      LIMIT_EXPLICIT="${1#*=}" ;;
        --max-gen-toks) [ $# -ge 2 ] || die "--max-gen-toks 需要参数"; MAX_GEN_TOKS="$2"; shift ;;
        --max-gen-toks=*) MAX_GEN_TOKS="${1#*=}" ;;
        --no-preset)    NO_PRESET=1 ;;
        --reasoning-effort) [ $# -ge 2 ] || die "--reasoning-effort 需要参数（或空字符串 = 不下发）"; REASONING_EFFORT_OVERRIDE="$2"; shift ;;
        --reasoning-effort=*) REASONING_EFFORT_OVERRIDE="${1#*=}" ;;
        --temperature)  [ $# -ge 2 ] || die "--temperature 需要参数"; TEMPERATURE_OVERRIDE="$2"; shift ;;
        --temperature=*) TEMPERATURE_OVERRIDE="${1#*=}" ;;
        --run-name)     [ $# -ge 2 ] || die "--run-name 需要参数"; RUN_NAME="$2"; shift ;;
        --run-name=*)   RUN_NAME="${1#*=}" ;;
        --online)       OFFLINE_MODE=0 ;;
        --skip-precheck) SKIP_PRECHECK=1 ;;
        --dry-run)      DRY_RUN=1 ;;
        -h|--help)      usage; exit 0 ;;
        *)              die "未知参数：$1（用 --help 查看用法）" ;;
    esac
    shift
done

[ "$MODE" = "smoke" ] && { LIMIT="${LIMIT_EXPLICIT:-3}"; } || { LIMIT="${LIMIT_EXPLICIT:-}"; }
[[ "$CONCURRENCY" =~ ^[0-9]+$ ]] || die "--concurrency 必须是正整数，收到：$CONCURRENCY"
[[ "$TIMEOUT" =~ ^[0-9]+$ ]]     || die "--timeout 必须是正整数，收到：$TIMEOUT"
if [ -n "$LIMIT" ]; then [[ "$LIMIT" =~ ^[0-9]+$ ]] || die "--limit 必须是正整数，收到：$LIMIT"; fi
if [ -n "$MAX_GEN_TOKS" ]; then [[ "$MAX_GEN_TOKS" =~ ^[0-9]+$ ]] || die "--max-gen-toks 必须是正整数，收到：$MAX_GEN_TOKS"; fi

# 任务名：逗号/空白都接受，最后一个 token 不含逗号时也允许空格分隔的多个名字
TASKS_RAW="${TASKS_RAW//,/ }"
read -r -a TASKS <<<"$TASKS_RAW"
[ "${#TASKS[@]}" -gt 0 ] || die "任务列表为空"
for t in "${TASKS[@]}"; do
    case "$t" in
        gpqa_diamond_zeroshot|gpqa_main_zeroshot|gpqa_extended_zeroshot|gpqa_diamond_n_shot|gpqa_main_n_shot|gpqa_extended_n_shot)
            die "任务 '$t' 的 output_type 是 multiple_choice（需要 prompt logprobs），本网关的 /completions 是 Responses-API 转发、不返回 logprobs，必然 100% 失败。请改用对应的 __cot__ 变体，例如 gpqa_diamond_cot_zeroshot。" ;;
    esac
done

# --- per-task 单题生成预算预设表 -------------------------------------------
# 规则全部来自实测（见 README「实测记录」），不是猜的：
#   ifeval      任务 yaml 写死 1280 → 实测 completion_tokens 与 reasoning_tokens 严格
#               相等、finish_reason=length、content="" → 四项指标假 0；8192 仍截断；
#               16384 时 finish_reason=stop、content 完整、四项 1.0。
#   aime25      任务 yaml 本来就是 32768（aime25.yaml:25），实测 3/3 exact_match=1.0、
#               content 以 \boxed{} 正常收尾，无需改；保留原值以免难题被截断。
#   gpqa cot    任务 yaml 的 generation_kwargs 没写 max_gen_toks
#               （_gpqa_cot_zeroshot_yaml:25-29）→ 回落到 model_args 的 _max_gen_toks=256
#               （api_models.py:173）→ 实测 content=""、filtered="[invalid]"、双指标 0；
#               16384 时 flexible-extract=1.0。
# 生效优先级：--max-gen-toks（CLI） > 本表 > 任务 yaml / model_args 兜底。
preset_max_gen_toks() {
    case "$1" in
        ifeval)                                   printf '%s' 16384 ;;
        aime25)                                   printf '%s' 32768 ;;
        gpqa_diamond_cot_zeroshot|gpqa_main_cot_zeroshot|gpqa_extended_cot_zeroshot)
                                                  printf '%s' 16384 ;;
        *)                                        printf '%s' "" ;;   # 未预设 → 沿用 yaml
    esac
}

# 预设表的可读形式（进 run_meta.json 与 dry-run 日志）
preset_table_pretty() {
    printf 'ifeval=%s aime25=%s gpqa_*_cot_zeroshot=%s' 16384 32768 16384
}

# --- 环境：项目内 HF/NLTK 路径 + 端点配置 ----------------------------------
set -a; source "${SCRIPT_DIR}/env.sh" >/dev/null 2>&1 || true; set +a
# env.sh 的提示信息已丢弃；下面显式检查关键变量
[ -x "${FEW_PY:-}" ] || die "找不到 FEW_PY=${FEW_PY:-<空>}，请确认 envs/venv-lmeval 存在（先 source scripts/env.sh）"

LLM_ENV="${ROOT_DIR}/configs/llm.env"
[ -f "$LLM_ENV" ] || die "缺少 $LLM_ENV。请执行：cp configs/llm.env.example configs/llm.env 并填入真实 api_key"
# shellcheck disable=SC1090
set -a; source "$LLM_ENV"; set +a

: "${FEW_EVAL_MODEL:?configs/llm.env 缺少 FEW_EVAL_MODEL}"
: "${FEW_EVAL_API_BASE:?configs/llm.env 缺少 FEW_EVAL_API_BASE}"
[ -n "${FEW_EVAL_API_KEY:-}" ] || die "configs/llm.env 缺少 FEW_EVAL_API_KEY"
[ -n "${FEW_EVAL_TEMPERATURE:-}" ] || FEW_EVAL_TEMPERATURE="0.0"

API_BASE="${FEW_EVAL_API_BASE%/}"
CHAT_URL="${API_BASE}/chat/completions"
ENDPOINT_HOST="${API_BASE#*://}"; ENDPOINT_HOST="${ENDPOINT_HOST%%/*}"

TEMPERATURE="${TEMPERATURE_OVERRIDE:-$FEW_EVAL_TEMPERATURE}"
REASONING_EFFORT="${REASONING_EFFORT_OVERRIDE:-${FEW_EVAL_REASONING_EFFORT:-}}"
# `--reasoning-effort off` = 明确不下发该字段（用于和 reasoning 开着时的结果做对比）。
# 注意区分：不传该参数 = 用 configs/llm.env 里的值；传 off = 真的不发。
case "$REASONING_EFFORT" in off|none|false|-|Off|OFF) REASONING_EFFORT="" ;; esac

# 该端点只支持 chat-completions，且 key 只走环境变量
export OPENAI_API_KEY="$FEW_EVAL_API_KEY"
if [ "$OFFLINE_MODE" = "1" ]; then
    export HF_HUB_OFFLINE=1
    export HF_DATASETS_OFFLINE=1
fi
# 关掉 lm-eval 的请求级缓存以外的副作用：不写 wandb 等（CLI 默认就关）

# --- 脱敏工具 --------------------------------------------------------------
redact_key() { # 前 6 位 + 长度，绝不回显完整 key
    local k="${1:-}"
    [ -n "$k" ] || { printf '<空>'; return; }
    printf '%s…(%d 字符)' "${k:0:6}" "${#k}"
}

# --- model_args / gen_kwargs ----------------------------------------------
# 注意：不要加 tokenizer_backend（见文件头说明）。
# BASE_GEN_KWARGS 是【所有任务共用】的部分；max_gen_toks 不进这里，
# 而是每个任务在循环里按「CLI > 预设表 > 不传（= 用 yaml / _max_gen_toks）」单独算，
# 否则一张表覆盖不了 ifeval 1280 / aime25 32768 / gpqa 256 这种差异。
MODEL_ARGS=( "model=${FEW_EVAL_MODEL}" "base_url=${CHAT_URL}" "num_concurrent=${CONCURRENCY}" "timeout=${TIMEOUT}" )

BASE_GEN_KWARGS=( "temperature=${TEMPERATURE}" )
[ -n "$REASONING_EFFORT" ] && BASE_GEN_KWARGS+=( "reasoning_effort=${REASONING_EFFORT}" )

RUN_TAG="${RUN_NAME:-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_DIR="${OUT_DIR}/${RUN_TAG}"

log "模式          : ${MODE}（limit=${LIMIT:-<全量>}）"
log "任务          : ${TASKS[*]}"
log "模型          : ${FEW_EVAL_MODEL}"
log "端点          : ${CHAT_URL}"
log "api_key       : $(redact_key "$FEW_EVAL_API_KEY")（仅经 OPENAI_API_KEY 注入）"
log "temperature   : ${TEMPERATURE}"
log "reasoning     : ${REASONING_EFFORT:-<不下发>}"
if [ -n "$MAX_GEN_TOKS" ]; then
    log "max_gen_toks  : ${MAX_GEN_TOKS}（来源：--max-gen-toks，对【所有任务】生效，已顶掉预设表）"
elif [ "$NO_PRESET" = "1" ]; then
    log "max_gen_toks  : <沿用各任务 yaml / model_args 兜底 256>（--no-preset 关闭了预设表）"
else
    log "max_gen_toks  : 预设表 $(preset_table_pretty)（未列出的任务沿用 yaml）"
fi
log "服务端上限    : FEW_EVAL_MAX_TOKENS=${FEW_EVAL_MAX_TOKENS:-未设}（能力上限，不是单题预算）"
log "并发 / 超时   : ${CONCURRENCY} / ${TIMEOUT}s"
log "输出目录      : ${RUN_DIR}"
[ "$OFFLINE_MODE" = "1" ] && log "HF 离线模式   : 开（HF_HUB_OFFLINE=1，避免评测期访问 Hub）"

# --- 预检：output_type 必须是 generate_until -------------------------------
if [ "$SKIP_PRECHECK" = "1" ]; then
    warn "已跳过 output_type 预检（--skip-precheck）"
else
    log "预检：解析各任务 output_type（离线，只读任务配置）…"
    if [ "$DRY_RUN" = "1" ]; then
        log "   [dry-run] ${FEW_PY} <预检脚本> ${TASKS[*]}"
    else
        "${FEW_PY}" - "${TASKS[@]}" <<'PYCHECK'
# 纯配置级预检：只用任务索引 + yaml（不加载任何数据集、不发网络请求）。
#   · kind=task 且 yaml 里有 output_type        -> 直接判定
#   · kind=group 且 cfg 里有 task: [...]        -> 递归展开子任务
#   · 都没有（tag 分组 / 名字不存在）           -> WARN，不阻断
# 这一层能在【发出任何模型请求之前】拦住 mmlu / arc_easy / gpqa_*_zeroshot
# 这类需要 logprobs 的任务，比让它跑一半再崩掉可靠得多。
import sys

names = [n for n in sys.argv[1:] if n]
try:
    from lm_eval.tasks import TaskManager
    from lm_eval.tasks._yaml_loader import load_yaml

    tm = TaskManager()
except Exception as exc:  # noqa: BLE001
    print(f"[precheck] 无法初始化 TaskManager: {type(exc).__name__}: {exc}", file=sys.stderr)
    sys.exit(3)

ok, bad, warns = [], {}, []
seen = set()
budget = [4000]


def note_warn(msg):
    if msg not in warns:
        warns.append(msg)


def resolve(name: str, depth: int = 0) -> None:
    if name in seen or budget[0] <= 0:
        return
    seen.add(name)
    budget[0] -= 1
    if depth > 6:
        note_warn(f"{name}（分组嵌套过深，未展开）")
        return
    entry = None
    try:
        entry = tm._entry(name)
    except Exception as exc:  # noqa: BLE001
        note_warn(f"{name}（索引查询失败: {type(exc).__name__}）")
        return
    cfg = (getattr(entry, "cfg", None) or {}) if entry is not None else {}
    ot = cfg.get("output_type")
    if ot is None:
        yaml_path = getattr(entry, "yaml_path", None) if entry is not None else None
        if yaml_path:
            try:
                ot = load_yaml(yaml_path, resolve_func=False, recursive=True).get("output_type")
            except Exception as exc:  # noqa: BLE001
                note_warn(f"{name}（yaml 解析失败: {type(exc).__name__}）")
    if ot is not None:
        if ot == "generate_until":
            ok.append(f"{name}:{ot}")
        else:
            bad[name] = ot
        return
    subtasks = cfg.get("task")
    if subtasks:
        for sub in subtasks:
            resolve(str(sub), depth + 1)
        return
    note_warn(f"{name}（tag 分组或名字未索引，无法静态判定 output_type）")


for n in names:
    resolve(n)

for line in ok:
    print(f"[precheck] OK   {line}")
for line in warns:
    print(f"[precheck] WARN {line}")
if bad:
    print("[precheck] 以下任务需要 loglikelihood / prompt logprobs，本网关不支持：", file=sys.stderr)
    shown = list(bad.items())[:10]
    for name, ot in shown:
        print(f"[precheck]   FAIL {name}: output_type={ot}", file=sys.stderr)
    if len(bad) > len(shown):
        print(f"[precheck]   … 另有 {len(bad) - len(shown)} 个同类任务", file=sys.stderr)
    print(
        "[precheck] 原因：local-chat-completions 的 loglikelihood 直接 NotImplementedError，"
        "本网关 /completions 也不返回 logprobs。请换 generate_until 变体（如 gpqa_*_cot_zeroshot）。",
        file=sys.stderr,
    )
    sys.exit(4)
print(f"[precheck] 通过：{len(ok)} 个任务均为 generate_until；未加载数据集、未发模型请求")
PYCHECK
        rc=$?
        if [ "$rc" -eq 4 ]; then
            die "预检失败：存在非 generate_until 任务，已在上面列出；未发出任何模型请求。"
        elif [ "$rc" -ne 0 ]; then
            warn "预检未能完成（退出码 $rc）。可加 --skip-precheck 跳过，但要自行确认任务类型是 generate_until。"
        fi
    fi
fi

# --- 逐任务执行 ------------------------------------------------------------
# dry-run 不创建任何目录/文件，只打印命令
if [ "$DRY_RUN" = "1" ]; then
    TASK_RECORD="/dev/null"
else
    mkdir -p "$RUN_DIR"
    TASK_RECORD="${RUN_DIR}/_tasks.tsv"
    : >"$TASK_RECORD"
fi

FAILED=()
STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

for task in "${TASKS[@]}"; do
    TASK_DIR="${RUN_DIR}/${task}"
    TASK_LOG="${RUN_DIR}/${task}.log"
    [ "$DRY_RUN" = "1" ] || mkdir -p "$TASK_DIR"

    # --- 该任务实际生效的 max_gen_toks：CLI > 预设表 > 不传（任务 yaml / _max_gen_toks）---
    if [ -n "$MAX_GEN_TOKS" ]; then
        TASK_MAX_GEN_TOKS="$MAX_GEN_TOKS"; MAXGEN_SOURCE="cli(--max-gen-toks)"
    elif [ "$NO_PRESET" = "1" ]; then
        TASK_MAX_GEN_TOKS="";              MAXGEN_SOURCE="yaml(--no-preset)"
    else
        TASK_MAX_GEN_TOKS="$(preset_max_gen_toks "$task")"
        if [ -n "$TASK_MAX_GEN_TOKS" ]; then MAXGEN_SOURCE="preset"; else MAXGEN_SOURCE="yaml"; fi
    fi
    TASK_GEN_KWARGS=( "${BASE_GEN_KWARGS[@]}" )
    [ -n "$TASK_MAX_GEN_TOKS" ] && TASK_GEN_KWARGS+=( "max_gen_toks=${TASK_MAX_GEN_TOKS}" )

    CMD=( "${FEW_PY}" -m lm_eval run
          --model local-chat-completions
          --model_args "${MODEL_ARGS[@]}"
          --tasks "${task}"
          --apply_chat_template
          --gen_kwargs "${TASK_GEN_KWARGS[@]}"
          --output_path "${TASK_DIR}"
          --log_samples )
    [ -n "$LIMIT" ] && CMD+=( --limit "${LIMIT}" )

    # 便于粘贴复现的 shell 形式（key 不在命令里，故天然脱敏）
    printf -v CMD_PRETTY '%q ' "${CMD[@]}"

    log "──── ${task} ────"
    log "max_gen_toks  : ${TASK_MAX_GEN_TOKS:-不传（用任务 yaml / model_args _max_gen_toks=256）}（来源：${MAXGEN_SOURCE}）"
    if [ "$DRY_RUN" = "1" ]; then
        log "OPENAI_API_KEY=$(redact_key "$FEW_EVAL_API_KEY") ${CMD_PRETTY}"
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$task" "dry-run" "0" "$TASK_DIR" "$TASK_LOG" \
            "$TASK_MAX_GEN_TOKS" "$MAXGEN_SOURCE" >>"$TASK_RECORD"
        continue
    fi

    t0=$(date -u +%s)
    "${CMD[@]}" 2>&1 | tee "$TASK_LOG"
    rc=${PIPESTATUS[0]}
    t1=$(date -u +%s)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$task" "$rc" "$((t1 - t0))" "$TASK_DIR" "$TASK_LOG" \
        "$TASK_MAX_GEN_TOKS" "$MAXGEN_SOURCE" >>"$TASK_RECORD"
    if [ "$rc" -eq 0 ]; then
        log "${task} 完成，用时 $((t1 - t0))s"
    else
        warn "${task} 失败（退出码 ${rc}），日志：${TASK_LOG}；继续下一个任务"
        FAILED+=("${task}(rc=${rc})")
    fi
done

ENDED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# --- run_meta.json（永不含 key）-------------------------------------------
# 实际写入逻辑在 scripts/write_run_meta.py（std-lib only），全部通过环境变量传参，
# 密钥只以「前 6 位 + 长度」形式出现。
write_meta() {
    # 预设表 / 生效策略：只写进 json，不含任何密钥
    if [ -n "$MAX_GEN_TOKS" ]; then
        local policy="cli(--max-gen-toks=${MAX_GEN_TOKS}) > preset > task yaml"
    elif [ "$NO_PRESET" = "1" ]; then
        local policy="task yaml only（--no-preset 关闭预设表）"
    else
        local policy="cli > preset > task yaml（--smoke/--full 共用同一张表）"
    fi
    FEW_RUN_TAG="$RUN_TAG" FEW_RUN_DIR="$RUN_DIR" FEW_RUN_MODE="$MODE" FEW_RUN_LIMIT="$LIMIT" \
    FEW_RUN_TASKS="${TASKS[*]}" FEW_RUN_MODEL="$FEW_EVAL_MODEL" FEW_RUN_CHAT_URL="$CHAT_URL" \
    FEW_RUN_HOST="$ENDPOINT_HOST" FEW_RUN_TEMPERATURE="$TEMPERATURE" FEW_RUN_REASONING="$REASONING_EFFORT" \
    FEW_RUN_MAX_GEN_TOKS="$MAX_GEN_TOKS" FEW_RUN_SERVER_MAX_TOKENS="${FEW_EVAL_MAX_TOKENS:-}" \
    FEW_RUN_PRESETS="$(printf 'ifeval=%s|aime25=%s|gpqa_diamond_cot_zeroshot=%s' 16384 32768 16384)" \
    FEW_RUN_POLICY="$policy" \
    FEW_RUN_CONCURRENCY="$CONCURRENCY" FEW_RUN_TIMEOUT="$TIMEOUT" FEW_RUN_DRY="$DRY_RUN" \
    FEW_RUN_STARTED="$STARTED_AT" FEW_RUN_ENDED="$ENDED_AT" FEW_RUN_KEYSIZE="${#FEW_EVAL_API_KEY}" \
    FEW_RUN_KEYPREFIX="${FEW_EVAL_API_KEY:0:6}" FEW_RUN_ROOT="$ROOT_DIR" FEW_RUN_RECORD="$TASK_RECORD" \
    FEW_RUN_MODEL_ARGS="$(printf '%s|' "${MODEL_ARGS[@]}")" \
    FEW_RUN_GEN_KWARGS="$(printf '%s|' "${BASE_GEN_KWARGS[@]}")" \
    "${FEW_PY}" "${SCRIPT_DIR}/write_run_meta.py"
}

if [ "$DRY_RUN" != "1" ]; then
    write_meta
    echo
    log "全部任务结束。输出：${RUN_DIR}"
    log "  · 每任务结果：${RUN_DIR}/<task>/results_*.json（含 samples jsonl）"
    log "  · 运行元信息：${RUN_DIR}/run_meta.json"
    if [ "${#FAILED[@]}" -gt 0 ]; then
        warn "失败任务：${FAILED[*]}"
        exit 1
    fi
    exit 0
else
    log "[dry-run] 未发出任何请求，未写 run_meta.json。"
    exit 0
fi
