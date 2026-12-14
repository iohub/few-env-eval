# few-env-eval

用 **本地 OpenAI 兼容端点**（vLLM / LM Studio / Ollama 的 `/v1` 服务）跑四项基准的轻量评测环境：

| 基准 | 考什么 | 规模 |
| --- | --- | --- |
| **AIME25** | 2025 年 AIME 数学竞赛题 | 30 题 |
| **GPQA Diamond** | 研究生级理科 4 选 1 | 198 题 |
| **IFEval** | 指令遵循（25 类可验证指令） | 541 条 prompt |
| **LiveCodeBench v6** | 无污染代码生成 | 1055 题 |

本仓库负责两件事：**数据准备**（把上面四个数据集下载到项目内 `data/`，校验行数与关键字段，
并证明断网后仍可加载）和**评测执行**（`scripts/run_eval.sh` 跑 AIME25 / GPQA-cot / IFEval；
LiveCodeBench 只有数据，尚未接入代码执行沙箱）。不装 torch/transformers/vllm——端点走 HTTP。

详细背景（各基准的坑、评测参数、分数对照）见 [`docs/local-eval-guide.md`](docs/local-eval-guide.md)。

---

## 快速上手

```bash
# 0）先激活项目环境（必须！见下面「为什么必须先 source」）
source scripts/env.sh

# 1）下载 + 缓存（幂等：已存在且大小正确则跳过）
$FEW_PY scripts/prepare_data.py

# 2）校验（打印每一项实测数字，并自动在断网模式下复跑一遍）
$FEW_PY scripts/verify_data.py
```

不想 source 也可以直接用 venv 里的 python：

```bash
envs/venv-lmeval/bin/python scripts/prepare_data.py
envs/venv-lmeval/bin/python scripts/verify_data.py
```

依赖版本锁定见 [`requirements-eval.txt`](requirements-eval.txt)（lm_eval / datasets / huggingface_hub
+ ifeval 的两个隐式依赖 langdetect、immutabledict）；`envs/venv-lmeval` 不入库，换机器时用它重建。

`prepare_data.py` 会顺带把 IFEval **打分**阶段要用的 NLTK 数据（`punkt` / `punkt_tab`）
装到 `data/nltk_data/`（`source scripts/env.sh` 会 export `NLTK_DATA` 指向它），
这样断网机器上打分也不会触发 `nltk.download()`。

`prepare_data.py` 会生成两个清单文件，供 review 时核对：

- `data/MANIFEST.md` —— 人可读表格（repo id / commit sha / license / 每个文件的大小、行数、sha256）
- `data/MANIFEST.json` —— 机器可读，内容同上

其他常用参数：

```bash
python scripts/prepare_data.py --offline        # 只校验本地快照，不联网
python scripts/prepare_data.py --lcb-release release_v5
python scripts/verify_data.py   --no-replay     # 跳过断网复跑
```

---

## 数据清单（实测值）

| 基准 | HF repo id | 行数 | 许可 | 备注 |
| --- | --- | --- | --- | --- |
| AIME25 | `math-ai/aime25` | **30** | apache-2.0 | Dataset Viewer 不可用，只能读 raw `test.jsonl` |
| GPQA Diamond | `idavidrein/gpqa`（gated） | **198** | cc-by-4.0 | 需 `HF_TOKEN` + 同意条款；用 `gpqa_diamond.csv` |
| IFEval | `google/IFEval` | **541** | apache-2.0 | lm-eval 用 `test_split: train` |
| LiveCodeBench v6 | `livecodebench/code_generation_lite` | **1055** | HF 卡片标 `cc`（官方 GitHub 为 MIT） | `release_v6` = `test.jsonl` + `test2..6.jsonl`，约 4.2 GiB |

LiveCodeBench v6 难度分布实测：easy 322 / medium 383 / hard 350；题目日期覆盖 2023-05-07 … 2025-04-06。

数据集本体不入库（`.gitignore` 忽略 `data/*`，仅保留 `MANIFEST.md` 与 `MANIFEST.json`）。
换机器或重建环境时重跑 `prepare_data.py`，即可按 MANIFEST 里的 sha256 比对完整性。

---

## 为什么必须先 `source scripts/env.sh`

它做三件事：

1. `export HF_HOME=<repo>/data/hf-cache` —— 把 Hugging Face 缓存锁在项目内；
2. 派生 `HF_HUB_CACHE` / `HF_DATASETS_CACHE`，并关掉遥测；
3. 保留你外部已有的 `HF_TOKEN`（脚本里不写任何 token 明文）。

**不 source 的后果**：`datasets` / `lm_eval` 会退回到 `~/.cache/huggingface`，
数据被重新下到项目外——既污染 home 目录，也让「断网可用」的验证失效
（离线复跑会找不到项目内缓存）。跑任何评测命令前都要先 `source scripts/env.sh`。

---

## 冒烟 / 全量评测

密钥放在 `configs/llm.env`（**已被 `.gitignore` 忽略**，入库的只有占位符模板 `configs/llm.env.example`）：

```bash
cp configs/llm.env.example configs/llm.env   # 首次：填入真实的 FEW_EVAL_API_KEY
git check-ignore -v configs/llm.env          # 应当命中 .gitignore 的 configs/llm.env 规则
```

**所有评测命令都要求 `source configs/llm.env`**（`scripts/run_eval.sh` 与 `scripts/run_lcb.sh`
都会自己 source 它，所以直接 `bash scripts/…` 即可；手写 `lm_eval` / `lcb_runner` 命令时则必须先
`source configs/llm.env`，脚本内的预检会以「缺少 configs/llm.env」直接退出）。
因为它被 `.gitignore` 忽略、**不入库**，所以**换机器必须自己建这个文件**——仓库里只有占位符模板。

跑评测只有三条命令：

```bash
bash scripts/run_eval.sh --dry-run   # 只打印将要执行的命令（key 脱敏，不发请求）
bash scripts/run_eval.sh --smoke     # aime25 + gpqa_diamond_cot_zeroshot + ifeval，各 --limit 3
bash scripts/run_eval.sh --full      # 同样三项，全量
```

第四项基准 **LiveCodeBench v6 走另一个入口**（要跑官方代码执行沙箱、要直读本地 raw jsonl）：

```bash
bash scripts/run_lcb.sh --dry-run            # 只打印命令
bash scripts/run_lcb.sh --smoke --evaluate   # 前 3 题 × n=1 + 沙箱评测（实测 34 s，pass@1=1.0）
bash scripts/run_lcb.sh --full  --evaluate   # 1055 题 × n=10
```

细节（6 处 vendor patch、`max_tokens` 2000/16384 实测对比、全量外推）见下面
「第四项基准：LiveCodeBench v6」一节。

三条都不用额外参数：`--smoke` 与 `--full` 会**自动套用 per-task 单题预算预设表**
（`ifeval=16384 / aime25=32768 / gpqa_diamond_cot_zeroshot=16384`，依据见下面的「冒烟实测记录 / 三条红线」），
每个任务实际生效的 `max_gen_toks` 会打印在日志里、写进 `_tasks.tsv` 与 `run_meta.json`。
要统一覆盖就加 `--max-gen-toks N`；要退回「各任务 yaml 原值」就加 `--no-preset`。

产物在 `outputs/<UTC 时间戳>/`：`<task>/results_*.json`、`<task>/<model>/samples_*.jsonl`、
`<task>.log`、`run_meta.json`（任务 / limit / 模型 / 端点 host / reasoning_effort / temperature /
lm_eval 版本 / git HEAD / 脱敏后的 model_args 与 gen_kwargs）。**key 只经 `OPENAI_API_KEY`
环境变量注入**，不进命令行、不进日志、不进 `run_meta.json`。

**为什么只能跑 `generate_until` 任务**：`local-chat-completions` 的 `loglikelihood()` 直接抛
`NotImplementedError`，而这个网关的 `/completions` 是 Responses-API 转发、不返回 logprobs。
所以 **GPQA 只能用 `gpqa_diamond_cot_zeroshot`**；`gpqa_diamond_zeroshot`、`mmlu*`、`arc_*`
这类 `multiple_choice` 任务必然失败。`run_eval.sh` 会在开跑前做一次**纯配置级预检**
（读任务 yaml 的 `output_type`，不加载数据集、不发请求），命中就报错退出。

其它三条容易踩的：

- **不要**给 `--model_args` 加 `tokenizer_backend`。默认 `None` 时 lm_eval 全程不需要 tokenizer
  （`tok_encode` 原样返回字符串，无需 `transformers`）；加了 `auto` 会去探测 `/tokenizer_info`
  （本网关 404）→ 回退 `huggingface` → `import transformers` → 想拉一个不存在的 HF repo。
- `--apply_chat_template` 是**必填**，但**不会**重复套模板：它只是把 prompt 序列化成
  `messages` 列表（模板渲染需要 tokenizer，而这里没有 tokenizer）。
- **`reasoning_content` 与 `content` 共享 `max_tokens` 预算**：预算太小会拿到 `content=""` 的
  **假 0**（IFEval 默认 1280、GPQA 兜底 256 都会命中），而 `--reasoning-effort off` **救不回来**——
  论证见下面「三条红线」。脚本已按任务预设好预算，默认不用管。

### 冒烟实测记录（一次端到端跑完，2026-12-14；`temperature=1.0`、`reasoning_effort=max`、并发 3）

一条命令跑完三项 lm-eval（不带 `--tasks`，走默认三项；`--smoke` = 每任务 `--limit 3`），LCB 走另一个入口：

```bash
bash scripts/run_eval.sh --smoke              ; echo "exit=$?"   # exit=0，总墙钟 165 s
bash scripts/run_lcb.sh  --smoke --evaluate   ; echo "exit=$?"   # exit=0，34 s
```

| 基准 | 任务名 | 冒烟样本数 | 实际单题预算 | 实测指标（metric 全名） | 墙钟 |
| --- | --- | --- | --- | --- | --- |
| AIME 2025 | `aime25` | 3（`--limit 3`） | `max_gen_toks=32768`（preset） | `exact_match,none` = **0.6667**（2/3） | 86 s |
| GPQA Diamond | `gpqa_diamond_cot_zeroshot` | 3 | `max_gen_toks=16384`（preset） | `exact_match,flexible-extract` = **1.0**；`exact_match,strict-match` = **0.0**（抽取失败，见红线 2） | 20 s |
| IFEval | `ifeval` | 3 | `max_gen_toks=16384`（preset） | `prompt_level_strict_acc,none` = **1.0**、`inst_level_strict_acc,none` = **1.0**、`prompt_level_loose_acc,none` = **1.0**、`inst_level_loose_acc,none` = **1.0** | 54 s |
| LiveCodeBench v6 | `lcb_runner`（`--scenario codegeneration` + `--release_version release_v6`） | 3 题 × n=1（`LCB_LIMIT=3`） | `max_tokens=16384` | `pass@1` = **1.0**（3/3，沙箱真实执行） | 34 s（生成 28 s + 评测 3 s + 加载 3 s） |

三项 lm-eval 合计 **160 s**（86 + 20 + 54），加上环境与预检共 **165 s**，`exit=0`。

**每个任务实际生效的预算记在 `_tasks.tsv`**（`outputs/<UTC 时间戳>/`，列：task / exit_code / 秒 / 输出目录 / 日志 / max_gen_toks / 来源）：

```
aime25                     0  86  …/aime25                     …/aime25.log                     32768  preset
gpqa_diamond_cot_zeroshot  0  20  …/gpqa_diamond_cot_zeroshot  …/gpqa_diamond_cot_zeroshot.log  16384  preset
ifeval                     0  54  …/ifeval                     …/ifeval.log                     16384  preset
```

同目录的 `run_meta.json` 把同一件事记全（**key 只留前缀 6 位**，`per_task[]` 逐任务记 `max_gen_toks` 与来源）：

```json
"temperature": "1.0",
"reasoning_effort": "max",
"server_max_tokens_capability": 126000,
"max_gen_toks_override": null,
"max_gen_toks_policy": "cli > preset > task yaml（--smoke/--full 共用同一张表）",
"max_gen_toks_presets": {"ifeval": 16384, "aime25": 32768, "gpqa_diamond_cot_zeroshot": 16384},
"api_key": "«redacted» prefix=u2GZvh… len=48 (injected via OPENAI_API_KEY)",
"per_task": [{"task": "aime25", "duration_s": 86, "max_gen_toks": 32768,
              "max_gen_toks_source": "preset", "metrics": {"exact_match,none": 0.6667}}, …]
```

本轮 AIME 的 2/3 **不是截断**：三题 `content` 分别 404 / 1074 / 450 字符，全部正常收尾（`finish_reason=stop`）；
失分的 doc2 目标 `16`，模型先写 `\boxed{16}`，又在末尾补了一句
`(If a three-digit remainder is required: \(\boxed{016}\))`，`last_boxed_only_string()`
（`lm_eval/tasks/aime/utils.py`）取的是**最后一个** `\boxed{}` → 抽出 `016`。
所以判断「假低分」的顺序是：先看 `content` 是否为空（红线 1），再看抽到了哪个答案（红线 2）。

#### 三条红线（都是实测结论，不是调优建议）

**红线 1 · `max_gen_toks` / `max_tokens` 给小了 → 推理吃光预算 → `content=""` → 假 0。**
空串不是 `null`，`*_acc` 照常算成 0，结果表里和「答错」无法区分。实测（每格 3 题）：

| 任务 | 预算 | 现象 | 指标 |
| --- | --- | --- | --- |
| `ifeval` | 1280（任务 yaml 默认，`ifeval.yaml:10-13`） | `finish_reason=length`，completion 1280 全给推理，`content` 长度 0 | 四项 `*_acc` **0 / 0 / 0 / 0** |
| `ifeval` | 8192（CLI） | `content` 在 1029 字符处断句 | prompt 0 / inst 0.667 |
| `gpqa_diamond_cot_zeroshot` | 256（yaml 没写 → `model_args._max_gen_toks`，`api_models.py:173`） | 3/3 `content=""` | strict 0 / flexible 0 |
| `aime25` | 16384（CLI） | 第 2 题推理占满 16384，`content=""` | 0.667（3 题里 1 题空） |
| LiveCodeBench v6 | `max_tokens=2000`（上游默认） | 6 个样本里 1 个 `content=""`；同题直连实测 completion 5045（其中 reasoning 4892） | 不可复现（一次最多 2/3） |

所以 `scripts/run_eval.sh` 里的 per-task 预设表（`ifeval=16384` / `aime25=32768` / `gpqa_*_cot_zeroshot=16384`）
**不是调优，是可用性前提**；`--smoke` 与 `--full` 必须共用同一张表，否则冒烟分数没有预测价值。

**红线 2 · GPQA 只能跑 `gpqa_diamond_cot_zeroshot`，且报分必须取 `exact_match,flexible-extract`。**

- 端点 `/completions` 是 Responses-API 转发、**不返回 logprobs**，而 `local-chat-completions` 的
  `loglikelihood()` 直接 `NotImplementedError` → 任何 `multiple_choice` / loglikelihood 任务
  （`gpqa_diamond_zeroshot`、`mmlu*`、`arc_*`）必然 100% 失败；脚本开跑前会做纯配置级预检拦掉。
- `strict-match`（正则 `(?<=The answer is )(.*)(?=.)`）**恒为 0**：模型不输出 `The answer is ` 前缀，
  3/3 落到 `RegexFilter` 的 fallback `"[invalid]"` → 这是**抽取失败**，不是答错；
  同一批 `content` 用 `flexible-extract`（`multi_choice_regex` + `\([A-Z]\)`）抽，3/3 正确 → **1.0**。
- `exact_match,strict-match` 与 `exact_match,flexible-extract` 是 `filter_list` 展开出的
  **同一指标的两种过滤口径**（`evaluator_utils.py:203` 拼成 `f"{metric},{filter_key}"`），不是两个独立指标。

**红线 3 · `reasoning_effort` 在本网关上被静默接受，但几乎不改变 token 消耗；唯一有效旋钮是 `max_gen_toks`。**
同一 prompt、`max_tokens=1280`，`off`（不下发该字段）/ `low` / `max` 三种设置下 reasoning token 都是 1280
（全被推理吃满、`content=""`）——「关掉推理来省预算」在这里不成立，别把 `reasoning_effort` 当省钱开关。

#### 全量评测怎么跑

```bash
source scripts/env.sh                       # 项目内 HF/NLTK 路径（必须，见上文）
bash scripts/run_eval.sh --full             # 三项 lm-eval 全量（同一张预设表）
bash scripts/run_lcb.sh  --full --evaluate  # LCB v6：1055 题 × n=10 + 沙箱评测
```

**按本轮实测单题均耗时 × 题量 ÷ 并发外推（非实跑）**；并发 3，`temperature` / `reasoning_effort` 同冒烟：

| 基准 | 题量 | 实测吞吐（本轮 `--limit 3`） | 外推墙钟 | 外推输出 token |
| --- | --- | --- | --- | --- |
| `aime25` | 30 | 3 题 / 86 s | **≈14 min** | ≈1.7 万（30 × 551，此前直连实测均值；单题上限 32768） |
| `gpqa_diamond_cot_zeroshot` | 198 | 3 题 / 20 s | **≈22 min** | ≈21 万（198 × 1077，此前直连实测均值） |
| `ifeval` | 541 | 3 题 / 54 s | **≈2.7 h** | ≈240 万（541 × 4473，此前直连实测均值） |
| 三项小计 | 769 | — | **≈3.3 h** | ≈260 万 |
| LiveCodeBench v6 | 1055 × 10 = 10 550 次生成 | 3 次生成 / 28 s ≈ 9.3 s/次；3 次评测 / 3 s ≈ 1 s/次 | 生成 ≈27 h（`--concurrency 4` ≈6.8 h）+ 评测 ≈2.9 h（2 进程 ≈1.5 h） | ≈2 100 万（1 993 / 题，此前 n=1 实测均值，**下限**） |

推理模型方差极大（同一题 16384 会吃满、32768 只要 551 token），上表是**量级**而非承诺。
`--max-gen-toks` 是**上限**不是用量，正常题目 `finish_reason=stop` 就停；调小上限只在题目跑飞时省钱，
但会像上面 AIME 16384 那样把答案截断成空的假 0——预设表给的是「实测够用 + 留余量」的值，不建议再往下压。

---

## 第四项基准：LiveCodeBench v6（`scripts/run_lcb.sh`）

LCB 的分数来自它**自己的执行沙箱**（`lcb_runner/evaluation/testing_util.py`：子进程 +
`SIGALRM` + `reliability_guard`），自己实现等于换一把尺子，所以直接 vendor 上游
`lcb_runner`，只在两处「跑不动」的地方打最小 patch。

### 重建（vendored 代码不入库）

```bash
git clone --depth 1 https://github.com/LiveCodeBench/LiveCodeBench.git third_party/LiveCodeBench
git -C third_party/LiveCodeBench apply ../../patches/livecodebench-local-eval.patch   # 6 处 patch
# 依赖只多两个（不装 torch / vllm / transformers / anthropic）：
envs/venv-lmeval/bin/python -m pip install -r requirements-eval.txt
```

patch 基线：上游 `28fef95`（`--depth 1` 的 HEAD）；`patches/livecodebench-local-eval.patch`
在纯净 clone 上 `git apply --check` 通过。

### 6 处 patch（都在 `third_party/LiveCodeBench/` 内，标记为 `[few-env-eval patch: …]`）

| # | 文件:行 | 为什么 |
| --- | --- | --- |
| 1 | `lcb_runner/runner/parser.py:4-13,150` | 上游顶层 `import torch`（只给 vllm 取 GPU 数）→ 改为可选导入，缺 torch 时按 0 张卡 |
| 2 | `lcb_runner/prompts/test_output_prediction.py:3-15` | 顶层 `from anthropic import HUMAN_PROMPT, AI_PROMPT` 改为 `try/except`（`prompts/__init__.py` 无条件 import 它） |
| 3 | `lcb_runner/prompts/self_repair.py:3-12` | 同上 |
| 4 | `lcb_runner/benchmarks/code_generation.py:126-202,206-219` | **本地 jsonl 取数**：`LCB_LOCAL_DATA_DIR` 存在时直读 `test*.jsonl`（`datasets` 5.x 拒绝执行 dataset script），`LCB_LIMIT=N` 只取前 N 题；仍走原生 `CodeGenerationProblem(**p)`，下游零改动 |
| 5 | `lcb_runner/lm_styles.py:864-878` | 注册网关模型 `DeepSeek-V4.1-Flash-1017`（`model_repr=DEEPSEEK-V4.1-FLASH-1017`，`LMStyle.OpenAIChat`） |
| 6 | `lcb_runner/runner/oai_runner.py:48-67` | 从 `LCB_REASONING_EFFORT` 透传 `reasoning_effort`（上游只在 `OpenAIReason` 里带），并把 `content=None` 兜底成 `""` |

不需要 patch 的部分（实测）：`OpenAIRunner` 用 `OpenAI(api_key=os.getenv("OPENAI_KEY"))`，
base_url 靠 SDK 默认读 `OPENAI_BASE_URL`（实测拼出 `…/api/v1/chat/completions`）；
`lcb_runner/runner/__init__.py` 上游确实**不存在**（namespace package，`python -m` 正常）。

### 冒烟实测（前 3 题 × n=1）

结果已并入上面「冒烟实测记录」的四项汇总表（`pass@1 = 1.0`、3/3、34 s、`exit=0`）；补充细节：
`graded_list` 三道全 `True`（沙箱在 macOS arm64 上真实执行成功，metadata 里有 `execution time`），
三题是 `1873_A / 1873_B / 1873_D`（codeforces easy）。这里只留 LCB 独有的证据。

**`max_tokens` 的坑（与前三项同源，但有抖动）**：

| `--max_tokens` | 运行 | `content` 为空 | 有代码块 | `pass@1` |
| --- | --- | --- | --- | --- |
| `2000`（上游默认） | 2 次 × 3 题 | **1 / 6 样本**（`1873_D`） | 5 / 6 | 一次未评测（最多 2/3），一次 1.0 |
| `16384`（本脚本默认） | 2 次 × 3 题 | 0 / 6 | 6 / 6 | 1.0 / 1.0 |

注意 2000 不是「每次都挂」而是**随机挂**：同一题同一 prompt 直连实测
`completion_tokens` 292 / 643 / **5045**（其中 `reasoning_tokens` 169 / 480 / **4892**），
单题墙钟 3.5 / 4.8 / 28.5 s。`1873_D` 抽到长推理时会用到 5 千 token，2000 的预算下
`content` 必然是空串——所以 2000 的分数是**不可复现**的，必须抬预算。

### 全量口径

`--full` = 1055 题 × n=10，`temperature=0.2`，`top_p=0.95`（对齐榜单）；本地数据加载实测 **49.1 s**
（easy 322 / medium 383 / hard 350，2023-05-07 → 2025-04-06）。墙钟外推见上面「全量评测怎么跑」的表
（按本轮实测：3 次生成 28 s ≈ 9.3 s/次，3 次评测 3 s ≈ 1 s/次）。token 侧：输入 520 / 题、
输出 1 993 / 题（n=1 实测均值）→ 全量约 **550 万 / 2 100 万**（输出是**下限**：冒烟 3 题都是
easy，hard 单题可达 5 k）；评测 ≈1.1 s/次 × 10 550 ÷ 2 进程 ≈ **1.5–2 h**。

单题耗时方差极大（3.5 s vs 28.5 s），上表是**量级**而不是承诺；先跑 `--smoke --evaluate`
确认链路，再决定 `--concurrency`。

---

## 目录结构

```
scripts/
  env.sh            # source 用：HF_HOME / NLTK_DATA / HF_TOKEN / python 路径
  run_eval.sh       # 评测主入口（--smoke / --full / --dry-run，含 output_type 预检）
  run_lcb.sh        # LiveCodeBench v6 入口（--smoke / --full / --evaluate / --dry-run）
  write_run_meta.py     # run_eval.sh 的脱敏 run_meta.json 写入器
  write_lcb_run_meta.py # run_lcb.sh 的脱敏 run_meta.json 写入器
  prepare_data.py   # 幂等下载 + 生成 MANIFEST（支持 --offline；顺带装 NLTK 数据）
  verify_data.py    # 数据校验 + lm-eval 加载验证 + IFEval 打分依赖自检 + 断网复跑
configs/
  llm.env.example   # 端点配置模板（占位符，入库）
  llm.env           # 真实 api_key（不入库，.gitignore 已忽略）
requirements-eval.txt  # 评测依赖实测版本（lm_eval / datasets / openai / pebble …）
patches/
  livecodebench-local-eval.patch  # vendored lcb_runner 的 6 处 patch（入库存档）
third_party/        # 不入库：LiveCodeBench 的 vendored clone（按 README 重建）
data/               # 不入库
  hf-cache/         # HF_HOME（hub/ + datasets/）
  nltk_data/        # NLTK_DATA（tokenizers/punkt + punkt_tab，IFEval 打分用）
  raw/
    aime25/  gpqa/  ifeval/  livecodebench_v6/
  MANIFEST.md       # 入库
  MANIFEST.json     # 入库
docs/local-eval-guide.md
envs/venv-lmeval/   # python 3.10 + lm_eval 0.4.13 + datasets 5.2.0（不入库）
```

---

## 已验证的坑（排查用）

- **LiveCodeBench 的取数**：`livecodebench/code_generation_lite` 自带旧式 dataset loading
  script（`code_generation_lite.py`），`datasets` 5.x 已不再支持执行它。因此本仓库不通过
  `load_dataset` 取 LCB，而是按该脚本里 `ALLOWED_FILES` 的映射直接读 raw `test*.jsonl`
  （`prepare_data.py` 用 `ast` 解析源码得到「版本 → 文件」映射，没有写死文件名；
  `lcb_runner` 侧则由 `[few-env-eval patch: local-jsonl-loader]` 走同一套映射）。
- **`lcb_runner` 的 import 链有三个硬阻塞**（都实测过）：`runner/parser.py` 顶层 `import torch`、
  `prompts/test_output_prediction.py` 与 `prompts/self_repair.py` 顶层 `from anthropic import …`、
  `utils/multiprocess.py` 顶层 `from pebble import …`。前两者用「可选导入」patch 干掉
  （本仓库不装 torch/anthropic），`pebble` 是纯 Python 小包，直接装。
  其余 runner（openai/claude/cohere/mistralai/google/together/vllm）的 SDK import 上游本来就
  包在 `try/except` 里，不会拉重依赖。
- **`oai_runner` 的 client 是类属性**：`OpenAI(api_key=os.getenv("OPENAI_KEY"))` 在 **import 时**
  求值，所以 `OPENAI_KEY` / `OPENAI_BASE_URL` 必须在启动进程前就在环境里（`run_lcb.sh` 已导出）。
- **LCB 产物文件名带 `Scenario.` 前缀**：`utils/path_utils.py` 用
  `f"output/{model_repr}/{scenario}_{n}_{temperature}.json"`，而 `scenario` 是枚举，
  Python 3.10 下 `f"{Scenario.codegeneration}"` == `"Scenario.codegeneration"`。
  所以实际文件是 `Scenario.codegeneration_1_1.0.json`（不是 `codegeneration_1_1.0.json`）。
- **LCB 的 `_eval.json` 是三元组**：落盘的是 `[metrics, results, final_metadata]`，
  `pass@1` 在 `[0]` 里；读的时候别直接 `.get()`。
- **GPQA 的 repo id 大小写**：lm-eval 内置 yaml 写的是 `Idavidrein/gpqa`（首字母大写）。
  预热 datasets 缓存时沿用同一写法，否则断网加载时缓存目录名对不上。
- **ifeval 任务的两个隐式依赖**：lm-eval 0.4.13 的 `ifeval` 在 import 阶段就需要
  `langdetect` 与 `immutabledict`（本仓库 venv 已安装，分别约 1 MB / 10 KB 的纯 Python 包）。
  缺任一个，`tasks.get_task_dict(["ifeval"])` 会直接 `ModuleNotFoundError`。
- **nltk `punkt` / `punkt_tab`**：ifeval 的 `instructions_util` 在 **import 阶段**就
  `nltk.data.find("tokenizers/punkt_tab")`，找不到会 `nltk.download()`（受限网络下打印
  `[nltk_data] ... SSRF attempt`，而且失败后仍会打印一句 `Downloaded punkt_tab`——别被误导）。
  现已由 `prepare_data.py` 预置到 `data/nltk_data/`（curl 官方 zip + 本地解压），
  `scripts/env.sh` 用 `NLTK_DATA` 指过去。
  **坑**：官方 `punkt.zip` 里 `punkt/` 目录权限是 `0770`，nltk ≥ 3.10 的 `pathsec`
  会拒绝读「group/other 可写」的数据目录（`make it private to its owner (chmod go-w)`），
  表现成 `LookupError`，所以解压后必须 `chmod`（脚本已内置）。
- **AIME25 的 Dataset Viewer 不可用**：`datasets.load_dataset("math-ai/aime25")` 走的是
  raw 文件自动推断路径（实测可用，30 行）。
- **大文件**：LCB v6 六个 jsonl 合计约 4.2 GiB，`prepare_data.py` 会先比对 HF 元数据里的字节数，
  只下载缺失或被截断的文件；若某个大文件下载卡死，可用
  `curl -C -` 手动补齐后重跑（脚本按大小校验，不会重复下载）。

---

## 下一步

- **LiveCodeBench v6 已接通**（`scripts/run_lcb.sh`）：官方沙箱可用，3 题冒烟 `pass@1=1.0`；
  全量（1055 题 × n=10）尚未跑，耗时/成本外推见上文。
- **分数对照**：各基准的评分口径与历史分数见 `docs/local-eval-guide.md`。
- 评测命令统一走 `scripts/run_eval.sh`（见上面「冒烟 / 全量评测」），不要再手写
  `local-chat-completions --model_args ...`——容易漏 `--apply_chat_template`、
  也容易误用 `gpqa_diamond_zeroshot` 这种需要 logprobs 的任务。
  LiveCodeBench 则统一走 `scripts/run_lcb.sh`，不要手敲 `python -m lcb_runner.runner.main`：
  `--max_tokens` 漏了就退回上游默认 2000，会直接假 0。
