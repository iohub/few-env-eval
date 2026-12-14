# 本地评测指南：AIME25 / GPQA Diamond / LiveCodeBench v6 / IFEval

> **适用对象**：会用命令行、有本地 GPU、能把模型跑起来，但没系统用过评测框架的工程师。
> **目标**：从零开始，为「本地用 vLLM 或 llama.cpp 提供 OpenAI 兼容服务」的模型，跑出 AIME25、GPQA Diamond、LiveCodeBench v6、IFEval 四项可复现的分数。
> **服务端两种形态**：① vLLM `vllm serve`；② llama.cpp `llama-server`。两者都暴露 OpenAI 兼容的 `/v1/completions` 与 `/v1/chat/completions`，但**能力不等价**（见 3.4 与 4.3），这个差异会直接决定你能选哪些评测任务。
> **文档定位**：本文只陈述可查证的事实，所有数字、参数名、文件路径、指标名均标注出处（见「11. 参考来源」）。凡属工程经验推断、官方文档未承诺、或本文未实机验证的内容，一律显式标注 `> ⚠️ 未实测/待验证`，**不写成确定性结论**。
> **版本基准**：本文引用的行为以各项目官方仓库/文档的当前版本为准（lm-evaluation-harness 已含 `[2025/12]` 的 CLI 子命令重构；LiveCodeBench 以 `release_v6` 为准；llama.cpp 侧要求 **2024 年 12 月及以后**的 release）。版本会漂移，动手前请按「附录 B」先做连通性自检。

## 占位符约定

本文所有命令中的尖括号大写串都是占位符，请替换为你的实际值：

| 占位符 | 含义 | 示例 |
|---|---|---|
| `<MODEL_DIR>` | 本地模型权重目录（HF 格式）或 GGUF 文件路径 | `/models/Qwen3-32B`、`/models/qwen3-32b-q4_k_m.gguf` |
| `<SERVED_NAME>` | 服务端对外声明的模型名，harness 的 `model=` 必须与它一致 | `qwen3-32b-local` |
| `<PORT>` | 服务端口 | `8000`（vLLM）、`9931`（llama.cpp） |
| `<API_KEY>` | 你给服务端设的 key；没设就用占位串 `EMPTY` | `sk-local-1234` |
| `<HF_TOKEN>` | Hugging Face 访问令牌，仅 gated 数据集需要 | `hf_xxxxxxxx` |
| `<CONCURRENCY>` | 并发请求数，需按服务端承载能力自行压测 | `8` |
| `<OUT_DIR>` | 结果落盘目录 | `./results` |
| `<NPROC>` | 评测子进程数（LiveCodeBench 用） | `12` |

> 说明：`<API_KEY>` 只是"服务端要求什么就填什么"。OpenAI 兼容客户端通常不允许空 api_key，所以服务端没开鉴权时习惯上填一个任意非空串。

---

## 0. 速查表

本节把四项评测的关键属性压到一张表里，供你开工前 30 秒扫一眼、决定先跑哪个。

### 0.1 四项评测属性总览

| 基准 | 题量 | 任务形式 | 核心指标 | harness 与任务名 | 数据源与许可 | 是否需 HF token |
|---|---|---|---|---|---|---|
| AIME 2025 | 30（AIME I 15 + AIME II 15），答案 0–999 整数 | 纯生成（数学） | `exact_match` | lm-evaluation-harness / `aime25` | `math-ai/aime25`，`apache-2.0` | 否 |
| GPQA Diamond | 198（GPQA main set 448 的子集），4 选 1 | 多选题（zeroshot）或生成（cot 变体） | `acc` / `acc_norm`；cot 变体为 `exact_match` | lm-evaluation-harness / `gpqa_diamond_zeroshot`、`gpqa_diamond_cot_zeroshot` 等 | HF `idavidrein/gpqa`（**gated**，cc-by-4.0）；官方 GitHub 代码 MIT | **是** |
| IFEval | 541 prompts，25 类可验证指令 | 纯生成（指令遵循） | `prompt_level_strict_acc` / `inst_level_strict_acc` / `prompt_level_loose_acc` / `inst_level_loose_acc` | lm-evaluation-harness / `ifeval` | `google/IFEval`（lm-eval 用 `test_split: train`） | 否（未标注 gated；⚠️ 未实测/待验证） |
| LiveCodeBench v6 | 整体 1055 题（release_v6，2023-05 ~ 2025-04）；榜单窗口 454 题 | 代码生成 + 执行单测 | `pass@1` / `pass@5`（另打印 Easy/Medium/Hard 分桶 `Pass@1`） | **官方 `lcb_runner`**（不走 lm-eval） | 由 `--release_version release_v6` 指定的版本包；许可未在本次取证中确认（⚠️ 未实测/待验证） | 视 `--release_version` 拉取方式而定（⚠️ 未实测/待验证） |

补充几条这张表装不下的关键数字：

- AIME 2025 数据集 `math-ai/aime25` 的 `test` split 实测 **30 行**，答案 `min=16`、`max=907`，全部落在 0–999 内。
- GPQA 论文口径：main set **448** 题、Diamond **198** 题；4 选项 → 随机基线 **25%**。
- IFEval 的 `max_gen_toks` 是 **1280**，不设 few-shot（`num_fewshot: 0`，且 yaml **未定义 `fewshot_split`**）。
- LiveCodeBench v6 难度分布：easy **322** / medium **383** / hard **350**（合计 1055）；榜单口径 `n=10`、`temperature=0.2`。

### 0.2 两条执行路径对照

四项评测分属两个框架，**不能混用一套命令**：

| 维度 | 路径一：lm-evaluation-harness | 路径二：LiveCodeBench 官方 `lcb_runner` |
|---|---|---|
| 覆盖基准 | AIME25、GPQA Diamond、IFEval | LiveCodeBench v6 |
| 接入方式 | `--model local-completions` / `local-chat-completions` / `gguf` + `--model_args base_url=...` | 无 endpoint 参数；靠 `OPENAI_KEY` 环境变量 + 自定义 `lm_styles.py` 条目（或官方离线 vLLM 兜底） |
| 输出形态 | 终端表格 + `--output_path` 指定的 JSON | `output/<model_repr>/...json` 与 `..._eval.json`、`..._eval_all.json` |
| 核心 CLI | `lm_eval --model ... --tasks ...` 或新版 `lm-eval run --model ...` | `python -m lcb_runner.runner.main --model ... --scenario codegeneration` |
| 典型陷阱 | chat 端点不支持 loglikelihood，任务选择受约束 | `--model` 必须是 `lm_styles.py` 里的精确键，否则 `KeyError` |

---

## 1. 评测架构总览

本节先用一张图说清「本地权重 → 服务 → harness → 结果文件」的数据流，再解释两个最容易踩空的结构性问题：为什么 LiveCodeBench 不能用 lm-eval，以及为什么 chat 端点的能力缺陷会反过来限制你选哪个任务。

### 1.1 数据流全景

```mermaid
flowchart LR
    A["本地模型权重<br/>HF safetensors / GGUF"] --> B1["vLLM<br/>vllm serve<br/>默认 :8000"]
    A --> B2["llama.cpp<br/>llama-server<br/>默认 :9931"]
    B1 --> C["OpenAI 兼容 HTTP 层<br/>POST /v1/completions<br/>POST /v1/chat/completions<br/>POST /tokenize"]
    B2 --> C
    C --> D1["lm-evaluation-harness<br/>local-completions<br/>local-chat-completions<br/>gguf"]
    C --> D2["LiveCodeBench lcb_runner<br/>oai_runner（只读 OPENAI_KEY）"]
    D1 --> E1["AIME25 exact_match"]
    D1 --> E2["GPQA Diamond acc / acc_norm / exact_match"]
    D1 --> E3["IFEval 四项 strict/loose 指标"]
    D2 --> E4["output/&lt;model_repr&gt;/codegeneration_10_0.2_eval.json<br/>pass@1 / pass@5"]
```

读这张图要抓住三个要点：

1. **服务层是唯一耦合点**。四个基准共用同一个本地服务，因此"服务端能力"是全局约束，不是某个基准的局部约束。
2. **两个 harness 对服务的要求不同**。lm-eval 在 `local-completions` 下需要 **logprobs**（用于 `loglikelihood` / `multiple_choice` 类任务）；`lcb_runner` 只要 chat 补全文本，不读 logprobs。
3. **结果是文件，不是终端打印**。终端的分数只是展示，可复现性靠落盘的 JSON。务必保留原始产物（见第 9 章）。

### 1.2 为什么 LiveCodeBench 不能走 lm-evaluation-harness

这不是"能不能硬写个自定义任务"的问题，而是三条硬结构差异：

- **评测逻辑在 `lcb_runner` 里**。LiveCodeBench 的分数由 `lcb_runner/evaluation/compute_scores.py` 配合 `pass_k_utils.compute_metrics_from_results` 产出，指标是 `pass@1` / `pass@5`（`k_list` 默认 `[1,5]`），并且**按难度分桶**（`difficulty` 字段取 `easy`/`medium`/`hard`）在打印阶段过滤。lm-eval 的 `metric:` 体系里没有这套东西，替换等于重写。
- **题目集合按时间窗口动态裁剪**。`release_v6` 覆盖 2023-05 ~ 2025-04 共 1055 题，但榜单口径是 2024-08-01 ~ 2025-05-01 的 454 题；同一批生成结果可以用 `--start_date` / `--end_date` 重算不同窗口的分数。这种"生成一次、多窗口重算"的能力在 lm-eval 里没有对应机制。
- **评测需要真跑代码**。`--not_fast` 的 help 原文是 "whether to use full set of tests (slower and more memory intensive evaluation)"，`--timeout` 默认 6 秒，`--num_process_evaluate` 默认 12 —— 这是一个带沙箱执行语义的评测器，不是字符串匹配。

结论：AIME25 / GPQA Diamond / IFEval 走 lm-eval，LiveCodeBench v6 走官方 `lcb_runner`。两条路径各自安装、各自记录版本。

### 1.3 chat 端点 vs completions 端点：能力差异如何反向约束任务选择

这是本文最重要的一条设计约束。三条源码级事实（`lm_eval/models/openai_completions.py`）：

- 第 250–253 行：`raise NotImplementedError("Loglikelihood is not supported for chat completions. Consider using the completions API instead.")`
- 第 173–177 行：`if self._batch_size > 1: ... "Chat completions does not support batching. Defaulting to batch size 1."`
- 第 209 行：`"stop": stop[:4]` —— stop 序列最多 4 个

再叠加 `docs/API_guide.md` 第 32–33 行的原文：*"Currently loglikelihood and MCQ based tasks (such as MMLU) are only supported for completion endpoints. Not for chat-completion ... Completion APIs which support instruct tuned models can be evaluated with the `--apply_chat_template` option"*。

所以决策链是：

```
你的服务端是否稳定返回 logprobs（且格式是旧版 token_logprobs）？
├─ 是 → 可以用 local-completions，能跑 multiple_choice / loglikelihood 任务
│         → GPQA 可选 gpqa_diamond_zeroshot（acc/acc_norm）
└─ 否 → 只能用 local-chat-completions（或输出受限），
          → 所有任务必须是 generate_until
          → GPQA 必须换成 gpqa_diamond_cot_zeroshot
```

llama.cpp 新版返回的是 `logprobs.content` 新格式，而 lm-eval `local-completions` 的 `parse_logprobs` 读的是旧格式 `choice["logprobs"]["token_logprobs"]`（源码第 115–117 行）——因此**在 llama-server 上用 `local-completions` 跑 MCQ/loglikelihood 任务存在格式不匹配风险**（源码推断，未实测）。llama.cpp 的官方对齐路径是 lm-eval 的 `--model gguf`（详见 3.4、4.1）。

> ⚠️ 未实测/待验证：上文"格式不匹配会导致报错还是静默算错"未在实机确认。保守做法是把这两条路径都当成"必须先冒烟测试"的路径，见 4.6。

---

## 2. 环境准备

本节解决"动手前环境要装什么、权限要开什么、硬盘要留多少"。装错 harness 的 extras、忘了同意 gated 数据集条款，是新手最常卡住的两件事。

### 2.1 依赖与版本要求

四项评测需要两套独立的 Python 环境（可以共用一个 venv，但请把版本记下来，见 9.1）。

**A. lm-evaluation-harness（覆盖 AIME25 / GPQA Diamond / IFEval）**

只装基础包是不够的 —— OpenAI 兼容后端属于可选 extras。README 原文：

> To use API-based models, first install: `pip install "lm_eval[api]"`

```bash
# 建议独立虚拟环境
python -m venv .venv-lmeval
source .venv-lmeval/bin/activate

# 装带 API 依赖的 lm-eval
pip install "lm_eval[api]"

# 记录版本，进结果表
python -c "import lm_eval; print(lm_eval.__version__)"
lm_eval --help | head -20
```

> ⚠️ 未实测/待验证：`pip install "lm_eval[api]"` 能否正确解析到你需要的所有传输层依赖，取决于 PyPI 上该 extras 的定义是否随版本变更；如遇 import 报错，请以 README 的 Installation 小节当前文本为准，不要照抄本文。

**B. LiveCodeBench `lcb_runner`（覆盖 LiveCodeBench v6）**

```bash
git clone https://github.com/LiveCodeBench/LiveCodeBench.git
cd LiveCodeBench
```

> ⚠️ 未实测/待验证：本次取证只确认了 `python -m lcb_runner.runner.main` 这类**模块内运行**的调用方式（因此必须让仓库根目录在 `sys.path` 上），**未采集官方 Installation 小节的安装命令原文**。请以仓库 README 的 Installation 小节为准（常见形态是在仓库根目录做可编辑安装，但本文不将其写成结论）。

**C. 推理服务端**

| 组件 | 版本要求 | 依据 |
|---|---|---|
| vLLM | 需支持 OpenAI 兼容 `/v1/completions`、`/v1/chat/completions`、`/tokenize`、`/tokenizer_info` | vLLM 官方 serving 文档的端点清单 |
| llama.cpp | **2024 年 12 月及以后**的 release | lm-eval README 对 `gguf` backend 的原文要求（见 4.1） |

llama.cpp 的版本要求不是"建议"，是硬性的：lm-eval README 原文说该 backend "Requires a llama.cpp release from December 2024 or newer, which returns logprobs in the modern OpenAI format (`logprobs.content`, see llama.cpp#10783). The deprecated legacy format (`token_logprobs`) is not supported."

### 2.2 HF_TOKEN 与 gated 数据集（GPQA）

GPQA 是四个基准里**唯一必须先在网页上人工同意条款**的。HF 上 `idavidrein/gpqa` 为 **gated**：

1. 浏览器登录 Hugging Face，打开 `https://huggingface.co/datasets/idavidrein/gpqa`，同意条款。
2. 生成 access token（read 权限即可），导出到环境变量：

```bash
export HF_TOKEN=<HF_TOKEN>
echo "$HF_TOKEN" | head -c 4    # 只要能看到前 4 位非空即可，别把 token 打到日志里
```

3. 装好 harness 后先单独验证权限，再跑评测：

```bash
python - <<'PY'
import os
from huggingface_hub import whoami
print("token present:", bool(os.environ.get("HF_TOKEN")))
print(whoami(token=os.environ["HF_TOKEN"])["name"])
PY
```

> ⚠️ 未实测/待验证：`huggingface_hub` 的 CLI 登录命令（`huggingface-cli login` / `hf auth login`）在各版本间改过名，本文不写成确定命令；用环境变量 `HF_TOKEN` 是最稳的方式。

另一个权限坑在 AIME：`math-ai/aime25` **不需要 token，但它的 Dataset Viewer 不可用**，datasets-server 返回的报错原文是：

```json
{"error": "The parquet files could not be uploaded: the owner of the dataset has no storage left on the Hub."}
```

→ 结果就是：网页上点"Viewer"看不到表格，`datasets.load_dataset(...)` 也可能因此走不通。**只能读 raw 文件**，例如：

```bash
curl -L -o aime25_test.jsonl \
  https://huggingface.co/datasets/math-ai/aime25/resolve/main/test.jsonl
wc -l aime25_test.jsonl      # 应为 30
```

### 2.3 磁盘与显存粗估思路

这里不给"某模型要多少 GB"的具体数字（那会随模型、量化、上下文长度剧烈变化，且无法从官方文档唯一确定）。给可复算的思路和因子：

**显存（推理服务端）**

```
所需显存 ≈ 权重显存 + KV cache + 激活/框架开销
权重显存  ≈ 参数量 × 每参数字节数        # 每参数字节数取决于精度/量化位宽
KV cache ≈ 层数 × 2(K,V) × 头数 × head_dim × 上下文长度 × 并发序列数 × 每元素字节数
框架开销  ≈ 权重显存 × 系数               # 系数按实测调 gpu-memory-utilization
```

vLLM 上控制这个式子的旋钮是 `--max-model-len`（"Model context length (prompt and output)"）和 `--gpu-memory-utilization`（"The fraction of GPU memory to be used for the model executor, which can range from 0 to 1"）。注意后者的官方说明还有一个细节：*"If unspecified, 1.0 with the extensible KV cache (sized from measured memory) and 0.92 otherwise"* —— 也就是说**不显式指定时，默认值不是恒定的 0.92**，取决于是否启用了 extensible KV cache。

> ⚠️ 未实测/待验证：上文每参数字节数、框架开销系数的具体取值属工程经验范畴，不在本次取证范围内；请以你的实际 `nvidia-smi` 观测值为准。

**KV cache 的一条硬约束**来自任务侧：AIME25 任务的 `max_gen_toks` 是 **32768**，所以 `--max-model-len` 必须覆盖「prompt 长度 + 32768」，否则生成被截断、分数虚低（见 5.5）。

**磁盘**

```
磁盘 ≈ 权重文件 + 数据集 + 生成产物
```

其中生成产物容易被低估的部分是 LiveCodeBench：`--n 10` 表示每题生成 10 个样本，1055 题 × 10 份代码 + `_eval_all.json`（逐样本的 graded_list），总量与样本长度成正比。

> ⚠️ 未实测/待验证：LCB 产物实际体积取决于 `--max_tokens`（默认 2000）与模型输出习惯，本文不预估具体 GB 数。

---

## 3. 启动本地推理服务

本节解决"怎么把模型变成一个 harness 能连的 OpenAI 兼容服务"。两条命令都给完整形态，并逐个参数解释为什么这么设。

### 3.1 vLLM 方案

vLLM 官方 quickstart 原文：*"By default, it starts the server at `http://localhost:8000`. You can specify the address with `--host` and `--port` arguments."*

**完整命令**

```bash
vllm serve <MODEL_DIR> \
  --served-model-name <SERVED_NAME> \
  --host 0.0.0.0 \
  --port <PORT> \
  --api-key <API_KEY> \
  --max-model-len 40960 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.92 \
  --max-num-seqs 8
```

**逐参数解释**

| 参数 | 取值来源/理由 |
|---|---|
| `--served-model-name <SERVED_NAME>` | 官方原文：*"The model name(s) used in the API. ... If not specified, the model name will be the same as the `--model` argument."* 显式设置它，才能让 harness 的 `model=<SERVED_NAME>` 与 `curl /v1/models` 返回的一模一样。**这一项是后面所有 `model=` 参数的唯一真相来源。** |
| `--host 0.0.0.0` | 只给"Host name."，**官方 CLI 参考未标注默认值**。填 `0.0.0.0` 是为了让同机容器/其他进程也能连；纯本机评测用 `127.0.0.1` 更安全。 |
| `--port <PORT>` | 默认 **8000**。 |
| `--api-key <API_KEY>` | 官方原文：*"If provided, the server will require one of these keys to be presented in the header."* 也可用环境变量 `VLLM_API_KEY` 注入。**注意官方警告**：该 key *"only authenticates endpoints under the /v1, /v2, /inference, and /cohere path prefixes. Other endpoints on the same server, including /invocations ... remain unauthenticated."* → 别把服务直接暴露到公网。 |
| `--max-model-len 40960` | 这里 40960 只是"够跑 AIME25 的 prompt + 32768 生成"的一个示例值，**不是官方推荐值**。官方语义：*"Model context length (prompt and output). If unspecified, will be automatically derived from the model config."* 并支持 `1k→1000`、`1K→1024`、`25.6k→25600`、`-1/auto` 等写法。 |
| `--tensor-parallel-size 1` | 默认 **1**；多卡才需要改（可用短别名 `-tp`）。 |
| `--gpu-memory-utilization 0.92` | 取值 0–1。显式写出来是为了让"为什么这次没 OOM"可复现；不写则走官方默认逻辑（见 2.3 的说明）。 |
| `--max-num-seqs 8` | 官方对该参数的说明是 *"Maximum number of sequences to be processed in a single iteration. The default value here is mainly for convenience when testing. In real usage, this should be set in EngineArgs.create_engine_config."* → 它**没有在文档里给出数值默认值**，且官方明确说"真实场景应在 engine config 里设"。这里设成一个较小值，是为了和 harness 侧 `num_concurrent` 对齐（见 4.2）。 |

**启动后你会得到的地址**

- OpenAI `base_url`：`http://127.0.0.1:<PORT>/v1`
- completions 全路径：`http://127.0.0.1:<PORT>/v1/completions`
- chat 全路径：`http://127.0.0.1:<PORT>/v1/chat/completions`

### 3.2 llama.cpp 方案

**先纠正一个几乎所有博客都写错的点：`llama-server` 的默认端口是 9931，不是 8080。**

llama.cpp README 原文：*"The above command will start a server that by default listens on `127.0.0.1:9931`."*，参数表 `--port PORT` 写的是 *"port to listen (default: 9931)"*。8080 **只出现在 Docker 示例里**（那里显式传了 `--port 8080`）：

```bash
docker run -p 8080:8080 -v /path/to/models:/models ghcr.io/ggml-org/llama.cpp:server \
  -m models/7B/ggml-model.gguf -c 512 --host 0.0.0.0 --port 8080
```

**官方最小示例（逐字）**

```bash
./llama-server -m models/7B/ggml-model.gguf -c 2048
```

**评测用完整命令**

```bash
./llama-server \
  -m <MODEL_DIR> \
  -c 40960 \
  -ngl all \
  --host 127.0.0.1 \
  --port <PORT> \
  -a <SERVED_NAME> \
  -np 1 \
  --jinja
```

**逐参数解释**

| 参数 | 原文/默认值 |
|---|---|
| `-m, --model FNAME` | "model path to load"（这里是 GGUF 文件路径） |
| `-c, --ctx-size N` | "size of the prompt context (default: 0, 0 = loaded from model)"。0 表示从模型元数据取；评测 AIME25 时务必显式给够（≥ prompt + 32768）。 |
| `-ngl, --gpu-layers, --n-gpu-layers N` | "max. number of layers to store in VRAM, either an exact number, 'auto', or 'all' (default: auto)" |
| `--host HOST` | 默认 `127.0.0.1` |
| `--port PORT` | 默认 `9931` |
| `-a, --alias STRING` | "set model name aliases, comma-separated (to be used by API)" —— **这是 llama.cpp 侧对齐模型名的唯一手段**，等价于 vLLM 的 `--served-model-name` |
| `-np, --parallel N` | "number of server slots (default: -1, -1 = auto)"。设为 `1` 是为了让并发行为确定、便于对齐 harness 的 `num_concurrent` |
| `--jinja` | "whether to use jinja template engine for chat (default: enabled)" —— **当前 master 默认已启用**，所以这一行只是显式确认；要关掉才用 `--no-jinja`。 |

> 关于 `--jinja` 的历史差异：新版默认启用，意味着 README 不再把它当必需开关。**旧版本（默认 disabled）从哪个版本切换过来的，本次未考证**（⚠️ 未实测/待验证）。如果你用的是老 release，请显式加 `--jinja`，否则 chat 模板可能不生效。

**端点差异（重要）**

llama.cpp 提供 `POST /v1/completions`、`POST /v1/chat/completions`、`POST /tokenize`，另有一个**非** OpenAI 原生的 `/completion`（注意不是 `/v1/completion`）。**没有 `/tokenizer_info`** —— 这直接决定 lm-eval 的 tokenizer 探测会回退到本地 huggingface（见 4.4）。

### 3.3 服务连通性自检

跑评测前必须做这四步检查，任何一步失败都先修服务，别去调 harness。

**① 服务活着、模型名是什么**

```bash
curl -s http://127.0.0.1:<PORT>/v1/models \
  | python -c 'import sys,json;d=json.load(sys.stdin);[print(m["id"]) for m in d["data"]]'
```

输出的第一行就是你能填进 `model=` 的**唯一合法值**（vLLM 对应 `--served-model-name`，llama.cpp 对应 `-a/--alias`）。

**② chat 端点通不通（LLM 真的能说话）**

```bash
curl -s http://127.0.0.1:<PORT>/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <API_KEY>" \
  -d '{"model":"<SERVED_NAME>","messages":[{"role":"user","content":"Say OK"}],"max_tokens":8}' \
  | python -m json.tool
```

**③ completions 端点与 logprobs 的返回格式（决定你能跑哪类任务）**

```bash
curl -s http://127.0.0.1:<PORT>/v1/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <API_KEY>" \
  -d '{"model":"<SERVED_NAME>","prompt":"hello","max_tokens":8,"logprobs":1}' \
  | grep -o 'token_logprobs\|logprobs\.content' | sort -u
```

- 只输出 `token_logprobs` → **旧格式**，`local-completions` 的 `parse_logprobs` 能读。
- 只输出 `logprobs.content` → **新格式**（llama.cpp 2024-12 之后即此格式），`local-completions` 的 loglikelihood 类任务有风险；llama.cpp 请改用 lm-eval 的 `--model gguf`。
- 两者都没有 → 服务端没返回 logprobs，**所有 MCQ/loglikelihood 任务都不可用**，只能跑 `generate_until`。

**④ tokenizer 相关端点**

```bash
# /tokenize 是 vLLM 与 llama.cpp 都有
curl -s http://127.0.0.1:<PORT>/tokenize \
  -H "Content-Type: application/json" \
  -d '{"prompt":"test","add_special_tokens":false}' | head -c 300; echo

# /tokenizer_info 只有 vLLM 有（llama.cpp 无此端点，返回 404 属正常）
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:<PORT>/tokenizer_info
```

这两步的**探测意义**来自 lm-eval 的 `lm_eval/utils.py` 第 849–912 行 `check_remote_tokenizer_support`：它返回 True 需要**同时**满足两个条件 —— GET `{server}/tokenizer_info` 返回 dict 且含 `eos_token`，以及 POST `/tokenize`（payload `{"prompt":"test","add_special_tokens":false}`）返回体里 `tokens` 是 list。

→ 在 vLLM 上探测通常成立；在 llama.cpp 上**必然失败**（无 `/tokenizer_info`），于是 tokenizer 回退到本地 huggingface 实现，你需要在 `--model_args` 里给 `tokenizer=<本地 tokenizer 路径>`。

### 3.4 vLLM 与 llama.cpp 能力差异对照

这张表是"同一个 harness 命令在两个服务上表现不同"的根因说明。

| 维度 | vLLM | llama.cpp (`llama-server`) |
|---|---|---|
| 默认监听 | `http://localhost:8000`（`--host` 语义 "Host name."，默认值文档未标注） | `127.0.0.1:9931`（`--port` 默认 9931） |
| OpenAI 兼容 completions | `POST /v1/completions` | `POST /v1/completions` |
| OpenAI 兼容 chat | `POST /v1/chat/completions` | `POST /v1/chat/completions` |
| `/tokenize` | 有 | 有 |
| `/tokenizer_info` | 有（"Get comprehensive tokenizer information including chat templates and configuration"） | **无**（文档全文 0 命中）→ lm-eval remote tokenizer 探测失败，回退 huggingface |
| logprobs 格式 | 与 lm-eval `local-completions` 的 `token_logprobs` 读取路径兼容性以实测为准 | **新格式 `logprobs.content`**（2024-12 起）→ 与 `local-completions` 的旧格式解析不匹配 |
| 连续批处理 | 支持；harness 侧对应 `--batch_size auto` 的建议（"For fastest performance, we recommend using `--batch_size auto` for vLLM whenever possible, to leverage its continuous batching functionality!"） | `-cb, --cont-batching` **default: enabled** |
| chat template | 由服务端按模型 config 处理 | `--jinja` 控制是否用 jinja 模板引擎（当前默认 enabled） |
| 模型名对齐手段 | `--served-model-name` | `-a, --alias` |
| lm-eval 官方对齐 backend | `local-completions` / `local-chat-completions` | **`gguf`**（README 明说它"evaluates models hosted by a llama.cpp server (`llama-server`) through its OpenAI-compatible `/v1/completions` endpoint"） |

---

## 4. lm-evaluation-harness 接入层

本节解决"harness 怎么连本地服务、参数怎么填、什么时候会静默降级"。这一层是所有三个 lm-eval 基准的公共前置，看懂这 6 小节，后面每个基准只需换 `--tasks`。

### 4.1 三种 model backend 的选择决策树

lm-eval 连本地服务有三条路，选错会直接导致任务跑不了或分数可疑：

```
你的服务端是 llama.cpp（llama-server）吗？
├─ 是 → 用 --model gguf
│       （官方为 llama.cpp 对齐实现，要求 2024-12+ release，读 logprobs.content 新格式）
└─ 否（vLLM 或其它 OpenAI 兼容服务）
        ↓
        你需要跑 multiple_choice / loglikelihood 类任务吗？
        ├─ 需要 → --model local-completions
        │          base_url 必须写到 /v1/completions
        │          且服务端必须返回旧格式 token_logprobs
        └─ 不需要（纯 generate_until）→ --model local-chat-completions
                  base_url 写到 /v1/chat/completions
                  配合 --apply_chat_template
```

三条 backend 的官方定位（README 表格第 635 行）：`local-completions` / `local-chat-completions` 都是 *"Support for OpenAI API-compatible servers"*，支持 `output_type`：**generate_until, loglikelihood, loglikelihood_rolling**。注意这是"支持的能力上限"，`local-chat-completions` 实际被源码限制（见 4.3）。

关于 `gguf` backend 的 README 原文（第 182–190 行）：

> The `gguf` model type evaluates models hosted by a llama.cpp server (`llama-server`) through its OpenAI-compatible `/v1/completions` endpoint

示例（**注意这个示例里的 8080 是 README 原文，而 llama-server 默认端口是 9931，实际使用请替换**）：

```bash
lm_eval --model gguf --model_args base_url=http://127.0.0.1:8080 --tasks hellaswag
```

> 陷阱：`gguf` backend 的 `base_url` 写法与 `local-completions` **不同** —— 后者的 `base_url` 必须写到 `/v1/completions`（README 第 605–609 行模板），前者在示例里只写到 host:port。混用会 404。

### 4.2 model_args 参数逐条说明表

以下语义全部来自 `docs/API_guide.md` 原文（`--model_args` 是逗号分隔的 `k=v`）：

| 参数 | 官方说明原文 | 实战取值建议 |
|---|---|---|
| `base_url` | "The base URL for the API endpoint." | `local-completions` → `http://127.0.0.1:<PORT>/v1/completions`；`local-chat-completions` → `http://127.0.0.1:<PORT>/v1/chat/completions` |
| `model` | （不在此表，但必填）服务端声明的模型名 | 必须等于 `/v1/models` 返回的 id 或 `--served-model-name` / `-a` 的设置值 |
| `tokenizer` | "If not provided, it defaults to using the same tokenizer name as the model." | llama.cpp 场景**必须显式给**（因为 `/tokenizer_info` 不存在，回退 huggingface 时需要能加载的 tokenizer 路径） |
| `num_concurrent` | "Number of concurrent requests to make to the API. … Default is 1" | 与 vLLM 的 `--max-num-seqs` 对齐；无官方推荐值，需自压测 |
| `timeout` | "Default is 30." | 长生成任务（AIME25 生成 32768）务必调大 |
| `tokenized_requests` | "Determines whether the input is pre-tokenized. Defaults to `True` … If `False` prompts are decoded back to text before being sent to the API. … Ignored for chat formatted inputs" | README 模板里写的是 `False`；照抄即可 |
| `tokenizer_backend` | "Required for loglikelihood-based or MCQ tasks. … Options are \"tiktoken\", \"huggingface\", or None. Default is \"huggingface\"." | vLLM 可试 `remote`（满足探测条件时）；llama.cpp 只能 `huggingface` |
| `max_length` | "Maximum length of input + output. Default is 2048." | AIME25 需要远超 2048（`max_gen_toks` 就是 32768） |
| `max_retries` | （与重试相关） | README 模板给 `3`；chat 端点易触发限流/超时，建议 ≥3 |
| `max_gen_toks` | "Default is 256 or set in task yaml" | 单题任务 yaml 通常已指定（AIME25=32768、IFEval=1280），不要盲目覆盖 |
| `batch_size` | "Can be an integer or \"auto\" (which defaults to 1 for API models). Default is 1." | 与 `num_concurrent` 区分：前者是 harness 内部批，后者是 HTTP 并发；chat 端点会被强制为 1（见 4.3） |

**README 第 605–609 行的原始模板（逐字）**：

```bash
lm_eval --model local-completions --tasks gsm8k \
  --model_args model=facebook/opt-125m,base_url=http://{yourip}:8000/v1/completions,num_concurrent=1,max_retries=3,tokenized_requests=False,batch_size=16
```

对照模板 → 你的本地命令，只需替换 `model=` 与 `base_url` 两处，其余保留即可跑通。**注意 `base_url` 必须写到 `/v1/completions`**，写成 `.../v1` 或 `.../v1/` 都会失败。

### 4.3 chat 端点三条硬限制及其后果

这三点会改变你的任务选择，不是"性能提示"而是"功能边界"：

| # | 源码位置 | 事实 | 后果 |
|---|---|---|---|
| 1 | `lm_eval/models/openai_completions.py:250-253` | `raise NotImplementedError("Loglikelihood is not supported for chat completions. Consider using the completions API instead.")` | 任何 `output_type: multiple_choice` 或 `loglikelihood` 任务在 chat 后端**直接报错**，不是降级 |
| 2 | 同文件 `:173-177` | `if self._batch_size > 1: ... "Chat completions does not support batching. Defaulting to batch size 1."` | 你设 `batch_size=16` 会被**静默**改成 1；吞吐全靠 `num_concurrent` |
| 3 | 同文件 `:209` | `"stop": stop[:4]` | 任务 yaml 里若定义了超过 4 个 stop 序列，**多余的被丢弃**，可能影响输出截断行为 |

`docs/API_guide.md` 第 32–33 行给了配套的官方解法：对 instruct 模型想用 completions 端点，就加 `--apply_chat_template`。

`--apply_chat_template` 的说明原文（`docs/interface.md` 第 81 行）："Apply chat template to prompts. Use without argument for default template, or specify template name."

→ 实践含义：**"chat 模型 + completions 端点 + `--apply_chat_template`"** 是兼顾 logprobs 与对话格式的推荐组合；反过来，"chat 端点"只能跑生成类任务。

### 4.4 tokenizer_backend 的 auto 行为与 remote 探测条件

这里有一处**必须知道的文档与源码不一致**：

- `docs/API_guide.md` 说 `tokenizer_backend` "Default is \"huggingface\"."
- 但源码 `lm_eval/models/openai_completions.py` 第 19–20 行显示，`local-completions` 的 `tokenizer_backend` 默认是 **`"auto"`**

> ⚠️ 未实测/待验证：`"auto"` 在具体版本里如何解析（是优先 remote 再回退 huggingface，还是别的顺序），本文未逐分支确认。**建议你在命令里显式写死 `tokenizer_backend=huggingface` 或 `tokenizer_backend=remote`**，避免随版本漂移。

`remote` 能不能用，取决于服务端是否满足 `lm_eval/utils.py:849-912` 的 `check_remote_tokenizer_support` 双条件：

1. `GET {server}/tokenizer_info` 返回 **dict** 且包含 `eos_token`
2. `POST /tokenize`（payload `{"prompt":"test","add_special_tokens":false}`）返回体的 `tokens` 是 **list**

vLLM 两个端点都有 → 有机会成功。llama.cpp 没有 `/tokenizer_info` → 必然回退。探测失败时 tokenizer 走本地 huggingface，此时 `tokenizer=` 指向的路径必须真实存在，否则报"tokenizer 找不到"（见附录 B）。

### 4.5 CLI 新旧语法（`lm_eval` vs `lm-eval run`）

README 有一条时间线说明：*"[2025/12] CLI refactored with subcommands (run, ls, validate)"*。因此当前同时存在两种写法：

| 形态 | 示例 | 说明 |
|---|---|---|
| 旧（脚本入口） | `lm_eval --model local-completions --tasks aime25 --model_args ...` | 本文大部分示例用这种，兼容性最广 |
| 新（子命令） | `lm-eval run --model local-chat-completions --model_args ... --tasks ifeval --apply_chat_template` | 官方 `docs/interface.md` 第 102–104 行就是这个形态 |
| 新（列任务） | `lm-eval ls` | 子命令 `ls` |
| 新（校验） | `lm-eval validate` | 子命令 `validate` |

`docs/interface.md` 第 102–104 行的原文示例：

```bash
lm-eval run --model local-chat-completions \
  --model_args model=Qwen/Qwen3-32B,base_url=http://localhost:8000/v1/chat/completions,think_end_token="</think>" \
  --tasks ifeval --apply_chat_template
```

注意这个示例里的 `think_end_token="</think>"`：它是给带思考段模型截断 reasoning 用的。**该参数的完整语义本文未展开**（⚠️ 未实测/待验证），若你的模型会输出 `think` 段，请回查 `docs/interface.md`。

> 实践建议：先 `lm_eval --help`，看你的安装版本是哪种入口 —— 有 `run` 子命令就说明是新版，两种写法都能用；否则只用旧写法。

### 4.6 最小可跑通示例（冒烟测试）

正式跑四个基准前，用 15 分钟内能跑完的小任务验证链路。选两个不同 `output_type` 的任务各跑一次，这样能同时验证"生成通路"和"logprobs 通路"。

**① 生成通路：`gsm8k`（`generate_until`）**

```bash
lm_eval --model local-chat-completions \
  --model_args model=<SERVED_NAME>,base_url=http://127.0.0.1:<PORT>/v1/chat/completions,num_concurrent=<CONCURRENCY>,max_retries=3,tokenized_requests=False \
  --tasks gsm8k \
  --apply_chat_template \
  --limit 20 \
  --output_path <OUT_DIR>/smoke_gsm8k.json
```

**② logprobs 通路：`hellaswag`（`multiple_choice`）**

```bash
lm_eval --model local-completions \
  --model_args model=<SERVED_NAME>,base_url=http://127.0.0.1:<PORT>/v1/completions,num_concurrent=<CONCURRENCY>,max_retries=3,tokenized_requests=False,tokenizer_backend=huggingface,tokenizer=<MODEL_DIR> \
  --tasks hellaswag \
  --limit 20 \
  --output_path <OUT_DIR>/smoke_hellaswag.json
```

判定标准（别只看"跑完了"）：

| 现象 | 结论 |
|---|---|
| ② 直接抛 `NotImplementedError: Loglikelihood is not supported for chat completions` | 你把 `local-chat-completions` 用在了 MCQ 任务上，改回 `local-completions` |
| ② 跑完但 `acc` ≈ 0.25（4 选 1 随机水平）或明显异常 | logprobs 可能没被正确解析，改走 `--model gguf`（llama.cpp）或换 vLLM |
| ① 输出为空字符串 / `max_gen_toks` 全用满 | 服务端把生成截断，或模板不匹配，检查 `--max-model-len` / `-c` |
| harness 报 tokenizer 加载失败 | `tokenizer=` 路径不对，或 remote 探测失败却没提供本地路径 |

> ⚠️ 未实测/待验证：冒烟测试的 `--limit 20` 只用于验证通路，**这个数字下的分数没有任何统计意义**，绝不能进结果表。

---

## 5. AIME 2025

本节解决"AIME25 怎么跑、为什么容易跑出假 0 分"。它是四项里最"轻"的一个（30 题），但也是截断问题最严重的一个（单题最多生成 32768 token）。

### 5.1 基准定义

AIME 的赛制（Wikipedia 词条原文）：

> Between 2000 and 2026, two AIME exams were offered annually: AIME I and AIME II

> The 3-hour competition consists of 15 questions of roughly increasing difficulty, where each answer is an integer between 000 and 999 inclusive.

由此得到"AIME 2025"这个评测集的口径：

- **全年 = AIME I（15 题）+ AIME II（15 题）= 30 题**
- 每题答案是一个 **0–999 的整数**（含前导零写法 `000`）
- 题目难度大致递增

"为什么难"这件事不用靠主观感受，从两个客观约束就能看出：

1. **答案是整数，没有部分分**。harness 侧用的是 `exact_match`（见 5.3），推导对了但最后一步算错，得 0 分。这与 GPQA 那种 4 选 1（有 25% 白送）完全不同。
2. **需要完整多步推理**，因此 `max_gen_toks` 被设到了 **32768**。这一点直接决定了服务端上下文必须够大（见 5.5），也是"假 0 分"的最大来源。

### 5.2 数据集选择

主推 **`math-ai/aime25`**。四个候选的实测对比：

| 数据集 | 行数 / split | 字段 | license | downloads | 结论 |
|---|---|---|---|---|---|
| **`math-ai/aime25`** | **30 / `test`** | `problem`(str) / `answer` / `id`(str)，**无 Solution 字段** | `apache-2.0` | **87,133**（最高，是第二名 2.3 倍） | **主推**，且正是 lm-eval `aime25` 任务使用的数据源 |
| `MathArena/aime_2025` | 30 / `train` | `problem_idx` / `problem` / `answer` / `problem_type` | `cc-by-nc-sa-4.0` | 37,208 | 备选；**注意 LICENSE 是 NC-SA，商用受限** |
| `yentinglin/aime_2025` | 30 | 含 `solution` / `url` / `year` | **无 license 标签** | 26,363 | 想要参考解时可用；无 license 意味着授权不明 |
| `opencompass/AIME2025` | 拆成 `AIME2025-I` 15 + `AIME2025-II` 15 | `question` / `answer` | `mit` | 14,423 | 需要**分场次**看分数时用这个 |

`math-ai/aime25` 的元信息（用于记录版本）：`createdAt` 2025-02-17，`lastModified` 2026-01-19T15:44:54Z。

**⚠️ 一个高频误引用，必须避开**：`Maxwell-Jia/AIME_2025` **不存在**。访问返回 404（页面原文 "Sorry, we can't find the page you are looking for."），API 返回 `{"error":"Invalid username or password."}`。该作者名下只有 `AIME_2024`（MIT，downloads 77,232）。很多博客把 2024 的数据集当成 2025 在引用，**这会让你的 AIME25 分数完全不可比**。

实测确认（直接读 raw `test.jsonl`）：

```bash
curl -L https://huggingface.co/datasets/math-ai/aime25/resolve/main/test.jsonl -o aime25_test.jsonl
wc -l aime25_test.jsonl        # 30
python - <<'PY'
import json
rows=[json.loads(l) for l in open("aime25_test.jsonl")]
ans=[r["answer"] for r in rows]
print(len(rows), min(ans), max(ans))     # 30 16 907
PY
```

→ 30 行，`min=16`、`max=907`，全部落在 0–999 内。**如果你发现自己的数据里有负数或超过 999 的答案，说明拿错了数据集。**

> ⚠️ 未实测/待验证：`math-ai/aime25` 的 HF Dataset Viewer 不可用，datasets-server 报错原文是 `{"error":"The parquet files could not be uploaded: the owner of the dataset has no storage left on the Hub."}`。这意味着 `datasets.load_dataset("math-ai/aime25")` 是否一定能成功，取决于 lm-eval 内部走的加载路径（raw 文件 vs parquet），**本文未实机验证**。若失败，请走上面的 raw jsonl 路径。

### 5.3 lm-eval 任务配置解读

任务名：**`aime25`**。yaml 关键字段：

| 字段 | 值 | 含义/影响 |
|---|---|---|
| `dataset_path` | `math-ai/aime25` | 与 5.2 的主推数据集一致，**不需要你手动下数据**（前提是能联网访问 HF） |
| `num_fewshot` | `0` | 官方默认 **0-shot** |
| `fewshot_split` | `test` | 声明了 few-shot 取样来源（就是同一个 test split） |
| `output_type` | `generate_until` | **纯生成** → chat 端点可用，不受 loglikelihood 限制 |
| `max_gen_toks` | `32768` | 单题最多生成 32768 token → 服务端上下文必须够 |
| `metric` | `exact_match` | 精确匹配，整数答案 |

关于任务家族：同一目录下有 `aime`（AIME 1983-2024 的题）、`aime24`、`aime25`。**`aime25` 没有 cot 变体**（不像 GPQA 有 `cot_zeroshot`），因为它的 `output_type` 本来就是 `generate_until`。

关于 few-shot：因为 `fewshot_split: test` 存在，技术上可以用 `--num_fewshot N` 从同一 test split 取例。但**官方默认是 0-shot**，一旦你改成 8-shot，分数就不能和 0-shot 结果并列（见 9.2）。

### 5.4 运行命令

**vLLM 版（推荐：chat 端点 + 应用模板）**

```bash
lm_eval --model local-chat-completions \
  --model_args model=<SERVED_NAME>,base_url=http://127.0.0.1:<PORT>/v1/chat/completions,num_concurrent=<CONCURRENCY>,max_retries=3,tokenized_requests=False,timeout=600,max_length=40960 \
  --tasks aime25 \
  --apply_chat_template \
  --output_path <OUT_DIR>/aime25_vllm.json
```

**llama.cpp 版**

```bash
lm_eval --model local-chat-completions \
  --model_args model=<SERVED_NAME>,base_url=http://127.0.0.1:<PORT>/v1/chat/completions,num_concurrent=1,max_retries=3,tokenized_requests=False,timeout=1200,max_length=40960,tokenizer=<MODEL_DIR> \
  --tasks aime25 \
  --apply_chat_template \
  --output_path <OUT_DIR>/aime25_llamacpp.json
```

差异说明（两处都不是"风格问题"）：

- `timeout` 必须放大。默认 `timeout` 是 **30** 秒，而 AIME25 单题允许 32768 token 生成，本地硬件上很容易超过 30 秒 → 会触发重试甚至失败。
- llama.cpp 版显式给了 `tokenizer=<MODEL_DIR>`，因为 llama-server 没有 `/tokenizer_info`，remote 探测必然失败，回退本地 huggingface 时必须能加载到 tokenizer。
- llama.cpp 版 `num_concurrent=1`：配合 3.2 里的 `-np 1`，避免多 slot 请求打满导致排队超时。

**想跑更"标准"的数学评测口径**（用 completions 端点 + 模板，vLLM 可用）：

```bash
lm_eval --model local-completions \
  --model_args model=<SERVED_NAME>,base_url=http://127.0.0.1:<PORT>/v1/completions,num_concurrent=<CONCURRENCY>,max_retries=3,tokenized_requests=False,timeout=600,max_length=40960,tokenizer_backend=huggingface,tokenizer=<MODEL_DIR> \
  --tasks aime25 \
  --apply_chat_template \
  --output_path <OUT_DIR>/aime25_vllm_completions.json
```

> 说明：这条路径在 chat 模型上要靠 `--apply_chat_template` 才不让模型看到"裸文本 prompt"。它的好处是保留走 completions 的能力（为后续可能需要 logprobs 的任务复用同一套参数），坏处是多一个可能出错的环节。

### 5.5 服务端必须满足的条件

这是跑 AIME25 前的**硬性检查清单**：

| 条件 | 检查方法 | 不满足的后果 |
|---|---|---|
| 上下文 ≥ prompt 长度 + 32768 | vLLM `--max-model-len`；llama.cpp `-c` | 生成被截断，模型还在推导就被切断 → `exact_match` 判错 → **假 0 分** |
| 客户端 `timeout` 足够大 | `--model_args` 里 `timeout=` | 默认 30 秒；长生成必然超时，触发 `max_retries` 后失败或空输出 |
| `max_length` ≥ 输入 + 输出 | `--model_args` 里 `max_length=`（默认 2048） | 默认 2048 远小于 32768，任务在 harness 侧就被限制 |
| 服务端不会"思考完才输出答案"被截断 | 抽查 `--output_path` JSON 里几条 `resps` | 若 `resps` 末尾是半句话，说明是截断而非模型不会 |

一个把上下文和生成长度对齐的算式：

```
--max-model-len  >=  len(prompt tokens) + 32768 + 安全余量
-c               >=  len(prompt tokens) + 32768 + 安全余量
max_length       >=  len(prompt tokens) + 32768 + 安全余量
```

本文示例统一用 `40960`，它只是"覆盖 32768 生成 + 约 8k prompt"的示例值。**剩余多少余量，取决于你的 prompt 模板长度，请按实际 token 数核算**（⚠️ 未实测/待验证：不同模板的 prompt 长度差异较大，本文不给出统一的 prompt token 数）。

### 5.6 指标解读与陷阱

**指标**：`exact_match`。它的语义是"抽取出的答案字符串与标准答案完全一致"，因此**答案抽取环节**（filter）决定了分数是否可信。

> ⚠️ 未实测/待验证：`aime25` 任务自带的正则 filter 具体形态本文未逐条摘录（不同版本可能不同）。如果你怀疑抽取出错，最可靠的排错方式是直接读 `--output_path` 里的 JSON，人工看 3–5 条 `filtered_resps` 与原始 `resps` 的差异。

四个高频陷阱：

1. **截断导致假 0 分**（最常见）。表现：`resps` 里是半截推理，`filtered_resps` 抽不到数字 → 全错。判断方法：统计 `resps` 的 token 长度是否集中在 `max_gen_toks` 附近。
2. **0-shot 与 few-shot 混报**。官方 `num_fewshot: 0`。社区里常见的"8-shot"报法属于不同口径，**不能和 0-shot 并列**（⚠️ 未实测/待验证：8-shot 属社区惯例，非本次取证的官方口径）。
3. **数据集拿错**。见 5.2 —— `Maxwell-Jia/AIME_2025` 不存在，误用 2024 数据会让分数失去可比性。
4. **答案格式**。标准答案是 0–999 的整数；模型输出若写成 `\$16\$`、`16.0`、`X = 16`，是否被正确抽取取决于 filter，**不要假定**。抽几条 `resps` 人工核对是必要的。

---

## 6. GPQA Diamond

本节解决"GPQA 有 5 种变体 × 3 个子集，到底该跑哪个"。答案是：**取决于你的服务端是否返回可用的 logprobs**；chat 端点下必须选 `cot_zeroshot`。

### 6.1 基准定义

论文（arXiv 2311.12022）摘要原文：

> a challenging dataset of 448 multiple-choice questions

论文 Table 2 给出三套集合的规模与筛选标准：

| 集合 | 题量 | 筛选标准 |
|---|---|---|
| GPQA Extended | 546 | （扩展集） |
| GPQA **main** | **448** | ≥1/2 专家答对 且 ≤2/3 非专家答对 |
| GPQA **Diamond** | **198** | 2/2 专家答对 且 ≤1/3 非专家答对 |

论文正文对 Diamond 的定义原文：

> GPQA Diamond (the diamond set, composed of 198 questions) is our highest quality subset which includes only questions where both experts answer correctly

难度量化（论文摘要）：

- 专家准确率 **65%**（另一处写作 **74%**）
- 非专家 **34%**
- GPT-4 baseline **39%**

→ 也就是说：**人类专家在 Diamond 上也会错，顶级模型 baseline 只有 39%**。这是一个"高区分度但方差也大"的集合（198 题，1 题 = 0.5 个百分点）。

题目形式：**4 选 1 单选**，因此随机基线是 **25%**。这是判断"模型是否在瞎猜"的第一把尺子。

### 6.2 数据访问与许可

- **HF 数据集 `idavidrein/gpqa` 是 gated**：需登录并同意条款，然后按 2.2 导出 `HF_TOKEN`。
- **官方 GitHub**（`idavidrein/gpqa`）：代码 **MIT** license；README 给出 `dataset.zip` 的密码 `deserted-untie-orchid`，并注明数据为 **cc-by-4.0**。

两条访问路径的取舍：

| 路径 | 优点 | 缺点 |
|---|---|---|
| 让 lm-eval 通过 HF 拉取（`--tasks gpqa_diamond_zeroshot`） | 一条命令，自动处理切分 | 依赖 gated 权限与网络；401/403 时错误信息不明显 |
| 从 GitHub 下 `dataset.zip`，用密码解压后本地加载 | 完全离线、可审计 | 需要把本地路径喂给 harness（⚠️ 未实测/待验证：lm-eval 读取本地 GPQA 的路径配置方式本文未验证） |

> ⚠️ 未实测/待验证：GPQA CSV 里 `Explanation` / `domain` / `subdomain` 的确切列名**没有官方公开出处**（HF 为 gated，README 与代码里未列 CSV 表头）。要确认只能自己接受 gated 条款后打开 `gpqa_main.csv` 查看。本文不猜测列名。

### 6.3 任务变体全表

lm-eval 的 GPQA 任务在 `lm_eval/tasks/gpqa/zeroshot/` 目录下（同目录还有等效的 `n_shot` 等变体），命名规则是：

```
gpqa_{main, diamond, extended}_{zeroshot, n_shot, generative_n_shot, cot_zeroshot, cot_n_shot}
```

即 **3 个子集 × 5 种变体 = 15 个任务**，另有 tag `gpqa` 可一次跑全部变体。

| 变体 | 任务名（3 个子集） | output_type | 指标 | 能否用 chat 端点 |
|---|---|---|---|---|
| `zeroshot` | `gpqa_main_zeroshot` / **`gpqa_diamond_zeroshot`** / `gpqa_extended_zeroshot` | `multiple_choice` | `acc` / `acc_norm` | **不能**（需 loglikelihood） |
| `n_shot` | `gpqa_main_n_shot` / `gpqa_diamond_n_shot` / `gpqa_extended_n_shot` | `multiple_choice` | `acc` / `acc_norm` | **不能** |
| `generative_n_shot` | `gpqa_main_generative_n_shot` / `gpqa_diamond_generative_n_shot` / `gpqa_extended_generative_n_shot` | 未逐条取证（⚠️ 未实测/待验证，从命名判断为生成式） | 未逐条取证（⚠️） | 未取证（⚠️） |
| `cot_zeroshot` | `gpqa_main_cot_zeroshot` / **`gpqa_diamond_cot_zeroshot`** / `gpqa_extended_cot_zeroshot` | `generate_until` | `exact_match` | **可以** |
| `cot_n_shot` | `gpqa_main_cot_n_shot` / `gpqa_diamond_cot_n_shot` / `gpqa_extended_cot_n_shot` | `generate_until` | `exact_match` | **可以** |

已逐条取证的两个变体细节：

- `gpqa_*_zeroshot` / `gpqa_*_n_shot`：`output_type: multiple_choice`，选项格式 `(A)`–`(D)`，指标 `acc` / `acc_norm`，`num_fewshot` 默认 **0**。
- `gpqa_*_cot_zeroshot` / `gpqa_*_cot_n_shot`：`output_type: generate_until`，prompt 结尾是 `"Let's think step by step: "`，包含 **strict-match filter**（正则 `(?<=The answer is )(.*)`）与 **flexible-extract filter**（`\([A-Z]\)`），metric 为 `exact_match`。

### 6.4 关键限制：chat 端点必须选 cot_zeroshot

这条推论是本文最有实用价值的一条：

> **用 `local-chat-completions`（无 logprobs）时，不能跑默认的 `gpqa_diamond_zeroshot`（`multiple_choice`），必须选 `gpqa_diamond_cot_zeroshot` 这类 `generate_until` 任务。**

原因链条（三步，每步都有源码/文档依据）：

1. `zeroshot` 变体的 `output_type: multiple_choice` → harness 内部要算每个选项的 loglikelihood。
2. `local-chat-completions` 在 loglikelihood 上直接抛 `NotImplementedError`（源码 `:250-253`），**不降级**。
3. `cot_zeroshot` 的 `output_type: generate_until` → 只要文本，chat 端点完全够用。

副作用（必须知道）：跑 `cot_zeroshot` 得到的是 **`exact_match`**，不是 `acc`。这两个数字**不是同一个指标**，和论文/榜单上的 `acc` 不可直接比较（见 9.2）。

### 6.5 运行命令

**推荐：vLLM + chat 端点 + `cot_zeroshot`（生成式）**

```bash
lm_eval --model local-chat-completions \
  --model_args model=<SERVED_NAME>,base_url=http://127.0.0.1:<PORT>/v1/chat/completions,num_concurrent=<CONCURRENCY>,max_retries=3,tokenized_requests=False,timeout=600 \
  --tasks gpqa_diamond_cot_zeroshot \
  --apply_chat_template \
  --output_path <OUT_DIR>/gpqa_diamond_cot_vllm.json
```

**llama.cpp + `cot_zeroshot`**

```bash
lm_eval --model local-chat-completions \
  --model_args model=<SERVED_NAME>,base_url=http://127.0.0.1:<PORT>/v1/chat/completions,num_concurrent=1,max_retries=3,tokenized_requests=False,timeout=1200,tokenizer=<MODEL_DIR> \
  --tasks gpqa_diamond_cot_zeroshot \
  --apply_chat_template \
  --output_path <OUT_DIR>/gpqa_diamond_cot_llamacpp.json
```

**如果你要的是 `acc` / `acc_norm`（论文口径）**

必须走能算 loglikelihood 的路径。llama.cpp 用官方 `gguf` backend：

```bash
lm_eval --model gguf \
  --model_args base_url=http://127.0.0.1:<PORT> \
  --tasks gpqa_diamond_zeroshot \
  --output_path <OUT_DIR>/gpqa_diamond_zeroshot_gguf.json
```

vLLM 用 `local-completions`（前提：3.3 ③ 的探测确认返回旧格式 `token_logprobs`）：

```bash
lm_eval --model local-completions \
  --model_args model=<SERVED_NAME>,base_url=http://127.0.0.1:<PORT>/v1/completions,num_concurrent=<CONCURRENCY>,max_retries=3,tokenized_requests=False,tokenizer_backend=huggingface,tokenizer=<MODEL_DIR> \
  --tasks gpqa_diamond_zeroshot \
  --output_path <OUT_DIR>/gpqa_diamond_zeroshot_vllm.json
```

**n-shot 变体的注意事项**：`gpqa_*_n_shot` 的 yaml 里**没有写死 `num_fewshot`**，需要显式给 `--num_fewshot N`，否则容易出现"以为跑了 n-shot、实际还是 0-shot"。

> ⚠️ 未实测/待验证：`gguf` backend 是否需要显式 `tokenizer=` 与 `max_length`，本文未逐参数确认；先按最小命令跑，报错再加。

### 6.6 指标解读

| 指标 | 含义 | 判断标准 |
|---|---|---|
| `acc` | 各选项原始 loglikelihood 中最大者为预测，与答案比对 | 与论文可比；**25% 是 4 选 1 随机基线** |
| `acc_norm` | 按选项长度归一化后的 loglikelihood 比大小 | 通常高于 `acc`；长度归一化能缓解"短选项占优" |
| `exact_match`（cot 变体） | 从生成文本里抽出选项字母后精确匹配 | **与 `acc` 不同源，不可直接对比** |

**怎么判断模型是在瞎猜**（三步）：

1. 看是否显著高于 **25%**。198 题，若结果在 24%–26% 附近，基本等于随机。
2. 看 `acc` 与 `acc_norm` 的**差距是否异常大**。差距很大通常意味着模型偏好短选项（或某个固定字母），而不是真的会答题。
3. 看 cot 变体的 `exact_match` 是否**远低于** `acc`。若 `acc` 高但 `exact_match` 低，多半是**抽取失败**（模型答对了但没按 `The answer is X` 格式输出），不是模型变笨了。

两个 filter 的差别也值得注意：strict-match 用 `(?<=The answer is )(.*)`，**强制要求模型说 "The answer is "**；flexible-extract 用 `\([A-Z]\)`，**只要出现 `(A)` 这种带括号的字母**。所以：

- 模型输出 `The answer is (B).` → 两个 filter 都能抽到。
- 模型输出 `(B)` → strict-match 抽不到，flexible-extract 能抽到。
- 模型输出 `B` → 两个都可能抽不到。

→ 报分时**必须写清用的是哪个 filter 的分数**，否则数字无法复现。

---

## 7. IFEval

本节解决"IFEval 的四个指标到底哪个能报、为什么输出会被截断"。IFEval 是四项里**唯一测"听话"而不是测"聪明"**的基准，所以它的失败模式和其他三个完全不同。

### 7.1 基准定义

- 官方仓库：`google-research/google-research` 下的 `instruction_following_eval`
- 论文：arXiv **2311.07911**
- 数据规模：**541 条 prompt**
- 指令类型：**25 种可验证指令（verifiable instructions）**

"可验证"是这套基准的核心设计取舍：每条指令都能被程序判定（例如"至少包含 3 个段落"、"不要使用逗号"、"全部用大写"），因此评分不需要人工或强模型当裁判。

> ⚠️ 未实测/待验证：论文里关于设计动机的完整论述（为什么选这 25 类、为何不用模型评审）本文未逐段摘录，只保留上面两条可核实的规模事实。需要引用动机原文请回读 arXiv 2311.07911 的 Introduction。

### 7.2 数据格式

数据源是 `google/IFEval`，在 lm-eval 中对应 **`test_split: train`**（注意：split 名字叫 `train`，不是 `test`，这是它容易踩空的一点）。

每条 prompt 的 JSON 结构有四个字段：

| 字段 | 含义 | 用途 |
|---|---|---|
| `key` | 该条 prompt 的唯一标识 | 结果对齐、逐条排错 |
| `prompt` | 给模型的指令正文 | 输入 |
| `instruction_id_list` | 该 prompt 涉及的指令 ID 列表（对应 25 类之一或多个） | 决定用哪些 checker 判定 |
| `kwargs` | 指令的参数（如数量、关键词等） | 传给 checker 的具体约束 |

一条 prompt 可以同时包含**多条**指令（`instruction_id_list` 长度 > 1），这正是 IFEval 有 "prompt 级" 与 "inst 级" 两套指标的原因（见 7.3）。

> ⚠️ 未实测/待验证：`kwargs` 的具体键名随指令类型变化，本文未逐类列出。

### 7.3 四个指标与 strict / loose 差异

IFEval 的指标是 2×2 的组合，四个名字**必须写全**（缩写成 "IFEval 分数" 会导致结果无法复现）：

| 指标名 | 粒度 | 判定严格度 | 含义 |
|---|---|---|---|
| `prompt_level_strict_acc` | prompt 级 | strict | 该 prompt 的**所有**指令都严格满足，才算通过 |
| `inst_level_strict_acc` | 指令级 | strict | 逐条指令统计，满足的指令数 / 总指令数 |
| `prompt_level_loose_acc` | prompt 级 | loose | 该 prompt 的所有指令都在 loose 判定下满足 |
| `inst_level_loose_acc` | 指令级 | loose | 逐条指令在 loose 判定下的满足率 |

两个维度的差别要说清：

- **prompt 级 vs inst 级**：prompt 级更严 —— 一条 prompt 里 3 个指令错了 1 个，prompt 级记 0，inst 级记 2/3。所以 `prompt_level_*_acc` **总是 ≤** `inst_level_*_acc`。
- **strict vs loose**：loose 会放宽判定（典型场景是模型先复述/改写再作答、或输出带 markdown 装饰），**通常 `*_loose_acc` ≥ `*_strict_acc`**。

> ⚠️ 未实测/待验证：loose criterion 的具体判定细节在论文 Section 2.2，本文**未逐条摘录**。所以"loose 具体放宽了哪几类检查"请不要引用本文，需要精确定义请回读论文该小节。

**报分建议**：四个数字全给，并注明 `num_fewshot`。只报一个数字时，业界最常引用的是 `prompt_level_strict_acc`（⚠️ 未实测/待验证：这是引用惯例，非官方规定）。

### 7.4 运行命令

**vLLM 版**

```bash
lm_eval --model local-chat-completions \
  --model_args model=<SERVED_NAME>,base_url=http://127.0.0.1:<PORT>/v1/chat/completions,num_concurrent=<CONCURRENCY>,max_retries=3,tokenized_requests=False,timeout=300 \
  --tasks ifeval \
  --apply_chat_template \
  --output_path <OUT_DIR>/ifeval_vllm.json
```

**llama.cpp 版**

```bash
lm_eval --model local-chat-completions \
  --model_args model=<SERVED_NAME>,base_url=http://127.0.0.1:<PORT>/v1/chat/completions,num_concurrent=1,max_retries=3,tokenized_requests=False,timeout=600,tokenizer=<MODEL_DIR> \
  --tasks ifeval \
  --apply_chat_template \
  --output_path <OUT_DIR>/ifeval_llamacpp.json
```

**新版 CLI 写法**（与 `docs/interface.md` 第 102–104 行的官方示例同形态）：

```bash
lm-eval run --model local-chat-completions \
  --model_args model=<SERVED_NAME>,base_url=http://127.0.0.1:<PORT>/v1/chat/completions \
  --tasks ifeval \
  --apply_chat_template \
  --output_path <OUT_DIR>/ifeval_vllm.json
```

关键点：**IFEval 是 `generate_until` 任务**（`output_type` 层面无 MCQ 需求），所以 chat 端点、completions 端点都能跑；但要记得加 `--apply_chat_template`，否则 chat 模型会看到未格式化的裸 prompt。

### 7.5 配置约束解读

| 配置 | 值 | 你必须知道的后果 |
|---|---|---|
| `num_fewshot` | `0` | 纯 0-shot。**不要加 `--num_fewshot`** —— yaml 里没有 fewshot 示例定义 |
| `fewshot_split` | **未定义** | 与 AIME25（有 `fewshot_split: test`）不同，IFEval **技术上无法**从数据里取 few-shot。硬加 `--num_fewshot N` 的行为本文未验证（⚠️ 未实测/待验证） |
| `max_gen_toks` | **1280** | **输出会被截到 1280 token**。若模型爱先长篇复述 prompt，真正回答指令的部分可能根本没生成出来 |
| `test_split` | `train` | 数据 split 名为 `train`；如果你自定义数据路径，别照着 "test" 找 |

`max_gen_toks: 1280` 这个数字值得单独强调：它是"单题输出预算"。模型如果写满 1280 token 还没开始执行指令（例如一直在 "Sure, here is what you asked..." 地铺垫），指标会掉，而**掉的原因是截断，不是模型不听话**。这也是 7.6 里最主要的两个陷阱。

### 7.6 常见陷阱

| 现象 | 根因 | 处置 |
|---|---|---|
| 拒答（"I can't help with that"） | 指令里有反常约束（如"只用小写"、"不许用逗号"），模型误判为有害请求 | 换 prompt 模板/系统提示；这是模型能力问题，如实报分并在备注写明 |
| 复述 prompt 后再作答 | 模型把 `prompt` 当"要改写的内容"，或模板里有 "repeat" 类诱导 | 检查模板；`--apply_chat_template` 是否生效 |
| markdown 装饰干扰解析 | 输出用 `**`、代码块、列表包裹，触发 strict 判定失败 | 这是 strict/loose 差异的主因，**同时报 loose 分数** |
| 输出被 1280 截断 | 生成预算用尽，指令未完成 | 先确认是不是截断（看 `resps` 末端），再考虑换更简洁的模板；**不要**随意改 yaml 的 `max_gen_toks`（会破坏可比性） |
| 分数异常高（接近 1.0） | 可能根本没按 `instruction_id_list` 判定（数据加载错、split 错） | 抽查单条 `key` 的判定结果 |

> ⚠️ 未实测/待验证：上表"根因"与"处置"是工程经验归纳，不是官方文档结论；官方 IFEval 仓库只提供 checker 实现，不解释这些失败模式。

---

## 8. LiveCodeBench v6

本节解决"LCB 怎么接本地服务"。这是四项里唯一**框架不为 OpenAI 兼容 endpoint 设计**的，也是最容易被"明明跑完了但分数极低"坑到的一个。核心结论先给：**CLI 没有任何 endpoint 参数，你必须改一行源码或走官方离线 vLLM。**

### 8.1 基准定义

**时间窗口防污染设计**：LCB 的题目按"发布日期"切片，评测时只取某个时间窗口内的题，用来避免模型在训练时见过题解。这个设计导致**同一个基准有多个"题量"**，报分必须说清是哪个窗口。

`release_v6` 的官方描述（GitHub README "Dataset Versions" 原文）：

> release_v6 ... May 2023–Apr 2025 ... containing 1055 problems

| 口径 | 时间窗口 | 题量 | 说明 |
|---|---|---|---|
| `release_v6` 整体 | **2023-05 ~ 2025-04** | **1055** | 版本包的全量题 |
| 榜单当前窗口 | **2024-08-01 ~ 2025-05-01** | **454** | leaderboard.html 原文："454 problems selected in the current time window (8/1/2024 to 5/1/2025)" |
| 历史对照（v5） | 2024-07-01 ~ 2025-02-01 | 327 | 用于理解"榜单题量会随窗口变化" |

**难度分布**（`performances_generation.json` 去重统计）：easy **322** / medium **383** / hard **350**，合计 1055。

**指标**：`pass@1` / `pass@5`。

- `_eval.json` 的结构是 `{"pass@1": ..., "pass@5": ..., "detail": ...}`，`k_list` 默认 `[1,5]`。
- 分难度的结果**不在 json 里**，而是在 `compute_scores.py` 里过滤后用**文本行**打印：`Pass@1:` / `Easy Pass@1:` / `Medium Pass@1:` / `Hard Pass@1:`（另有 `Pass@{k}`，k ∈ `[1,5,10,25,50,100,150,200]`）。
- json 里**没有**以 `easy`/`medium`/`hard` 为 key 的桶对象；每条记录自带 `difficulty` 字段（`easy`/`medium`/`hard`）与 `pass@1`、`graded_list`。

→ 实操含义：**想拿到分难度分数，必须看终端输出或自己按 `difficulty` 聚合 `_eval_all.json`，不能指望 `_eval.json` 里有个 `easy` 字段。**

### 8.2 版本与口径陷阱

三个必须先知道的"文档不一致"：

1. **官网主页与 README Introduction 的题量是过时文案**。它们仍写 "over three hundred / four hundred problems (May 2023–Feb/Mar 2024)"，与 `release_v6` 的 **1055** 题不一致。
2. **HF 数据集卡片的 Change Log 只到 `release_v5`（880）**，没有 `release_v6` 的条目。别用 HF 卡片的数字当 v6 的题量。
3. **`--release_version` 的 help 文本是官方笔误**。`parser.py` 里 `--release_version` 的默认值是 `release_latest`，但 help 文本被误抄成了 `--not_fast` 的说明（"whether to use full set of tests..."）。看到这个 help 别以为参数没用。

→ 结论：**报 LCB 分数时必须同时写清 `--release_version` 和评测窗口**，否则"我跑的是 v6，1055 题"和"榜单 454 题"会被混为一谈。

### 8.3 runner 内部结构

理解这三个文件，才能理解为什么"接本地服务"要改源码。

**① `lm_styles.py` 是模型注册表**

```python
LanguageModelStore: dict[str, LanguageModel] = {lm.model_name: lm for lm in LanguageModelList}
```

而 `main.py` 的第一行逻辑就是：

```python
model = LanguageModelStore[args.model]
```

→ 所以 `--model` **必须是 `lm_styles.py` 里 `LanguageModelList` 中某个 `model_name` 的精确字符串**。不存在 `provider/model` 这种前缀式派发（`openai/gpt-4o`、`vllm/xxx`、`local` 都不认）。字符串里出现 `/` 只是因为那本来就是 HF id 或 FireWorks 路径。

**② `runner_utils.build_runner(args, model)` 做 provider 分派**

```
LMStyle.OpenAIChat             → OpenAIRunner
LMStyle.OpenAIReason*          → OpenAIRunner
LMStyle.Gemini*                → GeminiRunner
LMStyle.Claude3*               → Claude3Runner
LMStyle.Claude                 → ClaudeRunner
LMStyle.MistralWeb             → MistralRunner
LMStyle.CohereCommand          → CohereRunner
LMStyle.DeepSeekAPI            → DeepSeekRunner
LMStyle.Grok                   → GrokRunner
LMStyle.TogetherAI             → TogetherAIRunner
"/fireworks/" in model.model_name → FireWorksRunner
else                           → VLLMRunner     # 兜底 = 离线 vllm
```

**注意兜底是 `VLLMRunner`（离线 in-process），不是某个 HTTP runner。** 这意味着：如果你随手编一个不存在的 `LMStyle`，它不会去连你的服务，而是试图在本机用 vLLM 加载模型。

三个容易被假设错的文件名（都已实证）：

- **`lcb_runner/runner/__init__.py` 不存在**（该目录 17 个文件，没有 `__init__.py`）
- **没有 `get_runner` 函数**，分发函数叫 `build_runner`
- **没有 `openai_runner.py`**，真实文件名是 **`oai_runner.py`**（2715 字节）

**③ 四种 scenario**（`lcb_runner/utils/scenarios.py`）

`--scenario` 的可选值共 **4 个**：

| 值 | 语义 | 是否本文范围 |
|---|---|---|
| `codegeneration` | 代码生成 | **是（评价 v6 就用这个）** |
| `selfrepair` | 自我修复 | 否 |
| `testoutputprediction` | 预测测试输出 | 否 |
| `codeexecution` | 代码执行 | 否 |

### 8.4 接入本地 OpenAI 兼容服务的两条路

#### 路径 A（推荐）：改 `lm_styles.py` + 环境变量

**为什么必须改源码**：`lcb_runner/runner/oai_runner.py` 原文是

```python
class OpenAIRunner(BaseRunner):
    client = OpenAI(
        api_key=os.getenv("OPENAI_KEY"),
    )
```

调用处是 `OpenAIRunner.client.chat.completions.create(messages=prompt, **self.client_kwargs)`。

- **CLI 无任何 endpoint 参数**：`parser.py` 全量参数（`--model, --local_model_path, --trust_remote_code, --scenario, --not_fast, --release_version, --cot_code_execution, --n, --codegen_n, --temperature, --top_p, --max_tokens, --multiprocess, --stop, --continue_existing, --continue_existing_with_eval, --use_cache, --cache_batch_size, --debug, --evaluate, --num_process_evaluate, --timeout, --openai_timeout, --tensor_parallel_size, --enable_prefix_caching, --custom_output_file, --custom_output_save_name, --dtype, --start_date, --end_date`）里**没有** `--api_base` / `--base_url`。
- **`OPENAI_BASE_URL` 在仓库代码里出现 0 次**。所以能让它连本地服务的唯一机制是：`OpenAI()` 无参时按 **openai SDK 的默认行为**读 `OPENAI_BASE_URL` 环境变量。

> ⚠️ 未实测/待验证：这是**依赖 openai SDK 默认行为**的做法，**LiveCodeBench 官方从未承诺**。SDK 版本升级或行为变更都可能导致失效。**本文未在实机验证能否连通本地服务**，请按 8.5 的"先跑 1 题"方式验证。

**代码补丁示例**（在 `lcb_runner/lm_styles.py` 的 `LanguageModelList` 里加一条）：

```python
# ---- 新增：让本地 OpenAI 兼容服务（vLLM / llama.cpp）可被 --model 引用 ----
# 说明：
#   1) 第一个字段 model_name 必须与下面 --model 传的字符串完全一致，
#      并且要和服务端 --served-model-name（vLLM）/ -a --alias（llama.cpp）对齐，
#      因为 client_kwargs 里是 "model": args.model，会原样发给服务端。
#   2) 第二个字段 model_repr 决定产物目录名：output/<model_repr>/...
#      已知现存条目形如 "GPT-4O-2024-05-13"，自己起名建议全大写、无空格。
#   3) ⚠️ 未实测/待验证：LanguageModel 的构造参数顺序/名称请照抄同文件里
#      现存的 OpenAIChat 条目（例如 gpt-4o-mini-2024-07-18 那一行），
#      只替换前两个字段。本文未逐字段考据构造签名，切勿凭空自造参数名。
LanguageModelList: list[LanguageModel] = [
    # ... 原有条目保持不变 ...
    LanguageModel(
        "<SERVED_NAME>",       # model_name：与 --model 完全一致
        "<MODEL_REPR>",        # model_repr：产物目录名，如 QWEN3-32B-LOCAL
        LMStyle.OpenAIChat,    # 分派到 OpenAIRunner
        # 其余字段照抄邻近条目
    ),
]
```

**环境变量**

```bash
export OPENAI_KEY=<API_KEY>
export OPENAI_BASE_URL=http://127.0.0.1:<PORT>/v1
```

> ⚠️ 未实测/待验证：`OPENAI_BASE_URL` 是否要带 `/v1`、带不带尾斜杠，取决于 openai SDK 的拼接规则，**本文未实测**。若报 404，先试 `http://127.0.0.1:<PORT>/v1` 与 `http://127.0.0.1:<PORT>` 两种形态。

**验证补丁的最小方式**：先只跑 1 题、1 个样本（见 8.5 的第一条命令），只要 `output/` 下出现 json 且里面有生成文本，就说明通路成立。

#### 路径 B：官方离线 vLLM runner（in-process，不是 server）

`lcb_runner/runner/vllm_runner.py` 里：

```python
model_tokenizer_path = model.model_name if args.local_model_path is None else args.local_model_path
LLM(
    model=model_tokenizer_path,
    tokenizer=model_tokenizer_path,
    tensor_parallel_size=args.tensor_parallel_size,
    dtype=args.dtype,
    enforce_eager=True,
    disable_custom_all_reduce=True,
    enable_prefix_caching=args.enable_prefix_caching,
    trust_remote_code=args.trust_remote_code,
)
```

**它是离线 in-process 的**：在跑评测的进程里直接用 vLLM 加载权重，**不经过你已经在跑的那个 server**。所以：

- 好处：官方路径，没有 endpoint 歧义，不依赖 SDK 默认行为。
- 代价：**评测进程要独占 GPU**，你那个 `vllm serve` 得先停掉（或换卡），否则显存不够；且它不是"测你线上服务"，而是"用同一份权重重新起一个引擎"。

> ⚠️ 未实测/待验证：路径 B 的 CLI 完整形态（`--local_model_path` 与 `--tensor_parallel_size` 等如何组合）本文未实机跑通，请以 `parser.py` 参数与实际报错为准。

### 8.5 运行命令

**前置**：`cd` 到 LiveCodeBench 仓库根目录（因为用 `python -m lcb_runner...`，需要仓库根在 `sys.path` 上）。

**① 先跑通 1 题 1 样本（验证通路，必做）**

```bash
python -m lcb_runner.runner.main \
  --model <SERVED_NAME> \
  --scenario codegeneration \
  --release_version release_v6 \
  --n 1 \
  --temperature 0.2 \
  --max_tokens 2000
```

只生成、不评测。检查 `output/<MODEL_REPR>/codegeneration_1_0.2.json` 是否存在且有内容。

**② 正式生成（对齐榜单口径：`n=10`、`temperature=0.2`）**

```bash
python -m lcb_runner.runner.main \
  --model <SERVED_NAME> \
  --scenario codegeneration \
  --release_version release_v6 \
  --n 10 \
  --temperature 0.2 \
  --top_p 0.95 \
  --max_tokens 2000
```

**③ 生成 + 评测一步到位**（官方 README 的标准形式）

```bash
python -m lcb_runner.runner.main \
  --model <SERVED_NAME> \
  --scenario codegeneration \
  --release_version release_v6 \
  --n 10 \
  --temperature 0.2 \
  --evaluate
```

**④ 只重跑评测（不重新生成）**

```bash
python -m lcb_runner.runner.main \
  --model <SERVED_NAME> \
  --scenario codegeneration \
  --release_version release_v6 \
  --n 10 \
  --temperature 0.2 \
  --evaluate \
  --continue_existing
```

`--continue_existing` 的语义在 `main.py` 里很明确：读回旧生成结果、算出 `remaining_benchmark`；当已有全部生成时 `remaining_benchmark` 为空，**不会新建 runner**，直接进评测分支。

**⑤ 连旧评测也复用**：把 `--continue_existing` 换成 `--continue_existing_with_eval`。README 原文：*"This will only reuse the generated samples and rerun evaluations. To reuse the old evaluations, you can add the `--continue_existing_with_eval` flag."*

**⑥ 换时间窗口重算分**（不用重新生成）

```bash
python -m lcb_runner.evaluation.compute_scores \
  --eval_all_file <OUT_DIR>/codegeneration_10_0.2_eval_all.json \
  --start_date 2024-08-01 \
  --end_date 2025-05-01
```

**⑦ 官方离线 vLLM 路径**（路径 B，需先停掉 server 腾出显存）

```bash
python -m lcb_runner.runner.main \
  --model <SERVED_NAME> \
  --local_model_path <MODEL_DIR> \
  --scenario codegeneration \
  --release_version release_v6 \
  --n 10 \
  --temperature 0.2 \
  --evaluate
```

> ⚠️ 未实测/待验证：⑦ 里同时给 `--model` 与 `--local_model_path` 的组合方式，以及 `--tensor_parallel_size`/`--dtype` 的最佳取值，本文未实机验证。

**关键默认值一览**（`parser.py`，改之前先知道默认是什么）：

| 参数 | 默认值 |
|---|---|
| `--n` | `10` |
| `--temperature` | `0.2` |
| `--top_p` | `0.95` |
| `--max_tokens` | `2000` |
| `--num_process_evaluate` | `12` |
| `--timeout` | `6`（秒） |
| `--openai_timeout` | `90` |
| `--release_version` | `release_latest`（help 文本被误抄，见 8.2） |
| `--multiprocess` | `0`（`-1` = `os.cpu_count()`；vllm 走不到这个分支） |
| `--tensor_parallel_size` | `-1`（→ `torch.cuda.device_count()`） |
| `--stop` | `"###"`（按逗号 split） |

### 8.6 产物路径与结果解读

路径规则（`lcb_runner/utils/path_utils.py` 原文）：

| 函数 | 模板 |
|---|---|
| `get_output_path` | `output/{model_repr}/{scenario}_{n}_{temperature}{cot_suffix}.json` |
| `get_eval_all_output_path` | `output/{model_repr}/{scenario}_{n}_{temperature}{cot_suffix}_eval_all.json` |
| `get_cache_path` | `cache/{model_repr}/{scenario}_{n}_{temperature}.json` |

其中 `cot_suffix = "_cot" if args.cot_code_execution else ""`；`main.py` 里 `eval_file = output_path.replace(".json", "_eval.json")`。

**注意目录是单数 `output/`，不是 `outputs/`。**

举例（`model_repr` 取 `lm_styles.py` 里的第二字段，已知现存值为 `GPT-4O-2024-05-13` 这种形式）：

```
output/GPT-4O-2024-05-13/codegeneration_10_0.2.json           # 原始生成
output/GPT-4O-2024-05-13/codegeneration_10_0.2_eval.json      # 聚合指标
output/GPT-4O-2024-05-13/codegeneration_10_0.2_eval_all.json  # 逐样本明细
cache/GPT-4O-2024-05-13/codegeneration_10_0.2.json            # 复用缓存
```

三类文件的分工：

| 文件 | 内容 | 用途 |
|---|---|---|
| `..._{n}_{temp}.json` | 每题的原始生成（含 prompt 与 n 个样本） | 排错、抽样人工核对、喂给 `--continue_existing` |
| `..._eval.json` | `{"pass@1":..., "pass@5":..., "detail":...}` | 报分主文件 |
| `..._eval_all.json` | 逐样本 `graded_list`、`difficulty`、`pass@1` | 重算窗口分数、按难度自己聚合 |

**读分难度分数的正确姿势**（因为 json 里没有桶对象）：

```bash
python - <<'PY'
import json, collections
rows = json.load(open("output/<MODEL_REPR>/codegeneration_10_0.2_eval_all.json"))
buckets = collections.defaultdict(list)
for r in rows:
    buckets[r["difficulty"]].append(r["pass@1"])
for k in ("easy", "medium", "hard"):
    v = buckets.get(k) or []
    print(k, len(v), round(sum(v)/len(v), 4) if v else "N/A")
print("all", len(rows), round(sum(r["pass@1"] for r in rows)/len(rows), 4))
PY
```

> ⚠️ 未实测/待验证：`_eval_all.json` 的顶层结构（是 list 还是 dict 包 list）随版本可能不同；上面脚本假设它是 list。若报 `TypeError`，先 `python -c "import json;print(type(json.load(open(...))))"` 看实际类型。

### 8.7 常见陷阱

| 陷阱 | 事实依据 | 处置 |
|---|---|---|
| **`--timeout` 默认 6 秒太短** | `parser.py`：`--timeout, default=6, "Timeout for evaluation"` | 分数异常低且以超时错误为主时，加大 `--timeout`；README 原话是"adjust the `--num_process_evaluate` flag to a lower value or increase the `--timeout` flag" |
| **`--num_process_evaluate` 太大导致分数波动** | 默认 12；README 明确把它列为分数波动的调节旋钮 | 降到 4–8 重跑，观察 `pass@1` 是否稳定 |
| **只测了部分测试用例** | `--not_fast` 的 help："whether to use full set of tests (slower and more memory intensive evaluation)" | 默认（不加 `--not_fast`）是"快"模式；**要与官方口径对齐就用 `--not_fast`** |
| **代码执行沙箱安全** | `codeexecution` / 内部单测执行需在容器/沙箱里进行 | ⚠️ 未实测/待验证：LCB 自带的执行器隔离强度本文未评估；建议整体跑在一次性容器内 |
| **模型输出必须是 Python 代码块** | 评测器按 fenced code block（三个反引号 + 语言标记）抽取代码 | 用 chat 端点时务必让模型按模板输出；可用 `--stop` 控制截断（默认 `"###"`） |
| **`KeyError: args.model`** | `main.py` 第一行 `LanguageModelStore[args.model]` | 你传的 `--model` 不在 `lm_styles.py` 里；按 8.4 路径 A 补条目 |
| **拿错版本/窗口** | 见 8.2 | 报分写清 `--release_version` + `--start_date/--end_date` |

---

## 9. 结果记录与横向对比纪律

本节解决"为什么两个人都说跑了 AIME25，分数差 12 个百分点"。四项评测的可比性由**一串元数据**决定，少记一项就不可复现。

### 9.1 评测元数据记录模板

每跑完一项，就往下面的表里加一行（建议直接存成 `results/<模型>_<日期>.csv` 或 markdown 表）：

| 字段 | 为什么要记 | 示例 |
|---|---|---|
| 模型 | 唯一标识权重来源 | `Qwen3-32B` |
| 量化 | 同一模型不同量化分数差异显著 | `AWQ-Int4` / `Q8_0` / `FP16` |
| 服务端与版本 | vLLM / llama.cpp 行为不同 | vLLM 包版本号、llama.cpp build 号 |
| 端口 | 复现时最容易忘 | `8000` / `9931` |
| 上下文长度 | 与 `max_gen_toks` 必须匹配 | `--max-model-len 40960` / `-c 40960` |
| prompt 模板 | 影响分数最大的单一因素 | `--apply_chat_template`（默认模板）/ 指定模板名 |
| few-shot | AIME25 官方 0；GPQA n_shot 必须显式 | `0` / `5` |
| 温度 / top_p | LCB 榜单口径是 0.2 / 0.95 | `0.2` / `0.95` |
| 指标名 | GPQA 的 `acc` ≠ `cot` 的 `exact_match` | `prompt_level_strict_acc` |
| harness 与版本 | 同一 harness 不同版本行为会变 | `lm_eval 0.x` / `lcb_runner <commit>` |
| 任务名 | GPQA 有 15 个变体 | `gpqa_diamond_cot_zeroshot` |
| LCB 版本与窗口 | 题量随窗口变化 | `release_v6` + `2024-08-01~2025-05-01` |
| 日期 | 服务端/数据集都会漂移 | `2025-06-01` |
| 产物路径 | 便于复算 | `results/aime25_vllm.json` |

最小可用记录（如果嫌字段多，至少这 6 项）：**模型 + 量化 + 服务端与上下文 + few-shot + 温度 + 任务名**。

### 9.2 哪些数字不可直接横向比较

这是本文最容易被无视、但代价最高的一节。以下五类差异，**任何一类不同就不该并列比较**：

1. **不同 harness**。只写"AIME25 60 分"没有意义 —— lm-eval 的 `exact_match` 与某些自研脚本的"包含答案即算对"是两套判定。
2. **不同 shot 数**。AIME25 官方是 **0-shot**（`num_fewshot: 0`）；GPQA 的 `n_shot` 变体要显式 `--num_fewshot N`。0-shot 与 8-shot 不可并列。
3. **不同解码参数**。LCB 榜单口径是 `n=10`、`temperature=0.2`；`temperature=0.7` 的 pass@1 与它不可比。
4. **不同题目窗口**。LCB 的 1055（release_v6 全量）与 454（榜单窗口 2024-08-01~2025-05-01）是两个数字。AIME25 也有"30 题全量"与"只看 AIME I 15 题"的差别。
5. **不同指标**。GPQA 的 `acc` / `acc_norm` / `exact_match` 三者不可互换；IFEval 的 4 个指标不可互换；AIME25 的 `exact_match` 与"pass@k 风格"不可互换。

另外两条容易忽略的：

- **不同上下文长度导致的不同截断率**。AIME25 的 `max_gen_toks` 是 32768，上下文不够时分数会**系统性**偏低。
- **不同量化**（同一模型的 FP16 与 4-bit）—— 严格说不算"不同基准"，但必须在表里注明，否则读者会误以为是同一配置的波动。

**报分的最小合规格式**（建议照此写）：

```
AIME25: 53.3% (exact_match, 30 题, 0-shot, temp=0.0?)
  模型=Qwen3-32B-AWQ, 服务=vLLM 8000, max-model-len=40960, 模板=默认 chat template
  harness=lm_eval x.y, task=aime25
```

> ⚠️ 未实测/待验证：上例里的 `53.3%` 只是格式示例，**不是任何模型的实测分数**，切勿引用。

---

## 10. 全流程复现清单

按顺序执行，每步打勾。这份清单把前面 9 章压成 25 条可执行动作。

- [ ] 1. 确认 GPU 与显存：`nvidia-smi`，记下可用卡数与显存
- [ ] 2. 建独立 venv，装 `pip install "lm_eval[api]"`，记录 `lm_eval --version`
- [ ] 3. clone LiveCodeBench 仓库到独立目录，记录 commit hash
- [ ] 4. 启动服务：vLLM `vllm serve ... --served-model-name <SERVED_NAME>` 或 llama.cpp `./llama-server ... -a <SERVED_NAME>`
- [ ] 5. 记下实际端口（vLLM 默认 8000；llama.cpp 默认 **9931**）
- [ ] 6. `curl /v1/models` 确认模型名与 `<SERVED_NAME>` 完全一致
- [ ] 7. `curl /v1/chat/completions` 确认模型能返回文本
- [ ] 8. `curl /v1/completions` + `logprobs` 确认 logprobs 格式（旧 `token_logprobs` / 新 `logprobs.content` / 无）
- [ ] 9. `curl /tokenizer_info` 记录 HTTP 状态码（vLLM 应有，llama.cpp 会 404）
- [ ] 10. 决定 backend：llama.cpp → `gguf`；vLLM 且需 MCQ → `local-completions`；纯生成 → `local-chat-completions`
- [ ] 11. 冒烟测试 A（生成通路）：`--tasks gsm8k --limit 20`
- [ ] 12. 冒烟测试 B（logprobs 通路）：`--tasks hellaswag --limit 20`（llama.cpp 用 `--model gguf`）
- [ ] 13. 检查冒烟结果不是随机水平、不是空输出、不是全截断
- [ ] 14. 跑 AIME25：确认 `max-model-len` ≥ prompt + 32768，`timeout` 已调大
- [ ] 15. 跑 IFEval：确认 `num_fewshot 0`，`max_gen_toks 1280` 截断已理解
- [ ] 16. 处理 GPQA 权限：同意 gated 条款、导出 `HF_TOKEN`
- [ ] 17. 跑 GPQA Diamond：chat 端点走 `gpqa_diamond_cot_zeroshot`；要 `acc` 走 `zeroshot` + `gguf`/`local-completions`
- [ ] 18. 抽查每项结果的 `resps` 3–5 条，确认不是截断/格式问题
- [ ] 19. 给 `lm_styles.py` 打补丁，设 `OPENAI_KEY` / `OPENAI_BASE_URL`，跑 LCB 1 题 1 样本验证通路
- [ ] 20. 跑 LCB 正式评测：`--release_version release_v6 --n 10 --temperature 0.2 --evaluate`
- [ ] 21. 需要全测试集时加 `--not_fast` 重跑，并记录是否使用
- [ ] 22. 需要榜单口径时用 `--start_date 2024-08-01 --end_date 2025-05-01` 重算
- [ ] 23. 汇总：把每项结果按 9.1 的模板填进结果表
- [ ] 24. 归档产物：`output/`、`cache/`、`<OUT_DIR>/*.json` 一并留存
- [ ] 25. 写清"不可比项"：服务端版本、量化、shot、温度、窗口、指标名

---

## 11. 参考来源

### lm-evaluation-harness

- 仓库与文档（README、`docs/API_guide.md`、`docs/interface.md`、`lm_eval/models/openai_completions.py`、`lm_eval/utils.py`、`lm_eval/tasks/gpqa/`、`lm_eval/tasks/ifeval/`）：<https://github.com/EleutherAI/lm-evaluation-harness>
- 本文引用的行号（README 15/182-190/605-609/635、API_guide 32-33、interface 81/102-104、openai_completions.py 19-20/115-117/173-177/209/250-253、utils.py 849-912）均指该仓库对应文件

### LiveCodeBench

- 仓库（README、`lcb_runner/runner/main.py`、`parser.py`、`runner_utils.py`、`oai_runner.py`、`vllm_runner.py`、`lcb_runner/lm_styles.py`、`lcb_runner/utils/scenarios.py`、`lcb_runner/utils/path_utils.py`、`lcb_runner/evaluation/compute_scores.py`）：<https://github.com/LiveCodeBench/LiveCodeBench>
- README 原文（评测命令、Dataset Versions）：<https://raw.githubusercontent.com/LiveCodeBench/LiveCodeBench/main/README.md>
- `lcb_runner/runner` 目录清单：<https://api.github.com/repos/LiveCodeBench/LiveCodeBench/contents/lcb_runner/runner>

### GPQA

- 论文摘要页：<https://arxiv.org/abs/2311.12022>
- 论文 HTML（Table 2 与 Diamond 定义）：<https://arxiv.org/html/2311.12022v1>
- 官方代码仓库（MIT；README 含 `dataset.zip` 密码 `deserted-untie-orchid`）：<https://github.com/idavidrein/gpqa>
- HF 数据集（gated，cc-by-4.0）：<https://huggingface.co/datasets/idavidrein/gpqa>

### IFEval

- 论文：<https://arxiv.org/abs/2311.07911>
- 官方实现（`google-research/google-research` 下的 `instruction_following_eval`）：<https://github.com/google-research/google-research>
- HF 数据集（lm-eval 用 `test_split: train`）：<https://huggingface.co/datasets/google/IFEval>

### AIME 2025 数据源

- 主推数据集 `math-ai/aime25`（apache-2.0）：<https://huggingface.co/datasets/math-ai/aime25>
- raw `test.jsonl`（实测 30 行）：<https://huggingface.co/datasets/math-ai/aime25/resolve/main/test.jsonl>
- 备选 `MathArena/aime_2025`（cc-by-nc-sa-4.0）：<https://huggingface.co/datasets/MathArena/aime_2025>
- 备选 `yentinglin/aime_2025`（含 `solution`，无 license 标签）：<https://huggingface.co/datasets/yentinglin/aime_2025>
- 备选 `opencompass/AIME2025`（拆 I/II，mit）：<https://huggingface.co/datasets/opencompass/AIME2025>
- `Maxwell-Jia/AIME_2024`（**注意：`AIME_2025` 不存在**）：<https://huggingface.co/datasets/Maxwell-Jia/AIME_2024>
- AIME 赛制（两场各 15 题、答案 0–999）：<https://en.wikipedia.org/wiki/American_Invitational_Mathematics_Examination>

### vLLM

- CLI Reference（`vllm serve` 参数）：<https://docs.vllm.ai/en/latest/cli/serve/>
- Quickstart（默认 `http://localhost:8000`、`VLLM_API_KEY`）：<https://docs.vllm.ai/en/latest/getting_started/quickstart.html>
- Online Serving / 端点清单（`/tokenize`、`/detokenize`、`/tokenizer_info`）：<https://docs.vllm.ai/en/latest/serving/online_serving/>

### llama.cpp

- 仓库：<https://github.com/ggml-org/llama.cpp>
- `llama-server` README（默认 `127.0.0.1:9931`、参数表、端点）：<https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md>

### 数据集平台

- Hugging Face 数据集 API（用于核对 downloads / license / lastModified）：<https://huggingface.co/api/datasets/math-ai/aime25>

---

## 附录 A：`lm_styles.py` 补丁完整示例

这个附录把 8.4 路径 A 展开成"照着改就能跑"的形态。**核心约束**：`LanguageModelList` 里 `model_name`（第一字段）必须与 `--model` 完全一致；`model_repr`（第二字段）决定 `output/` 下的目录名。

### A.1 改之前先看清现状

```bash
cd LiveCodeBench
# 看注册表末尾的 store 定义（确认它是 dict 推导）
grep -n "LanguageModelStore" lcb_runner/lm_styles.py

# 看现有 OpenAIChat 条目长什么样（照抄它的字段顺序）
grep -n "LMStyle.OpenAIChat" lcb_runner/lm_styles.py | head -20
```

### A.2 补丁（新增一个本地服务条目）

```python
# 文件：lcb_runner/lm_styles.py
# 位置：LanguageModelList 列表内部，与其它 LanguageModel(...) 条目并列

LanguageModelList: list[LanguageModel] = [
    # ===== 原有条目全部保留，不要改动 =====

    # ===== 新增：本地 vLLM / llama.cpp 服务 =====
    LanguageModel(
        "<SERVED_NAME>",        # ① model_name：必须 == --model 传的字符串
                                #    并且要与服务端 --served-model-name / -a 对齐
        "<MODEL_REPR>",         # ② model_repr：产物目录名，如 QWEN3-32B-LOCAL
        LMStyle.OpenAIChat,     # ③ 让 build_runner 分派到 OpenAIRunner
        # ④ 其余字段（上下文长度、发布方等）照抄邻近条目；
        #    ⚠️ 未实测/待验证：本文件未逐字段考据构造签名，
        #    请务必以同文件中现存条目为模板，不要凭空新增参数名。
    ),
]
```

### A.3 三个必须一次性对齐的值

| 位置 | 值 | 对齐对象 |
|---|---|---|
| `lm_styles.py` 第 1 字段 | `<SERVED_NAME>` | `--model <SERVED_NAME>` |
| vLLM `--served-model-name` 或 llama.cpp `-a` | `<SERVED_NAME>` | 同一个字符串 |
| `--model` 实际传参 | `<SERVED_NAME>` | 同上 |

为什么必须三者一致：`oai_runner.py` 的 `client_kwargs` 里是 `"model": args.model`，这个字符串会**原样发给服务端**；服务端若找不到同名模型会直接报错。

### A.4 环境变量与验证

```bash
export OPENAI_KEY=<API_KEY>                      # oai_runner.py 只读这个做认证
export OPENAI_BASE_URL=http://127.0.0.1:<PORT>/v1   # 依赖 openai SDK 默认行为，官方未承诺

# 验证 1：只跑 1 题 1 样本
python -m lcb_runner.runner.main \
  --model <SERVED_NAME> \
  --scenario codegeneration \
  --release_version release_v6 \
  --n 1 --temperature 0.2

# 验证 2：看产物是否真的有内容
ls -l output/<MODEL_REPR>/
python -c "import json;d=json.load(open('output/<MODEL_REPR>/codegeneration_1_0.2.json'));print(type(d), len(d))"
```

> ⚠️ 未实测/待验证：`OPENAI_KEY` 若为空字符串，某些 openai SDK 版本会在构造 client 时就抛错。服务端没开鉴权时也请填一个非空占位串。

### A.5 如果你不想改源码

`build_runner` 的兜底分支是 `VLLMRunner`（**离线 in-process**，不是 HTTP）。所以"不改 `lm_styles.py`"的唯一干净做法是走 8.5 的第 ⑦ 条（`--local_model_path`），代价是评测进程独占 GPU。

> 一个常见误区值得点明：写 `--model local/vllm/qwen3` 这类自定义字符串**不会**自动派发到你的服务，只会在 `LanguageModelStore` 里查不到而抛 `KeyError`。

---

## 附录 B：报错与现象速查表

| 症状（报错/现象原文或关键片段） | 最可能原因 | 处置 |
|---|---|---|
| `NotImplementedError: Loglikelihood is not supported for chat completions. Consider using the completions API instead.` | 用 `local-chat-completions` 跑了 `multiple_choice` / `loglikelihood` 任务 | 改 `--model local-completions`（base_url 写到 `/v1/completions`），或换 `generate_until` 变体（GPQA 用 `gpqa_diamond_cot_zeroshot`） |
| MCQ 任务跑完但 `acc` ≈ 0.25，`acc_norm` 却明显更高 | logprobs 格式不匹配或未返回，harness 静默得到异常分数 | 用 3.3 ③ 的 curl 确认格式；llama.cpp 改 `--model gguf`；vLLM 确认返回 `token_logprobs` |
| `Chat completions does not support batching. Defaulting to batch size 1.` | 你在 chat 后端设了 `batch_size > 1` | 正常提示，不用修；想提吞吐就调 `num_concurrent` |
| `KeyError: 'xxx'`（LCB，`main.py` 第一行） | `--model` 不在 `lm_styles.py` 的 `LanguageModelStore` 里 | 按附录 A 补条目；注意没有 `provider/model` 前缀派发 |
| LCB 报 404 / 连不上 `/v1/chat/completions` | `OPENAI_BASE_URL` 未设或形态不对（带不带 `/v1`） | 先试 `http://127.0.0.1:<PORT>/v1`，再试不带 `/v1`；⚠️ 未实测/待验证 |
| LCB 报 401 / 认证失败 | `OPENAI_KEY` 未设，或与服务端 `--api-key` 不一致 | `export OPENAI_KEY=<API_KEY>`，与 `--api-key` 完全相同 |
| `tokenizer` 加载失败 / `Can't load tokenizer` | `tokenizer=` 路径不存在；或 remote 探测失败后回退本地却没有可用 tokenizer | llama.cpp 必给 `tokenizer=<MODEL_DIR>`；vLLM 可试 `tokenizer_backend=remote` |
| `curl /tokenizer_info` 返回 404 | llama.cpp 不提供该端点（文档全文 0 命中） | 属预期；显式 `tokenizer_backend=huggingface` + `tokenizer=<MODEL_DIR>` |
| vLLM 启动 OOM | `--max-model-len` 太大 / `--gpu-memory-utilization` 太高 / 并发太大 | 降 `--max-model-len`、降 `--gpu-memory-utilization`、降 `--max-num-seqs`；或加 `--tensor-parallel-size` |
| llama.cpp 启动 OOM | `-c` 太大或 `-ngl all` 层数过多 | 降 `-c`，或 `-ngl` 给具体层数 |
| AIME25 分数异常低、`resps` 都是半截话 | 上下文不足（`max_gen_toks` 32768 放不下） | 提 `--max-model-len` / `-c`，并确认 `max_length` 也够 |
| IFEval 分数偏低、输出在中途断掉 | `max_gen_toks 1280` 用尽 | 先确认是截断；换更简洁模板；不要随意改 yaml |
| GPQA 报 401 / 403 / gated 相关错误 | 未同意 `idavidrein/gpqa` 的 gated 条款，或未导出 `HF_TOKEN` | 浏览器同意条款 → `export HF_TOKEN=<HF_TOKEN>` → 重试 |
| `math-ai/aime25` 加载失败、Dataset Viewer 打不开 | 该数据集 HF Viewer 不可用（owner 无存储配额） | 直接下 raw `test.jsonl`（见 2.2） |
| LCB `pass@1` 异常低（如 <1%）且其实模型会写代码 | ① `--timeout` 默认 6 秒太短 ② 输出没被识别成代码块 ③ 拿错版本/窗口 ④ `--not_fast` 未开 | 依次排查：加 `--timeout`；确认输出被包在 Python 代码块里；核对 `--release_version`；加 `--not_fast` |
| LCB 两次跑分差很多 | `--num_process_evaluate` 过大导致评测不稳定 | 按 README 建议降低该值或提高 `--timeout` |
| LCB 找不到 `output/` 目录 | 目录名是单数 `output/`，不是 `outputs/` | 看仓库根下的 `output/`；`cache/` 同理 |
| `lm_eval` 报 `unrecognized arguments: run` | 你的版本还没有子命令重构 | 用旧写法 `lm_eval --model ...` |
| `lm_eval run` 报未知参数（旧参数名） | 新版子命令 CLI 有变更 | 用 `lm_eval run --help` 核对；或退回旧写法 |
| `base_url` 配成 `.../v1` 但 404 | `local-completions` 要求写到 `/v1/completions` | 补全路径；`local-chat-completions` 则写到 `/v1/chat/completions` |
| `gguf` backend 404 | 把 `local-completions` 的 base_url 形态（带 `/v1/completions`）喂给了 `gguf` | `gguf` 的示例只写到 `host:port`，见 4.1 |

> ⚠️ 未实测/待验证：上表的"最可能原因"是按源码与文档推断的排查顺序，**不是逐条实机复现过的报错映射**。真遇到报错时，请以完整 traceback 为准。

