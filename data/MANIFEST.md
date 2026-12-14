# 数据清单（MANIFEST）

- 生成时间：`2026-12-14T12:23:09Z`
- 生成方式：`scripts/prepare_data.py`
- HF_HOME：`/Users/ydl/iohub/few-env-eval/data/hf-cache`
- 版本：python `3.10.20` / datasets `5.2.0` / huggingface_hub `2.7.0`
- 合计：**4 个数据集，4.2 GiB**

> `data/` 整体不入库（见 `.gitignore`），只有本文件与 `MANIFEST.json` 入库，以便 review 时核对 commit sha 与文件指纹。

| 数据集 | HF repo | commit sha | license | 文件数 | 总大小 | 行数合计 |
| --- | --- | --- | --- | --- | --- | --- |
| `aime25` | [`math-ai/aime25`](https://huggingface.co/datasets/math-ai/aime25) | `563bb8404243` | apache-2.0 | 4 | 29.8 KiB | 30 |
| `gpqa` | [`idavidrein/gpqa`](https://huggingface.co/datasets/idavidrein/gpqa) | `83022cefff93` | cc-by-4.0 | 8 | 8.3 MiB | 1252 |
| `ifeval` | [`google/IFEval`](https://huggingface.co/datasets/google/IFEval) | `966cd89545d6` | apache-2.0 | 3 | 209.9 KiB | 541 |
| `livecodebench_v6` | [`livecodebench/code_generation_lite`](https://huggingface.co/datasets/livecodebench/code_generation_lite) | `0fe84c3912ea` | cc | 9 | 4.2 GiB | 1055 |

## 逐文件明细

### `aime25` — AIME 2025，raw jsonl（Dataset Viewer 不可用）

- commit：`563bb8404243c5f09de6ec262f2db674fe5bce9b`
- 本地目录：`data/raw/aime25`
- 抓取时间：`2026-12-14T12:22:53Z`

| 文件 | 大小 | 行数 | sha256 |
| --- | --- | --- | --- |
| `.gitattributes` | 2.4 KiB | - | `e7a120ab07b1bc5b486be249e9fc6c83d59448d0093e1dfebe95d1566d9cafc0` |
| `LICENSE` | 11.1 KiB | - | `498cdc89653a01fca77c90c94f5deb526398a1d4c0f8b54f0fdb93827dd011a9` |
| `README.md` | 878 B | - | `ea8589560f464f85305edd22e4f5033759561af8040aa59d8b2759b606489c10` |
| `test.jsonl` | 15.4 KiB | 30 | `b4e273c02d3e7fe1b74b59eae768fc8230bfb0f79539890cb56f4361caac0331` |

### `gpqa` — GPQA（gated，需 HF_TOKEN），下载 4 个 csv 全量做审计

- commit：`83022cefff930aea54f654c0b282e74b9eeda5c6`
- 本地目录：`data/raw/gpqa`
- 抓取时间：`2026-12-14T12:22:58Z`

| 文件 | 大小 | 行数 | sha256 |
| --- | --- | --- | --- |
| `.gitattributes` | 2.3 KiB | - | `f4e703ea6e44bbebe53aceed2a89c11e40b88b7ae130c480c89860ab805ffc8f` |
| `README.md` | 3.1 KiB | - | `438b45222c5148b48c9b009014bada9403a965b143ccb3467e6799b876164578` |
| `eval.yaml` | 1.5 KiB | - | `82e7893b8abdc07245521c9bac204fb802d21054e184bacdae49111d42780a29` |
| `license.txt` | 241 B | - | `c4591c2eba3382b05a60e8437b7f67cc428539acbd7081d3ffe3fa55a98132db` |
| `gpqa_diamond.csv` | 1.3 MiB | 198 | `41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305` |
| `gpqa_main.csv` | 3.1 MiB | 448 | `acdeeac8f622267f2cd727d7d474202ea08dec80f7d3c3593b3ef8644f19b8e3` |
| `gpqa_extended.csv` | 3.9 MiB | 546 | `0926ee24949d02ed6748eb75a2611546c34479e30ddc42efd01d6f1681aaa48a` |
| `gpqa_experts.csv` | 26.0 KiB | 60 | `ed1c6864ddfe4c8aaf67b665d9901d36ec4fa8c09f08c5c4e5509865bc41a672` |

### `ifeval` — IFEval（lm-eval 用 test_split: train）

- commit：`966cd89545d6b6acfd7638bc708b98261ca58e84`
- 本地目录：`data/raw/ifeval`
- 抓取时间：`2026-12-14T12:23:01Z`

| 文件 | 大小 | 行数 | sha256 |
| --- | --- | --- | --- |
| `.gitattributes` | 2.3 KiB | - | `f4e703ea6e44bbebe53aceed2a89c11e40b88b7ae130c480c89860ab805ffc8f` |
| `README.md` | 5.4 KiB | - | `c3e2d7da8286ae27649f526e3153cc72f071c21a6a7702d06f09cef5f9c114f1` |
| `ifeval_input_data.jsonl` | 202.3 KiB | 541 | `6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2` |

### `livecodebench_v6` — LiveCodeBench release_v6（只做数据，不 clone GitHub 仓库）

- commit：`0fe84c3912ea0c4d4a78037083943e8f0c4dd505`
- 本地目录：`data/raw/livecodebench_v6`
- 抓取时间：`2026-12-14T12:23:09Z`
- LiveCodeBench release：`release_v6`（文件清单由 `code_generation_lite.py` 的 `ALLOWED_FILES` 解析得到）

| 文件 | 大小 | 行数 | sha256 |
| --- | --- | --- | --- |
| `.gitattributes` | 2.5 KiB | - | `15c0076a2875434dfb2078bcc5e1deeb9472ca4ee12ded40f3a9c8f9d38efea5` |
| `README.md` | 3.3 KiB | - | `fbf0df23c9fb430778f037691bd191ece41d49373c0695151d87549b6f45d809` |
| `code_generation_lite.py` | 4.9 KiB | - | `973e37989fed0f069c8246776e918d0d96600d64a3730cd6242dd76bccf2f7bb` |
| `test.jsonl` | 1.2 GiB | 400 | `2bd02b38beb48e8c46b5b9987095d999ff38cd8efc255ea5d58974317c48f63f` |
| `test2.jsonl` | 680.3 MiB | 111 | `095df7c5daf15f882c51a9deb84085cff1e073495a5dbcf95015a564d485f3a3` |
| `test3.jsonl` | 594.5 MiB | 101 | `28ed26cc83363ce3f1fe2d5fad9f8393077beb1907b167a31bd3b32f80801b79` |
| `test4.jsonl` | 1.1 GiB | 101 | `d711138ddaebfcf5f8ec6a4283ee677298c0f5c5d374a235af92aaf0584510da` |
| `test5.jsonl` | 531.9 MiB | 167 | `7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214` |
| `test6.jsonl` | 128.1 MiB | 175 | `bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5` |

