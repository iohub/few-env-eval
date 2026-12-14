#!/usr/bin/env python
"""把四项基准（AIME25 / GPQA Diamond / IFEval / LiveCodeBench v6）的数据
幂等下载到 **项目内** 目录，并生成 data/MANIFEST.json + data/MANIFEST.md。

产出布局::

    data/
      hf-cache/                     # HF_HOME（hub/ + datasets/），不污染 ~/.cache
      raw/
        aime25/                     # 原始快照（审计 / 离线重放用）
        gpqa/
        ifeval/
        livecodebench_v6/
      nltk_data/                    # NLTK_DATA：tokenizers/punkt + punkt_tab（IFEval 打分依赖）
        SOURCES.json                # 来源 URL / 字节数 / sha256
      MANIFEST.json                 # 机器可读
      MANIFEST.md                   # 人可读表格

设计要点
--------
* 幂等：目标文件已存在且 sha256 与上次 MANIFEST 记录一致 → 跳过下载。
* 审计：每个数据集记录 HF repo id、commit sha、文件清单与字节数、下载时间。
* 离线：``--offline`` 只校验本地已有快照，不发起任何网络请求。
* LCB 的文件映射 **不写死**：先取 HF 上的 ``code_generation_lite.py``，用 ast
  解析其中的 ``ALLOWED_FILES`` 字典，再据此决定下载哪几个 ``test*.jsonl``。

用法::

    envs/venv-lmeval/bin/python scripts/prepare_data.py            # 联网下载
    envs/venv-lmeval/bin/python scripts/prepare_data.py --offline  # 只校验本地
    envs/venv-lmeval/bin/python scripts/prepare_data.py --lcb-release release_v6
    envs/venv-lmeval/bin/python scripts/prepare_data.py --only ifeval --skip-nltk

除四个 HF 数据集外，还会把 IFEval **打分**阶段需要的 NLTK 数据
（``punkt`` + ``punkt_tab``）装到 ``data/nltk_data/``：用 urllib 直接取
nltk_data 官方仓库的 zip 并本地解压，解压后强制 ``chmod go-w``——
nltk >= 3.10 会拒绝读取 group/other 可写的数据目录。
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_JSON = DATA_DIR / "MANIFEST.json"
MANIFEST_MD = DATA_DIR / "MANIFEST.md"


# --------------------------------------------------------------------------
# 必须在 import huggingface_hub / datasets 之前固定缓存位置
# --------------------------------------------------------------------------
def _bootstrap_hf_env() -> None:
    hf_home = Path(os.environ.get("HF_HOME") or (DATA_DIR / "hf-cache"))
    os.environ["HF_HOME"] = str(hf_home)
    os.environ.setdefault("HF_HUB_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(hf_home / "datasets"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    for sub in ("hub", "datasets"):
        (hf_home / sub).mkdir(parents=True, exist_ok=True)


_bootstrap_hf_env()

# noqa: E402 —— 导入必须晚于 _bootstrap_hf_env()
import huggingface_hub  # noqa: E402
import datasets  # noqa: E402

LCB_SCRIPT_NAME = "code_generation_lite.py"
DEFAULT_LCB_RELEASE = "release_v6"

# --------------------------------------------------------------------------
# NLTK 数据（IFEval **打分**阶段的依赖，与 HF 数据集无关）
# --------------------------------------------------------------------------
# lm_eval/tasks/ifeval/instructions_util.py 里两处要用 nltk：
#   * import 期间（模块顶层第 52 行）就调 nltk.data.find("tokenizers/punkt_tab")，
#     找不到会执行 nltk.download("punkt_tab")——断网机器上直接抛错；
#   * 打分函数 count_sentences() 用 nltk.data.load("nltk:tokenizers/punkt/english.pickle")。
# 因此两份数据都要预置到项目内。官方 zip 顶层就是 punkt/ 与 punkt_tab/，
# 解压到 <NLTK_DATA>/tokenizers/ 即 nltk 要求的标准布局，**不需要**再挪一层。
NLTK_DATA_DIR = DATA_DIR / "nltk_data"
NLTK_DATA_SOURCES = NLTK_DATA_DIR / "SOURCES.json"  # 默认位置；实际写到 <NLTK_DATA>/SOURCES.json

NLTK_PACKAGES: list[dict] = [
    {
        "name": "punkt",
        "url": "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt.zip",
        "check_files": ["english.pickle", "PY3/english.pickle"],
        "why": "打分时 nltk.data.load('nltk:tokenizers/punkt/english.pickle') 需要",
    },
    {
        "name": "punkt_tab",
        "url": "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt_tab.zip",
        "check_files": [
            "english/abbrev_types.txt",
            "english/collocations.tab",
            "english/sent_starters.txt",
            "english/ortho_context.tab",
        ],
        "why": "instructions_util 在 import 阶段就 nltk.data.find('tokenizers/punkt_tab')（nltk>=3.9 的新切分数据）",
    },
]

# harness（lm-eval）真正会用到的数据集：需要额外预热 datasets 的 arrow 缓存，
# 这样 HF_HUB_OFFLINE=1 时 lm_eval 能直接从本地缓存取数。
DATASETS: list[dict] = [
    {
        "key": "aime25",
        "repo_id": "math-ai/aime25",
        "raw_subdir": "aime25",
        "note": "AIME 2025，raw jsonl（Dataset Viewer 不可用）",
        "explicit_files": [".gitattributes", "LICENSE", "README.md", "test.jsonl"],
        "harness_load": {"path": "math-ai/aime25", "name": None, "split": "test"},
    },
    {
        "key": "gpqa",
        "repo_id": "idavidrein/gpqa",
        "raw_subdir": "gpqa",
        "note": "GPQA（gated，需 HF_TOKEN），下载 4 个 csv 全量做审计",
        "explicit_files": [
            ".gitattributes",
            "README.md",
            "eval.yaml",
            "license.txt",
            "gpqa_diamond.csv",
            "gpqa_main.csv",
            "gpqa_extended.csv",
            "gpqa_experts.csv",
        ],
        # 注意：lm-eval 的 yaml 里写的是首字母大写的 "Idavidrein/gpqa"，
        # 为了让 datasets 缓存目录名与 harness 完全一致，此处沿用同样的写法。
        "harness_load": {"path": "Idavidrein/gpqa", "name": "gpqa_diamond", "split": "train"},
    },
    {
        "key": "ifeval",
        "repo_id": "google/IFEval",
        "raw_subdir": "ifeval",
        "note": "IFEval（lm-eval 用 test_split: train）",
        "explicit_files": [".gitattributes", "README.md", "ifeval_input_data.jsonl"],
        "harness_load": {"path": "google/IFEval", "name": None, "split": "train"},
    },
    {
        "key": "livecodebench_v6",
        "repo_id": "livecodebench/code_generation_lite",
        "raw_subdir": "livecodebench_v6",
        "note": "LiveCodeBench release_v6（只做数据，不 clone GitHub 仓库）",
        # 文件清单由 code_generation_lite.py 里的 ALLOWED_FILES 推导
        "derived_from_lcb_script": True,
        "explicit_files": [".gitattributes", "README.md", LCB_SCRIPT_NAME],
        "harness_load": None,  # datasets 5.x 已不支持 dataset script，无法也不需要用 load_dataset
    },
]


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def log(msg: str) -> None:
    print(msg, flush=True)


def human_bytes(n: int) -> str:
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{n} B"


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def count_lines(path: Path) -> int:
    """流式计数（不把文件读进内存）。"""
    n = 0
    with path.open("rb") as fh:
        for _ in fh:
            n += 1
    return n


def count_jsonl_rows(path: Path) -> int:
    """jsonl 行数，跳过空行。"""
    n = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                n += 1
    return n


def count_csv_rows(path: Path) -> int:
    """CSV 数据行数（不含表头）；用 csv 模块处理引号内换行。"""
    import csv

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            next(reader)  # header
        except StopIteration:
            return 0
        return sum(1 for _ in reader)


def file_rows(path: Path) -> int:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return count_jsonl_rows(path)
    if suffix == ".csv":
        return count_csv_rows(path)
    return count_lines(path)


def lcb_release_files(script_path: Path, version: str) -> list[str]:
    """从 code_generation_lite.py 的源码里解析 ALLOWED_FILES，取出版本对应的文件清单。

    用 ast 解析而不是执行脚本：脚本里是 datasets 的旧式 loading script，
    在 datasets 5.x 下已经无法执行。
    """
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if "ALLOWED_FILES" not in targets:
            continue
        mapping = ast.literal_eval(node.value)
        if version not in mapping:
            raise SystemExit(
                f"[ERR] {script_path} 的 ALLOWED_FILES 里没有 {version!r}，"
                f"可用版本：{sorted(mapping)}"
            )
        return list(mapping[version])
    raise SystemExit(f"[ERR] 无法在 {script_path} 中找到 ALLOWED_FILES 定义")


def expected_files(spec: dict, lcb_release: str, offline: bool) -> list[str]:
    files = list(spec.get("explicit_files") or [])
    if spec.get("derived_from_lcb_script"):
        script = RAW_DIR / spec["raw_subdir"] / LCB_SCRIPT_NAME
        if script.exists():
            files += lcb_release_files(script, lcb_release)
        elif not offline:
            files += lcb_release_files(
                Path(_download_single(spec["repo_id"], LCB_SCRIPT_NAME, spec["raw_subdir"])),
                lcb_release,
            )
        else:
            raise SystemExit(
                f"[ERR] --offline 模式下缺少 {script}，无法推导 {lcb_release} 的文件清单。"
            )
    # 去重且保持顺序
    seen: set[str] = set()
    out = []
    for f in files:
        if f in seen:
            continue
        seen.add(f)
        out.append(f)
    return out


def _download_single(repo_id: str, filename: str, raw_subdir: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(RAW_DIR / raw_subdir),
    )


def previous_manifest() -> dict:
    if MANIFEST_JSON.exists():
        try:
            return json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


# --------------------------------------------------------------------------
# NLTK 数据：下载 / 解压 / 权限 / 幂等校验
# --------------------------------------------------------------------------
def nltk_data_root() -> Path:
    """NLTK 数据根目录：优先 ``$NLTK_DATA``（scripts/env.sh 设为项目内目录），
    否则退回 ``data/nltk_data``。"""
    return Path(os.environ.get("NLTK_DATA") or NLTK_DATA_DIR).expanduser()


def _rel(path: Path) -> str:
    """相对仓库根的展示路径；``NLTK_DATA`` 被指到仓库外时原样返回绝对路径。"""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def nltk_package_missing(root: Path, spec: dict) -> list[str]:
    """返回缺失（或 0 字节）的关键文件相对路径；空列表表示该包完整。"""
    base = root / "tokenizers" / spec["name"]
    lack = []
    for rel in spec["check_files"]:
        p = base / rel
        if not p.is_file() or p.stat().st_size == 0:
            lack.append(rel)
    return lack


def _normalize_permissions(path: Path) -> None:
    """把目录规范成 0755、文件 0644（去掉 group/other 写位）。

    为什么必须做：nltk_data 官方 zip 里 ``punkt/`` 目录记录的权限是 **0770**
    （group 可写）。nltk >= 3.10 的 ``pathsec`` 会拒绝读取「group/other 可写」的
    数据目录，警告 ``NLTK will not read data from '...' ... (chmod go-w)``，
    表现为 ``nltk.data.find('tokenizers/punkt')`` 最终 ``LookupError``。
    所以解压后必须 chmod，否则数据「看起来在」却用不了。
    """
    for dirpath, _dirnames, filenames in os.walk(path):
        try:
            os.chmod(dirpath, 0o755)
        except OSError:
            pass
        for name in filenames:
            try:
                os.chmod(os.path.join(dirpath, name), 0o644)
            except OSError:
                pass


def _install_nltk_package(spec: dict, root: Path) -> dict:
    """下载 zip → 校验 → 解压到临时目录 → 原子替换 → 规范化权限。"""
    tok_dir = root / "tokenizers"
    tok_dir.mkdir(parents=True, exist_ok=True)
    work = root / ".download"
    work.mkdir(parents=True, exist_ok=True)
    zip_path = work / f"{spec['name']}.zip"

    req = urllib.request.Request(
        spec["url"], headers={"User-Agent": "few-env-eval/prepare_data"}
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as resp, zip_path.open("wb") as fh:
        shutil.copyfileobj(resp, fh)
    size = zip_path.stat().st_size
    if not zipfile.is_zipfile(zip_path):
        raise SystemExit(
            f"[ERR] {spec['url']} 下载下来的不是 zip（{size} 字节）：{zip_path}；"
            "可能是被拦截/重定向到了错误页，请检查网络或换镜像。"
        )
    digest = sha256_of(zip_path)

    stage = work / spec["name"]
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.strip()]
        unsafe = [n for n in names if n.startswith("/") or ".." in Path(n).parts]
        if unsafe:
            raise SystemExit(f"[ERR] {zip_path} 含可疑路径（拒绝解压）：{unsafe[:3]}")
        tops = {n.split("/")[0] for n in names}
        if tops != {spec["name"]}:
            raise SystemExit(
                f"[ERR] {zip_path} 顶层目录是 {sorted(tops)}，期望只有 {spec['name']!r}；"
                "布局不标准，需人工确认后调整解压逻辑。"
            )
        zf.extractall(stage)

    target = tok_dir / spec["name"]
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(stage / spec["name"]), str(target))
    _normalize_permissions(target)

    lack = nltk_package_missing(root, spec)
    if lack:
        raise SystemExit(f"[ERR] {spec['name']} 解压后仍缺关键文件 {lack}（{target}）")
    log(f"   [net] {spec['name']:<9} {human_bytes(size):>10}  sha256={digest[:12]}…  "
        f"用时 {time.time() - t0:.1f}s  -> {_rel(target)}")
    return {
        "name": spec["name"],
        "url": spec["url"],
        "bytes": size,
        "sha256": digest,
        "installed_to": _rel(target),
    }


def prepare_nltk_data(args) -> None:
    """把 punkt / punkt_tab 装到项目内 ``data/nltk_data``（幂等）。

    * 已完整 → 只复核权限（go-w），不联网；
    * ``--offline`` 且不完整 → 打印缺失项 + 手工补救命令后 SystemExit(1)；
    * 联网且不完整 → 用 urllib 直接下 zip、本地解压、chmod。
    """
    root = nltk_data_root()
    names = " + ".join(s["name"] for s in NLTK_PACKAGES)
    log(f"\n== nltk_data  ({names})  — IFEval 打分依赖 ==")
    log(f"   NLTK_DATA -> {_rel(root)}")

    sources_json = root / "SOURCES.json"  # 跟着 NLTK_DATA 走，不写死在 data/nltk_data
    prev = {}
    if sources_json.exists():
        try:
            prev = {
                p["name"]: p
                for p in json.loads(sources_json.read_text(encoding="utf-8")).get("packages", [])
            }
        except (json.JSONDecodeError, KeyError, TypeError):
            prev = {}

    missing: list[tuple[dict, list[str]]] = []
    entries: list[dict] = []
    for spec in NLTK_PACKAGES:
        lack = nltk_package_missing(root, spec)
        if not lack:
            _normalize_permissions(root / "tokenizers" / spec["name"])
            old = prev.get(spec["name"], {})
            entries.append({
                "name": spec["name"],
                "url": spec["url"],
                "why": spec["why"],
                "bytes": old.get("bytes"),
                "sha256": old.get("sha256"),
                "installed_to": _rel(root / "tokenizers" / spec["name"]),
                "check_files": spec["check_files"],
                "action": "skip（已完整，仅复核权限）",
            })
            log(f"   [skip] {spec['name']:<9} 已完整（关键文件 {len(spec['check_files'])} 个齐全），仅复核权限")
            continue
        if args.offline:
            missing.append((spec, lack))
            log(f"   [miss] {spec['name']:<9} 不完整，缺 {lack}")
            continue
        entry = _install_nltk_package(spec, root)
        entry.update({
            "why": spec["why"],
            "check_files": spec["check_files"],
            "action": "download",
        })
        entries.append(entry)

    if missing:
        cmds = "\n".join(
            f"      curl -L -o /tmp/{spec['name']}.zip {spec['url']}" for spec, _ in missing
        )
        raise SystemExit(
            "[ERR] --offline 模式下 NLTK 数据不完整，IFEval 打分阶段会失败：\n"
            + "\n".join(f"      - {spec['name']}: 缺 {lack}" for spec, lack in missing)
            + f"\n   期望布局：{root}/tokenizers/{{punkt,punkt_tab}}/"
            + "\n   联网跑一次 `$FEW_PY scripts/prepare_data.py` 即可；或手动：\n"
            + cmds
            + f"\n      mkdir -p {root}/tokenizers && unzip -o /tmp/punkt.zip -d {root}/tokenizers"
            + f" && unzip -o /tmp/punkt_tab.zip -d {root}/tokenizers && chmod -R go-w {root}"
        )

    # 下载下来的 zip 只用于解压，装完就删，避免在项目里留 17 MB 中间产物
    work = root / ".download"
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
        log(f"   [clean] 删除临时目录 {_rel(work)}（zip 已解压，不再保留）")

    nltk_version = "unknown"
    try:
        import nltk  # noqa: PLC0415 — 只为记录版本，按需导入

        nltk_version = nltk.__version__
    except Exception:  # noqa: BLE001
        pass
    root.mkdir(parents=True, exist_ok=True)
    sources_json.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "nltk_data_root": str(root),
                "nltk_version": nltk_version,
                "why": "IFEval 打分：instructions_util 在 import 阶段找 punkt_tab，"
                       "count_sentences 用 punkt 的 english.pickle；缺失时 nltk.download 会联网失败",
                "packages": entries,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    log(f"   [OK] 记录来源 -> {_rel(sources_json)}")


# --------------------------------------------------------------------------
# 核心：下载一个数据集
# --------------------------------------------------------------------------
def prepare_one(spec: dict, args, prev: dict) -> dict:
    from huggingface_hub import HfApi, snapshot_download

    key = spec["key"]
    repo_id = spec["repo_id"]
    raw_dir = RAW_DIR / spec["raw_subdir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    files = expected_files(spec, args.lcb_release, args.offline)
    prev_entry = (prev.get("datasets") or {}).get(key) or {}

    log(f"\n== {key}  ({repo_id}) ==")
    log(f"   目标文件 {len(files)} 个 -> {raw_dir.relative_to(ROOT)}")

    # ---- 联网时先取远端元信息（commit sha / license / 每个文件的字节数）----
    info = None
    remote_sizes: dict[str, int | None] = {}
    if not args.offline:
        info = HfApi().dataset_info(
            repo_id, token=os.environ.get("HF_TOKEN") or None, files_metadata=True
        )
        remote_sizes = {
            s.rfilename: s.size for s in info.siblings if s.rfilename in set(files)
        }

    # ---- 幂等判断 ---------------------------------------------------------
    #   缺失（不存在或 0 字节）            -> 必须下载
    #   大小与 HF 元数据不一致（被截断）   -> 删掉重下
    #   本地齐全且大小一致                -> 跳过，只复算 sha256 入库
    local_size = {
        f: ((raw_dir / f).stat().st_size if (raw_dir / f).is_file() else None) for f in files
    }
    missing = [f for f in files if not local_size[f]]
    mismatched = [
        f
        for f in files
        if local_size[f] and remote_sizes.get(f) and local_size[f] != remote_sizes[f]
    ]
    need = [f for f in files if f in set(missing) | set(mismatched)]

    if need and args.offline:
        raise SystemExit(
            f"[ERR] --offline 模式下 {key} 有 {len(need)} 个文件缺失或被截断：{need[:5]}…；"
            "请先联网跑一次 prepare_data.py"
        )
    if need:
        for f in mismatched:
            log(f"   [fix] 大小不符，删除后重下：{f} "
                f"(本地 {local_size[f]} != 远端 {remote_sizes.get(f)})")
            (raw_dir / f).unlink(missing_ok=True)
        log(f"   [net] 需要下载 {len(need)}/{len(files)} 个文件：{need}")
        t0 = time.time()
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            allow_patterns=need,
            local_dir=str(raw_dir),
            token=os.environ.get("HF_TOKEN") or None,
            max_workers=2,
        )
        log(f"   [net] 完成，用时 {time.time() - t0:.1f}s")
        still = [f for f in need if not (raw_dir / f).is_file() or (raw_dir / f).stat().st_size == 0]
        if still:
            raise SystemExit(
                f"[ERR] {key} 下载后仍不完整：{still}。"
                "可手动用 curl -C - 从 https://huggingface.co/datasets/"
                f"{repo_id}/resolve/main/<file> 补齐后重跑（脚本会按大小校验）。"
            )
    else:
        if args.offline:
            log("   [skip] 全部文件已存在（离线模式，不再比对远端字节数），跳过下载")
        else:
            log("   [skip] 全部文件已存在且大小与 HF 元数据一致，跳过下载")

    # ---- 记录 commit sha / license ----------------------------------------
    if args.offline:
        commit_sha = prev_entry.get("sha")
        license_id = prev_entry.get("license")
        log(f"   [offline] 沿用上次记录的 commit sha：{commit_sha}")
    else:
        commit_sha = info.sha
        card = info.cardData or {}
        license_id = card.get("license")
        log(f"   [net] commit sha = {commit_sha}  license = {license_id}")

    # ---- 逐文件记录 -------------------------------------------------------
    file_entries = []
    total_rows = 0
    for f in files:
        p = raw_dir / f
        if not p.is_file():
            raise SystemExit(f"[ERR] {key}: 期望文件缺失 {p}")
        size = p.stat().st_size
        rows = file_rows(p) if p.suffix.lower() in {".jsonl", ".csv"} else None
        if rows is not None:
            total_rows += rows
        file_entries.append(
            {
                "path": f,
                "bytes": size,
                "remote_bytes": remote_sizes.get(f),
                "rows": rows,
                "sha256": sha256_of(p),
            }
        )
        log(f"   - {f:<24} {human_bytes(size):>10}  sha256={file_entries[-1]['sha256'][:12]}…"
            + (f"  rows={rows}" if rows is not None else ""))

    entry = {
        "key": key,
        "repo_id": repo_id,
        "repo_url": f"https://huggingface.co/datasets/{repo_id}",
        "sha": commit_sha,
        "license": license_id,
        "note": spec["note"],
        "raw_dir": str(raw_dir.relative_to(ROOT)),
        "files": file_entries,
        "rows_total": total_rows,
        "bytes_total": sum(f["bytes"] for f in file_entries),
        "prepared_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if spec.get("derived_from_lcb_script"):
        entry["lcb_release"] = args.lcb_release
    return entry


# --------------------------------------------------------------------------
# 预热 datasets 缓存（保证 HF_HUB_OFFLINE=1 时 lm_eval 能加载）
# --------------------------------------------------------------------------
def prime_datasets_cache(spec: dict, args) -> dict | None:
    load = spec.get("harness_load")
    if not load:
        return None
    if args.offline:
        log(f"   [offline] 跳过 datasets 缓存预热（{spec['key']}）")
        return None
    try:
        ds = datasets.load_dataset(
            load["path"],
            load["name"],
            split=load["split"],
            token=os.environ.get("HF_TOKEN") or None,
        )
    except Exception as exc:  # noqa: BLE001
        log(f"   [warn] datasets.load_dataset({load['path']}:{load['name']}) 失败："
            f"{type(exc).__name__}: {exc}")
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    log(f"   [cache] datasets.load_dataset({load['path']}"
        f"{':' + load['name'] if load['name'] else ''}, split={load['split']}) "
        f"-> {len(ds)} 行")
    return {"ok": True, "rows": len(ds)}


# --------------------------------------------------------------------------
# MANIFEST 输出
# --------------------------------------------------------------------------
def write_manifests(entries: list[dict], primed: dict, args) -> None:
    manifest = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "offline_run": bool(args.offline),
        "repo_root": str(ROOT),
        "hf_home": os.environ["HF_HOME"],
        "versions": {
            "python": sys.version.split()[0],
            "datasets": datasets.__version__,
            "huggingface_hub": huggingface_hub.__version__,
        },
        "lcb_release": args.lcb_release,
        "datasets": {e["key"]: e for e in entries},
        "datasets_cache_prime": primed,
    }
    MANIFEST_JSON.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    total_bytes = sum(e["bytes_total"] for e in entries)
    lines = [
        "# 数据清单（MANIFEST）",
        "",
        f"- 生成时间：`{manifest['generated_at']}`",
        f"- 生成方式：`scripts/prepare_data.py{'  --offline' if args.offline else ''}`",
        f"- HF_HOME：`{manifest['hf_home']}`",
        f"- 版本：python `{manifest['versions']['python']}` / "
        f"datasets `{manifest['versions']['datasets']}` / "
        f"huggingface_hub `{manifest['versions']['huggingface_hub']}`",
        f"- 合计：**{len(entries)} 个数据集，{human_bytes(total_bytes)}**",
        "",
        "> `data/` 整体不入库（见 `.gitignore`），只有本文件与 `MANIFEST.json` 入库，"
        "以便 review 时核对 commit sha 与文件指纹。",
        "",
        "| 数据集 | HF repo | commit sha | license | 文件数 | 总大小 | 行数合计 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for e in entries:
        rows = e["rows_total"] or "-"
        lines.append(
            f"| `{e['key']}` | [`{e['repo_id']}`]({e['repo_url']}) | "
            f"`{(e['sha'] or 'unknown')[:12]}` | {e['license'] or '-'} | "
            f"{len(e['files'])} | {human_bytes(e['bytes_total'])} | {rows} |"
        )
    lines += ["", "## 逐文件明细", ""]
    for e in entries:
        lines += [
            f"### `{e['key']}` — {e['note']}",
            "",
            f"- commit：`{e['sha']}`",
            f"- 本地目录：`{e['raw_dir']}`",
            f"- 抓取时间：`{e['prepared_at']}`",
        ]
        if e.get("lcb_release"):
            lines.append(f"- LiveCodeBench release：`{e['lcb_release']}`（文件清单由 "
                         f"`code_generation_lite.py` 的 `ALLOWED_FILES` 解析得到）")
        lines += ["", "| 文件 | 大小 | 行数 | sha256 |", "| --- | --- | --- | --- |"]
        for f in e["files"]:
            lines.append(
                f"| `{f['path']}` | {human_bytes(f['bytes'])} | "
                f"{f['rows'] if f['rows'] is not None else '-'} | `{f['sha256']}` |"
            )
        lines.append("")
    MANIFEST_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\n[OK] 写入 {MANIFEST_JSON.relative_to(ROOT)} 与 {MANIFEST_MD.relative_to(ROOT)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="只校验本地已有快照，不联网")
    ap.add_argument("--lcb-release", default=DEFAULT_LCB_RELEASE, help="LiveCodeBench 版本标签")
    ap.add_argument("--only", nargs="*", default=None, help="只处理指定的数据集 key")
    ap.add_argument("--skip-nltk", action="store_true", help="跳过 NLTK 数据（IFEval 打分依赖）准备")
    args = ap.parse_args()

    if args.offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    log(f"[env] HF_HOME={os.environ['HF_HOME']}")
    log(f"[env] python={sys.version.split()[0]}  datasets={datasets.__version__}  "
        f"huggingface_hub={huggingface_hub.__version__}")
    log(f"[env] offline={args.offline}  lcb_release={args.lcb_release}")
    if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
        log("[env] 提示：HF_TOKEN 未设置，GPQA 为 gated 数据集，下载可能返回 401/403")

    prev = previous_manifest()
    entries: list[dict] = []
    primed: dict = {}

    # NLTK 数据（IFEval 打分依赖）先做：体积小、纯 curl+unzip，失败要早暴露。
    if args.skip_nltk:
        log("\n== nltk_data == 已按 --skip-nltk 跳过")
    else:
        prepare_nltk_data(args)

    for spec in DATASETS:
        if args.only and spec["key"] not in args.only:
            continue
        entries.append(prepare_one(spec, args, prev))
        result = prime_datasets_cache(spec, args)
        if result is not None:
            primed[spec["key"]] = result

    # 只处理子集时，保留未处理数据集的旧条目
    if args.only:
        merged = dict(prev.get("datasets") or {})
        merged.update({e["key"]: e for e in entries})
        entries = [merged[k] for k in merged]

    write_manifests(entries, primed, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
