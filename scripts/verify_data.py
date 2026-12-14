#!/usr/bin/env python
"""校验 AIME25 / GPQA Diamond / IFEval / LiveCodeBench v6 的数据是否就绪。

分三层，全部打印**实测数字**，任一失败则退出码非 0：

1. 原始文件层：直接流式读 ``data/raw/`` 下的 jsonl / csv，核对行数、字段、取值域。
2. harness 层：用 lm-eval 自己的 ``tasks.get_task_dict`` 真正构建任务对象并读
   ``eval_docs``，证明评测框架能拿到数据（不加载任何模型）。
3. 打分依赖层：在 ``NLTK_DATA`` 指向 ``data/nltk_data``、``HF_HUB_OFFLINE=1``、
   ``HOME`` 指向临时目录的子进程里实测 IFEval 的打分链路——``nltk.data.find``
   命中项目内目录、``nltk.sent_tokenize``、``instructions_util.count_sentences``，
   并用真实样本跑官方 ``test_instruction_following_strict``。
4. 离线层：把上面几层放进 ``HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`` 的子进程里
   原样再跑一遍——这才是「数据已就绪」的判定标准。

用法::

    envs/venv-lmeval/bin/python scripts/verify_data.py              # 联网跑 + 自动离线复跑
    envs/venv-lmeval/bin/python scripts/verify_data.py --offline    # 只跑一遍（须自行设好离线变量）
    envs/venv-lmeval/bin/python scripts/verify_data.py --no-replay  # 跳过离线复跑
    envs/venv-lmeval/bin/python scripts/verify_data.py --nltk-probe # 只跑打分依赖自检（内部用）
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_JSON = DATA_DIR / "MANIFEST.json"
NLTK_DATA_DIR = DATA_DIR / "nltk_data"


# 必须在 import huggingface_hub / datasets 之前固定缓存位置
def _bootstrap_hf_env() -> None:
    hf_home = Path(os.environ.get("HF_HOME") or (DATA_DIR / "hf-cache"))
    os.environ["HF_HOME"] = str(hf_home)
    os.environ.setdefault("HF_HUB_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(hf_home / "datasets"))


_bootstrap_hf_env()


# --------------------------------------------------------------------------
# 报告器
# --------------------------------------------------------------------------
class Report:
    def __init__(self) -> None:
        self.results: list[tuple[str, str, bool, str]] = []
        self.section = ""

    def head(self, title: str) -> None:
        self.section = title
        print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")

    def info(self, msg: str) -> None:
        print(f"  · {msg}")

    def check(self, label: str, ok: bool, detail: str = "") -> bool:
        self.results.append((self.section, label, ok, detail))
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {label}" + (f"  → {detail}" if detail else ""))
        return ok

    @property
    def failed(self) -> list[tuple[str, str, bool, str]]:
        return [r for r in self.results if not r[2]]

    def summary(self) -> int:
        total = len(self.results)
        bad = len(self.failed)
        print(f"\n{'=' * 78}\n汇总：{total - bad}/{total} 项通过")
        if bad:
            print("失败项：")
            for sec, label, _, detail in self.failed:
                print(f"  - [{sec}] {label}" + (f"：{detail}" if detail else ""))
        print("=" * 78)
        return 0 if bad == 0 else 1


# --------------------------------------------------------------------------
# 通用工具
# --------------------------------------------------------------------------
def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"[ERR] {path}:{lineno} JSON 解析失败：{exc}") from exc


def manifest() -> dict:
    if not MANIFEST_JSON.exists():
        return {}
    try:
        return json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def require_file(rep: Report, path: Path) -> bool:
    if path.is_file():
        return True
    rep.check(f"文件存在：{path.relative_to(ROOT)}", False, "缺失，请先运行 scripts/prepare_data.py")
    return False


# --------------------------------------------------------------------------
# 1. AIME25
# --------------------------------------------------------------------------
def verify_aime25(rep: Report) -> None:
    rep.head("AIME25 — data/raw/aime25/test.jsonl")
    path = RAW_DIR / "aime25" / "test.jsonl"
    if not require_file(rep, path):
        return

    rows = 0
    fields_seen: Counter = Counter()
    answers: list[int] = []
    bad_answer: list[tuple[int, object]] = []
    ids: set = set()
    for obj in iter_jsonl(path):
        rows += 1
        fields_seen.update(obj.keys())
        ids.add(obj.get("id"))
        ans = obj.get("answer")
        try:
            value = int(str(ans).strip())
        except (TypeError, ValueError):
            bad_answer.append((rows, ans))
            continue
        answers.append(value)

    rep.info(f"字段名（并集）：{sorted(fields_seen)}")
    rep.check("行数 == 30", rows == 30, f"实测 {rows}")
    for field in ("problem", "answer", "id"):
        rep.check(f"字段包含 `{field}`", field in fields_seen,
                  f"出现 {fields_seen.get(field, 0)}/{rows} 行")
    rep.check("answer 全部可解析为整数", not bad_answer, f"异常 {len(bad_answer)} 行：{bad_answer[:3]}")
    if answers:
        lo, hi = min(answers), max(answers)
        rep.info(f"answer min={lo}  max={hi}  n={len(answers)}")
        rep.check("answer min == 16", lo == 16, f"实测 {lo}")
        rep.check("answer max == 907", hi == 907, f"实测 {hi}")
        out_of_range = [a for a in answers if not 0 <= a <= 999]
        rep.check("answer 全部落在 0..999", not out_of_range,
                  f"越界 {len(out_of_range)} 个：{out_of_range[:5]}")
    rep.info(f"唯一 id 数 = {len(ids)}（样例 {sorted(str(i) for i in ids)[:3]} …）")


# --------------------------------------------------------------------------
# 2. GPQA Diamond
# --------------------------------------------------------------------------
def verify_gpqa(rep: Report) -> None:
    rep.head("GPQA Diamond — data/raw/gpqa/gpqa_diamond.csv")
    path = RAW_DIR / "gpqa" / "gpqa_diamond.csv"
    if not require_file(rep, path):
        return

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            rep.check("文件非空", False, "CSV 为空")
            return
        rows = sum(1 for _ in reader)

    rep.info(f"列数 = {len(header)}")
    rep.info(f"前 16 列 = {header[:16]}")
    # lm-eval 的 tasks/gpqa/*/utils.py 直接用这几个带空格的原始列名
    need = ["Question", "Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3"]
    for col in need:
        rep.check(f"列包含 `{col}`", col in header,
                  "" if col in header else f"实际表头里没有；相近列：{[h for h in header if col.split()[0] in h][:6]}")
    rep.check("行数 == 198", rows == 198, f"实测 {rows}")
    # 注意：表头里还有 'Pre-Revision Correct Answer' 等修订前列，
    # harness 用的是不带前缀的那组；这里显式提示避免混淆。
    pre_rev = [h for h in header if h.startswith("Pre-Revision")]
    if pre_rev:
        rep.info(f"另有 {len(pre_rev)} 个 `Pre-Revision …` 修订前列，harness 不使用它们")
    rep.info("随机基线（4 选 1）≈ 25%，仅作注释，不参与断言")


# --------------------------------------------------------------------------
# 3. IFEval
# --------------------------------------------------------------------------
def verify_ifeval(rep: Report) -> None:
    rep.head("IFEval — data/raw/ifeval/ifeval_input_data.jsonl")
    path = RAW_DIR / "ifeval" / "ifeval_input_data.jsonl"
    if not require_file(rep, path):
        return

    rows = 0
    fields_seen: Counter = Counter()
    inst_ids: Counter = Counter()
    keys: set = set()
    for obj in iter_jsonl(path):
        rows += 1
        fields_seen.update(obj.keys())
        keys.add(obj.get("key"))
        for iid in obj.get("instruction_id_list") or []:
            inst_ids[iid] += 1

    rep.info(f"字段名（并集）：{sorted(fields_seen)}")
    rep.check("行数 == 541", rows == 541, f"实测 {rows}")
    for field in ("key", "prompt", "instruction_id_list", "kwargs"):
        rep.check(f"字段包含 `{field}`", field in fields_seen,
                  f"出现 {fields_seen.get(field, 0)}/{rows} 行")
    rep.check("key 唯一", len(keys) == rows, f"唯一 key {len(keys)} / 行数 {rows}")

    uniq = len(inst_ids)
    rep.info(f"instruction_id_list 唯一指令 ID 数 = {uniq}")
    rep.check("唯一指令 ID 数 == 25", uniq == 25, f"实测 {uniq}；明细见下")
    for iid, cnt in sorted(inst_ids.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"      {cnt:>4}  {iid}")


# --------------------------------------------------------------------------
# 4. LiveCodeBench release_v6
# --------------------------------------------------------------------------
def lcb_files() -> list[Path]:
    mf = manifest()
    entry = (mf.get("datasets") or {}).get("livecodebench_v6") or {}
    names = [f["path"] for f in entry.get("files", []) if str(f["path"]).endswith(".jsonl")]
    lcb_dir = RAW_DIR / "livecodebench_v6"
    if names:
        return [lcb_dir / n for n in names]
    return sorted(lcb_dir.glob("test*.jsonl"))


def verify_lcb(rep: Report) -> None:
    rep.head("LiveCodeBench release_v6 — data/raw/livecodebench_v6/test*.jsonl")
    files = lcb_files()
    if not files or not all(f.is_file() for f in files):
        rep.check("jsonl 文件齐全", False, f"实际找到 {[f.name for f in files if f.is_file()]}；"
                                          "请先运行 scripts/prepare_data.py")
        return
    rep.info(f"参与统计的文件（{len(files)} 个）：{[f.name for f in files]}")

    need_fields = [
        "question_title", "question_content", "platform", "question_id", "contest_id",
        "contest_date", "starter_code", "difficulty", "public_test_cases", "private_test_cases",
    ]
    total = 0
    difficulty: Counter = Counter()
    dates: list[str] = []
    missing_field_rows: Counter = Counter()
    per_file: list[tuple[str, int, str, str]] = []

    for f in files:
        n = 0
        file_dates: list[str] = []
        for obj in iter_jsonl(f):
            n += 1
            total += 1
            difficulty[str(obj.get("difficulty"))] += 1
            for field in need_fields:
                if field not in obj:
                    missing_field_rows[field] += 1
            cd = str(obj.get("contest_date") or "")[:10]
            if cd:
                dates.append(cd)
                file_dates.append(cd)
        per_file.append((f.name, n, min(file_dates) if file_dates else "-",
                         max(file_dates) if file_dates else "-"))

    for name, n, lo, hi in per_file:
        print(f"      {name:<14} {n:>5} 行   日期 {lo} … {hi}")

    rep.check("必备字段齐全", not missing_field_rows,
              f"缺失计数 {dict(missing_field_rows)}")
    rep.check("题目数 == 1055", total == 1055, f"实测 {total}")

    for level, expect in (("easy", 322), ("medium", 383), ("hard", 350)):
        got = difficulty.get(level, 0)
        rep.check(f"难度 {level} == {expect}", got == expect, f"实测 {got}")
    unknown = {k: v for k, v in difficulty.items() if k not in {"easy", "medium", "hard"}}
    rep.check("难度取值只有 easy/medium/hard", not unknown, f"额外取值 {unknown}")

    if dates:
        lo, hi = min(dates), max(dates)
        rep.info(f"contest_date 覆盖 {lo} … {hi}（共 {len(dates)} 条有日期）")
        rep.check("起始日期覆盖 2023-05", lo <= "2023-05-31", f"实测 min={lo}")
        rep.check("结束日期覆盖 2025-04", hi >= "2025-04-01", f"实测 max={hi}")
        rep.check("日期窗口不早于 2023-05 / 不晚于 2025-04",
                  lo >= "2023-05-01" and hi <= "2025-04-30",
                  f"实测 {lo} … {hi}")
        span = (date.fromisoformat(hi) - date.fromisoformat(lo)).days
        rep.info(f"时间跨度 = {span} 天")


# --------------------------------------------------------------------------
# 5. lm-eval harness 加载
# --------------------------------------------------------------------------
HARNESS_EXPECT = {
    "aime25": 30,
    "gpqa_diamond_zeroshot": 198,
    "gpqa_diamond_cot_zeroshot": 198,
    "ifeval": 541,
}


def verify_harness(rep: Report) -> None:
    rep.head("lm-eval harness 加载路径（不加载模型，只构建 Task 并读 eval_docs）")
    import lm_eval

    rep.info(f"lm_eval {getattr(lm_eval, '__version__', '?')} @ {Path(lm_eval.__file__).parent}")
    from lm_eval import tasks

    for name, expected in HARNESS_EXPECT.items():
        try:
            built = tasks.get_task_dict([name])
        except Exception as exc:  # noqa: BLE001
            rep.check(f"{name} 可构建", False, f"{type(exc).__name__}: {exc}")
            print("\n" + "-" * 78)
            print(f"[原始报错] get_task_dict([{name!r}]) 抛出：{type(exc).__name__}: {exc}")
            print("-" * 78)
            continue
        task = built.get(name)
        if task is None:  # 配置名可能是嵌套结构
            task = next(iter(built.values())) if built else None
        if task is None:
            rep.check(f"{name} 可构建", False, f"get_task_dict 返回 {list(built)}")
            continue
        n = len(task.eval_docs)
        rep.check(f"{name} eval_docs == {expected}", n == expected, f"实测 {n}")
        # 抽样确认关键字段真的到位（证明确实读到了数据而不是空壳）
        docs = task.eval_docs
        if n:
            sample = docs[0]
            wanted = {
                "aime25": ["problem", "answer"],
                "gpqa_diamond_zeroshot": ["choice1", "choice2", "choice3", "choice4", "answer"],
                "gpqa_diamond_cot_zeroshot": ["choice1", "choice2", "choice3", "choice4", "answer"],
                "ifeval": ["key", "prompt", "instruction_id_list", "kwargs"],
            }[name]
            present = [w for w in wanted if w in sample]
            rep.check(f"{name} 首条样本含字段 {wanted}", len(present) == len(wanted),
                      f"实际含 {present}")


# --------------------------------------------------------------------------
# 6. IFEval 打分依赖：NLTK punkt / punkt_tab（子进程自检）
# --------------------------------------------------------------------------
# lm_eval/tasks/ifeval/instructions_util.py 有两处硬依赖 nltk 数据：
#   * import 阶段就 nltk.data.find("tokenizers/punkt_tab")，缺失则 nltk.download()；
#   * count_sentences() 用 nltk.data.load("nltk:tokenizers/punkt/english.pickle")。
# 这里在「NLTK_DATA 指向项目内 + HF_HUB_OFFLINE=1 + HOME 隔离」的子进程里实测，
# 证明**打分路径**（而不是「文件能 find」）离线可跑。
NLTK_PROBE_TEXT = "Hello world. This is a test! Does it work?"
NLTK_PROBE_EXPECT = ["Hello world.", "This is a test!", "Does it work?"]
NLTK_ABC_TEXT = "a. b. c."
# 真实数据集行 key=1174 含 length_constraints:number_sentences(less than 6)，
# 用它跑官方 strict 打分：3 句必须判 True，6 句必须判 False（证明判定真的在跑）。
NLTK_GOOD_RESPONSE = "First sentence. Second sentence. Third sentence."
NLTK_BAD_RESPONSE = (
    "First sentence. Second sentence. Third sentence. "
    "Fourth sentence. Fifth sentence. Sixth sentence."
)


def nltk_probe_main() -> int:
    """子进程入口（``--nltk-probe``）：只依赖 NLTK_DATA + 断网变量跑打分链路自检。

    输出协议：一行一个 ``NLTK|<check>|<value>``，父进程 ``verify_ifeval_deps``
    解析这些标记做断言；任何一步抛异常都会记录并让退出码为 1。
    """
    failures: list[str] = []

    # nltk.data.path 在 import nltk 时就固定了，所以 NLTK_DATA 必须在导入之前设好。
    # 父进程总是显式传 NLTK_DATA；这里补默认值，方便手工单跑 --nltk-probe。
    if not os.environ.get("NLTK_DATA"):
        os.environ["NLTK_DATA"] = str(NLTK_DATA_DIR)

    def emit(check: str, value: object) -> None:
        text = str(value).replace("\n", "\\n").replace("|", "¦")
        print(f"NLTK|{check}|{text}", flush=True)

    def run(check: str, fn):
        try:
            value = fn()
        except BaseException as exc:  # noqa: BLE001 — 子进程要尽量多带信息回去
            failures.append(f"{check}: {type(exc).__name__}: {exc}")
            emit(check, f"ERROR {type(exc).__name__}: {exc}")
            return None
        emit(check, value)
        return value

    import nltk

    emit("python", sys.version.split()[0])
    emit("nltk_version", nltk.__version__)
    emit("NLTK_DATA", os.environ.get("NLTK_DATA", "<unset>"))
    emit("HOME", os.environ.get("HOME", "<unset>"))
    emit("HF_HUB_OFFLINE", os.environ.get("HF_HUB_OFFLINE", "<unset>"))
    emit("nltk_data_path", ";".join(nltk.data.path))

    run("find_punkt_tab", lambda: nltk.data.find("tokenizers/punkt_tab"))
    run("find_punkt", lambda: nltk.data.find("tokenizers/punkt"))
    run(
        "sent_tokenize",
        lambda: json.dumps(nltk.sent_tokenize(NLTK_PROBE_TEXT), ensure_ascii=False),
    )

    # 这一步会执行 instructions_util 模块顶层的 download_nltk_resources()：
    # 若 punkt_tab 不在本地，它会尝试 nltk.download（断网即失败）。
    iu = None
    try:
        from lm_eval.tasks.ifeval import instructions_util as iu_mod

        iu = iu_mod
        emit("ifeval_import", f"ok ({iu_mod.__file__})")
    except BaseException as exc:  # noqa: BLE001
        failures.append(f"ifeval_import: {type(exc).__name__}: {exc}")
        emit("ifeval_import", f"ERROR {type(exc).__name__}: {exc}")

    if iu is not None:
        run("count_sentences_abc", lambda: iu.count_sentences(NLTK_ABC_TEXT))
        run("count_sentences_probe", lambda: iu.count_sentences(NLTK_PROBE_TEXT))
        run("count_words_probe", lambda: iu.count_words("Hello world foo"))

        def _real_row_scoring() -> str:
            """真实数据集行 + 官方 strict 打分函数（utils.test_instruction_following_strict）。"""
            from lm_eval.tasks.ifeval.utils import (
                InputExample,
                test_instruction_following_strict,
            )

            path = RAW_DIR / "ifeval" / "ifeval_input_data.jsonl"
            row = None
            for obj in iter_jsonl(path):
                if "length_constraints:number_sentences" in (
                    obj.get("instruction_id_list") or []
                ):
                    row = obj
                    break
            if row is None:
                raise RuntimeError(f"{path} 里找不到含 number_sentences 的样本")
            idx = row["instruction_id_list"].index("length_constraints:number_sentences")
            inp = InputExample(
                key=row["key"],
                instruction_id_list=row["instruction_id_list"],
                prompt=row["prompt"],
                kwargs=row["kwargs"],
            )
            good = test_instruction_following_strict(inp, NLTK_GOOD_RESPONSE)
            bad = test_instruction_following_strict(inp, NLTK_BAD_RESPONSE)
            emit("real_row_key", row["key"])
            emit("real_row_ns_index", idx)
            emit("real_row_ns_kwargs", json.dumps(row["kwargs"][idx], ensure_ascii=False))
            emit("real_row_ns_count_good", iu.count_sentences(NLTK_GOOD_RESPONSE))
            emit("real_row_ns_count_bad", iu.count_sentences(NLTK_BAD_RESPONSE))
            emit("real_row_ns_following_good", good.follow_instruction_list[idx])
            emit("real_row_ns_following_bad", bad.follow_instruction_list[idx])
            emit("real_row_following_good", json.dumps(good.follow_instruction_list))
            return "ok"

        run("real_row_scoring", _real_row_scoring)

    emit("failures", len(failures))
    emit("done", "ok" if not failures else "failed")
    return 0 if not failures else 1


def verify_ifeval_deps(rep: Report) -> None:
    """IFEval 打分依赖：在隔离子进程里实测 nltk find / sent_tokenize / count_sentences / 真实打分。"""
    rep.head("IFEval 打分依赖：NLTK punkt / punkt_tab（NLTK_DATA=项目内 + 断网 + HOME 隔离）")
    nltk_dir = Path(os.environ.get("NLTK_DATA") or NLTK_DATA_DIR)
    rep.info(f"NLTK_DATA = {nltk_dir}")

    for rel in (
        "tokenizers/punkt/english.pickle",
        "tokenizers/punkt_tab/english/ortho_context.tab",
    ):
        p = nltk_dir / rel
        ok = p.is_file() and p.stat().st_size > 0
        rep.check(
            f"本地文件存在：{rel}",
            ok,
            f"{p.stat().st_size} 字节" if p.is_file() else "缺失，请先运行 scripts/prepare_data.py",
        )

    env = dict(os.environ)
    env["NLTK_DATA"] = str(nltk_dir)
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"

    out = ""
    rc = -1
    with tempfile.TemporaryDirectory(prefix="few-env-fakehome-") as fake_home:
        env["HOME"] = fake_home
        rep.info(
            f"child env: NLTK_DATA={nltk_dir} HF_HUB_OFFLINE=1 "
            f"HOME={fake_home}（隔离，证明不依赖 ~/nltk_data）"
        )
        try:
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--nltk-probe"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=600,
            )
            out, rc = proc.stdout or "", proc.returncode
        except subprocess.TimeoutExpired:
            rep.check("NLTK 打分自检子进程未超时", False, "600s 超时")

    markers: dict[str, str] = {}
    for line in (out or "").splitlines():
        if line.startswith("NLTK|"):
            parts = line.split("|", 2)
            if len(parts) == 3:
                markers[parts[1]] = parts[2]
                print(f"      {parts[1]:<26} = {parts[2]}")
        elif line.strip():
            print(f"  | {line}")

    rep.check(
        "子进程退出码 == 0",
        rc == 0,
        f"returncode={rc}；failures={markers.get('failures', '<missing>')}",
    )

    for key in ("find_punkt_tab", "find_punkt"):
        got = markers.get(key, "<missing>")
        rep.check(
            f"nltk.data.find('tokenizers/{key[5:]}') 命中项目内目录",
            got.startswith(str(nltk_dir)),
            f"实际 {got}",
        )

    try:
        sent = json.loads(markers.get("sent_tokenize", ""))
    except json.JSONDecodeError:
        sent = None
    rep.check(
        f"nltk.sent_tokenize 返回 {len(NLTK_PROBE_EXPECT)} 句",
        isinstance(sent, list) and sent == NLTK_PROBE_EXPECT,
        f"实际 {markers.get('sent_tokenize', '<missing>')}",
    )

    imp = markers.get("ifeval_import", "<missing>")
    rep.check(
        "lm_eval.tasks.ifeval.instructions_util 可 import（不抛异常）",
        imp.startswith("ok"),
        imp,
    )
    # instructions_util 在 import 阶段找不到 punkt_tab 时不会抛错，只会悄悄
    # nltk.download()（失败时也照样打印 "Downloaded ..."）。所以要单独断言
    # 子进程输出里没有 nltk 的下载/读取告警——那才是「真的没联网兜底」。
    no_nltk_warn = "[nltk_data]" not in out
    rep.check(
        "子进程输出无 [nltk_data] 下载告警（未触发联网兜底）",
        no_nltk_warn,
        "" if no_nltk_warn else "输出里出现了 [nltk_data] 行，见上面以 '  |' 开头的行",
    )

    abc = markers.get("count_sentences_abc", "<missing>")
    rep.check(
        f"instructions_util.count_sentences({NLTK_ABC_TEXT!r}) 返回整数",
        abc.isdigit(),
        f"实际 {abc}",
    )
    rep.check(
        f"instructions_util.count_sentences(3 句文本) == {len(NLTK_PROBE_EXPECT)}",
        markers.get("count_sentences_probe") == str(len(NLTK_PROBE_EXPECT)),
        f"实际 {markers.get('count_sentences_probe', '<missing>')}",
    )

    good = markers.get("real_row_ns_following_good", "<missing>")
    bad = markers.get("real_row_ns_following_bad", "<missing>")
    rep.check(
        "真实样本 number_sentences 判定能区分正/反例（strict 打分真的在跑）",
        good == "True" and bad == "False",
        f"key={markers.get('real_row_key', '?')} "
        f"kwargs={markers.get('real_row_ns_kwargs', '?')}："
        f"3 句→{good} / 6 句→{bad}",
    )
    rep.info(
        f"真实样本 follow_instruction_list = {markers.get('real_row_following_good', '?')}"
        f"（第 {markers.get('real_row_ns_index', '?')} 位是 number_sentences）"
    )


# --------------------------------------------------------------------------
# 7. 离线复跑
# --------------------------------------------------------------------------
def run_offline_replay(rep: Report) -> int:
    rep.head("离线复跑：HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1")
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env.setdefault("NLTK_DATA", str(NLTK_DATA_DIR))
    rep.info(
        f"child env: HF_HOME={env.get('HF_HOME')} HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "
        f"NLTK_DATA={env.get('NLTK_DATA')}"
    )
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--offline"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    out = proc.stdout or ""
    lines = out.splitlines()
    # 缩进显示子进程输出，便于区分层级
    for line in lines:
        print(f"  | {line}")
    last = [ln for ln in lines if ln.startswith("汇总：")]
    rep.check("离线复跑退出码 == 0", proc.returncode == 0,
              f"returncode={proc.returncode}；{last[-1] if last else '（无汇总行）'}")
    return proc.returncode


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--offline", action="store_true", help="离线模式（子进程用，不再递归复跑）")
    ap.add_argument("--no-replay", action="store_true", help="跳过离线复跑")
    ap.add_argument(
        "--nltk-probe",
        action="store_true",
        help="内部用：只跑 NLTK/IFEval 打分依赖自检并退出（由 verify_ifeval_deps 在子进程里调用）",
    )
    args = ap.parse_args()

    if args.nltk_probe:
        return nltk_probe_main()

    rep = Report()
    rep.head("环境")
    import datasets
    import huggingface_hub

    rep.info(f"python            = {sys.version.split()[0]}")
    rep.info(f"datasets          = {datasets.__version__}")
    rep.info(f"huggingface_hub   = {huggingface_hub.__version__}")
    rep.info(f"HF_HOME           = {os.environ.get('HF_HOME')}")
    rep.info(f"HF_HUB_CACHE      = {os.environ.get('HF_HUB_CACHE')}")
    rep.info(f"HF_DATASETS_CACHE = {os.environ.get('HF_DATASETS_CACHE')}")
    rep.info(f"HF_HUB_OFFLINE    = {os.environ.get('HF_HUB_OFFLINE', 'unset')}")
    rep.info(f"HF_DATASETS_OFFLINE = {os.environ.get('HF_DATASETS_OFFLINE', 'unset')}")
    rep.info(
        f"NLTK_DATA         = {os.environ.get('NLTK_DATA') or f'{NLTK_DATA_DIR}（脚本内默认值；source scripts/env.sh 会显式 export）'}"
    )
    if args.offline and os.environ.get("HF_HUB_OFFLINE") != "1":
        rep.check("--offline 需要 HF_HUB_OFFLINE=1", False, "请先 export HF_HUB_OFFLINE=1")

    verify_aime25(rep)
    verify_gpqa(rep)
    verify_ifeval(rep)
    verify_lcb(rep)
    verify_harness(rep)
    verify_ifeval_deps(rep)

    code = 0 if not rep.failed else 1
    if not args.offline and not args.no_replay:
        offline_code = run_offline_replay(rep)
        code = 0 if (code == 0 and offline_code == 0) else 1
    return 0 if rep.summary() == 0 and code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
