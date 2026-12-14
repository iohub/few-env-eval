#!/usr/bin/env python
"""把一次 LiveCodeBench 运行的环境信息 + 结果汇总成 run_meta.json（**永不写入 api_key**）。

由 scripts/run_lcb.sh 通过环境变量调用（std-lib only，不 import lcb_runner）：

    FEW_LCB_RUN_DIR=outputs/lcb/xxx FEW_LCB_RUN_TAG=xxx ... \
    envs/venv-lmeval/bin/python scripts/write_lcb_run_meta.py

输入（全部来自环境变量，避免命令行泄露敏感值）：
    FEW_LCB_RUN_DIR / FEW_LCB_RUN_TAG / FEW_LCB_MODE / FEW_LCB_LIMIT
    FEW_LCB_MODEL / FEW_LCB_MODEL_REPR / FEW_LCB_RELEASE / FEW_LCB_DATA_DIR
    FEW_LCB_ENDPOINT / FEW_LCB_HOST / FEW_LCB_N / FEW_LCB_TEMPERATURE / FEW_LCB_TOP_P
    FEW_LCB_MAX_TOKENS / FEW_LCB_REASONING / FEW_LCB_MULTIPROCESS
    FEW_LCB_NUM_PROC_EVAL / FEW_LCB_EVAL_TIMEOUT / FEW_LCB_EVALUATE
    FEW_LCB_STARTED / FEW_LCB_ENDED / FEW_LCB_DURATION / FEW_LCB_EXIT_CODE
    FEW_LCB_KEYSIZE / FEW_LCB_KEYPREFIX / FEW_LCB_ROOT / FEW_LCB_CMD / FEW_LCB_LOG
输出：
    $FEW_LCB_RUN_DIR/run_meta.json

设计要点：
  · 幂等：只读产物、只写一个文件，可反复执行；
  · 脱敏：key 只以「前 6 位 + 长度」出现，命令行副本里由 shell 侧已完成脱敏；
  · 容错：没有 _eval.json（只生成不评测）时 eval 字段为 null，不报错；
  · 生成侧统计（非空代码条数、空回复条数）单独算 —— reasoning 模型最常见的
    失败模式就是「max_tokens 被 reasoning 吃光 → content 为空」，必须显式量化。
"""

from __future__ import annotations

import glob
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

env = os.environ
root = Path(env["FEW_LCB_ROOT"])
run_dir = Path(env["FEW_LCB_RUN_DIR"])


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(
            cmd, cwd=root, capture_output=True, text=True, timeout=20
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def _int(name: str, default: int | None = None) -> int | None:
    raw = env.get(name, "").strip()
    return int(raw) if raw.lstrip("-").isdigit() else default


def _float(name: str) -> float | None:
    raw = env.get(name, "").strip()
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def collect_generation(model_dir: Path) -> dict:
    """汇总生成的 json（不是 _eval.json）：条数、空回复数、代码块数。"""
    info: dict = {
        "generation_file": None,
        "eval_file": None,
        "eval_all_file": None,
        "problems": None,
        "n_samples_per_problem": None,
        "non_empty_code": None,
        "empty_outputs": None,
        "pass_at_1": None,
        "graded_detail": [],
    }
    gens = sorted(p for p in model_dir.glob("*.json") if not p.stem.endswith(("_eval", "_eval_all")))
    evals = sorted(model_dir.glob("*_eval.json"))
    eval_alls = sorted(model_dir.glob("*_eval_all.json"))

    if gens:
        gen = gens[-1]
        info["generation_file"] = _rel(gen)
        try:
            data = json.loads(gen.read_text(encoding="utf-8"))
            info["problems"] = len(data)
            sizes = {len(r.get("code_list") or []) for r in data}
            info["n_samples_per_problem"] = sorted(sizes)
            non_empty = sum(1 for r in data for c in (r.get("code_list") or []) if c)
            empty = sum(
                1 for r in data for o in (r.get("output_list") or []) if not (o or "").strip()
            )
            info["non_empty_code"] = non_empty
            info["empty_outputs"] = empty
        except Exception as exc:  # noqa: BLE001
            info["generation_parse_error"] = f"{type(exc).__name__}: {exc}"

    if evals:
        ev = evals[-1]
        info["eval_file"] = _rel(ev)
        try:
            metrics = json.loads(ev.read_text(encoding="utf-8"))
            # lcb_runner 落盘的是 [metrics, results, final_metadata] 三元组，metrics 在 [0]
            head = metrics[0] if isinstance(metrics, list) else metrics
            info["pass_at_1"] = head.get("pass@1")
        except Exception as exc:  # noqa: BLE001
            info["eval_parse_error"] = f"{type(exc).__name__}: {exc}"

    if eval_alls:
        eall = eval_alls[-1]
        info["eval_all_file"] = _rel(eall)
        try:
            rows = json.loads(eall.read_text(encoding="utf-8"))
            info["graded_detail"] = [
                {
                    "question_id": r.get("question_id"),
                    "difficulty": r.get("difficulty"),
                    "platform": r.get("platform"),
                    "graded_list": r.get("graded_list"),
                    "pass@1": r.get("pass@1"),
                }
                for r in rows
            ]
        except Exception as exc:  # noqa: BLE001
            info["eval_all_parse_error"] = f"{type(exc).__name__}: {exc}"

    return info


def main() -> int:
    model_repr = env.get("FEW_LCB_MODEL_REPR", "")
    model_dir = run_dir / model_repr
    imports_ok = {}
    for mod in ("openai", "pebble"):
        try:  # 只报「装没装」，不 import torch/vllm
            __import__(mod)
            imports_ok[mod] = True
        except Exception:  # noqa: BLE001
            imports_ok[mod] = False

    meta = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_tag": env.get("FEW_LCB_RUN_TAG", ""),
        "run_dir": _rel(run_dir),
        "started_at_utc": env.get("FEW_LCB_STARTED", ""),
        "ended_at_utc": env.get("FEW_LCB_ENDED", ""),
        "duration_s": _int("FEW_LCB_DURATION"),
        "exit_code": _int("FEW_LCB_EXIT_CODE"),
        "dry_run": env.get("FEW_LCB_DRY") == "1",
        "mode": env.get("FEW_LCB_MODE", ""),
        "harness": "lcb_runner (vendored, third_party/LiveCodeBench)",
        "scenario": "codegeneration",
        "release_version": env.get("FEW_LCB_RELEASE", ""),
        "limit": _int("FEW_LCB_LIMIT"),
        "data_dir": _rel(Path(env["FEW_LCB_DATA_DIR"])) if env.get("FEW_LCB_DATA_DIR") else None,
        "model": env.get("FEW_LCB_MODEL", ""),
        "model_repr": model_repr,
        "endpoint_base_url": env.get("FEW_LCB_ENDPOINT", ""),
        "endpoint_host": env.get("FEW_LCB_HOST", ""),
        "chat_path": env.get("FEW_LCB_ENDPOINT", "").rstrip("/") + "/chat/completions",
        "n_samples": _int("FEW_LCB_N"),
        "temperature": _float("FEW_LCB_TEMPERATURE"),
        "top_p": _float("FEW_LCB_TOP_P"),
        # 单题生成预算（= 请求里的 max_tokens）。reasoning 与 content 共享该预算。
        "max_tokens": _int("FEW_LCB_MAX_TOKENS"),
        "reasoning_effort": env.get("FEW_LCB_REASONING") or None,
        "generation_multiprocess": _int("FEW_LCB_MULTIPROCESS", 1),
        "num_process_evaluate": _int("FEW_LCB_NUM_PROC_EVAL"),
        "eval_testcase_timeout_s": _int("FEW_LCB_EVAL_TIMEOUT"),
        "evaluate": env.get("FEW_LCB_EVALUATE") == "1",
        # 脱敏副本：key 只经 OPENAI_KEY 环境变量注入，不进命令行
        "api_key": (
            f"«redacted» prefix={env.get('FEW_LCB_KEYPREFIX', '')}… "
            f"len={env.get('FEW_LCB_KEYSIZE', '')} (injected via OPENAI_KEY)"
        ),
        "command_redacted": env.get("FEW_LCB_CMD", ""),
        "log": _rel(Path(env["FEW_LCB_LOG"])) if env.get("FEW_LCB_LOG") else None,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "optional_imports": imports_ok,
        "torch_installed": False,  # 本仓库明确不装 torch/vllm（parser.py 已改惰性导入）
        "git_head": sh(["git", "rev-parse", "--short", "HEAD"]),
        "git_dirty_files": len(
            [x for x in sh(["git", "status", "--porcelain"]).splitlines() if x]
        ),
        "results": collect_generation(model_dir) if model_dir.is_dir() else None,
    }
    out = run_dir / "run_meta.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[run_lcb] run_meta.json -> {_rel(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
