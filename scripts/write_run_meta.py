#!/usr/bin/env python
"""把一次评测运行的环境信息 + 每任务结果汇总成 run_meta.json（**永不写入 api_key**）。

由 scripts/run_eval.sh 通过环境变量调用，也可以单独复用：

    FEW_RUN_DIR=outputs/xxx FEW_RUN_TAG=xxx FEW_RUN_RECORD=outputs/xxx/_tasks.tsv \
    FEW_RUN_ROOT=$PWD ... envs/venv-lmeval/bin/python scripts/write_run_meta.py

输入（全部来自环境变量，避免命令行泄露敏感值）：
    FEW_RUN_DIR / FEW_RUN_TAG / FEW_RUN_MODE / FEW_RUN_LIMIT / FEW_RUN_TASKS
    FEW_RUN_MODEL / FEW_RUN_CHAT_URL / FEW_RUN_HOST / FEW_RUN_TEMPERATURE
    FEW_RUN_REASONING / FEW_RUN_MAX_GEN_TOKS / FEW_RUN_SERVER_MAX_TOKENS
    FEW_RUN_CONCURRENCY / FEW_RUN_TIMEOUT / FEW_RUN_DRY
    FEW_RUN_STARTED / FEW_RUN_ENDED / FEW_RUN_KEYSIZE / FEW_RUN_KEYPREFIX
    FEW_RUN_ROOT / FEW_RUN_RECORD / FEW_RUN_MODEL_ARGS / FEW_RUN_GEN_KWARGS
    FEW_RUN_PRESETS（per-task 预设表，形如 aime25=32768|ifeval=16384）/ FEW_RUN_POLICY
输出：
    $FEW_RUN_DIR/run_meta.json

`_tasks.tsv` 每行（7 列；旧 5 列格式仍可读，缺的字段按 None 处理）：
    task <TAB> exit_code(或 dry-run) <TAB> duration_s <TAB> task_dir <TAB> log_path
         <TAB> max_gen_toks(该任务实际生效值，空=沿用 yaml) <TAB> max_gen_toks_source(cli/preset/yaml)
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
root = Path(env["FEW_RUN_ROOT"])
run_dir = Path(env["FEW_RUN_DIR"])


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def lm_eval_version() -> str:
    try:
        import lm_eval

        return getattr(lm_eval, "__version__", "unknown")
    except Exception:  # noqa: BLE001
        return "unavailable"


def collect_tasks() -> list[dict]:
    records: list[dict] = []
    record_path = Path(env["FEW_RUN_RECORD"])
    if not record_path.exists():
        return records
    for line in record_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        # 7 列是当前格式；5 列是加 per-task max_gen_toks 之前的旧格式，保持可读
        parts = line.split("\t")
        if len(parts) < 5:
            continue
        task, rc, dur, task_dir, log_path = parts[:5]
        max_gen_toks_raw = parts[5].strip() if len(parts) > 5 else ""
        max_gen_toks_src = parts[6].strip() if len(parts) > 6 else ""
        entry = {
            "task": task,
            "exit_code": None if rc == "dry-run" else int(rc),
            "duration_s": int(dur),
            "output_dir": _rel(Path(task_dir)),
            "log": _rel(Path(log_path)),
            # 该任务【实际生效】的单题生成预算（CLI > 预设表 > 空=yaml/models_args 兜底）
            "max_gen_toks": int(max_gen_toks_raw) if max_gen_toks_raw.isdigit() else None,
            "max_gen_toks_source": max_gen_toks_src or None,
            "results_file": None,
            "metrics": {},
        }
        # lm_eval 把 results_*.json 写在 <task_dir>/<model_alias>/ 下，必须递归找
        found = glob.glob(os.path.join(task_dir, "**", "results_*.json"), recursive=True)
        if found:
            latest = max(found, key=os.path.getmtime)
            entry["results_file"] = _rel(Path(latest))
            try:
                data = json.loads(Path(latest).read_text(encoding="utf-8"))
                results = data.get("results", {})
                target = results.get(task) or (next(iter(results.values())) if len(results) == 1 else {})
                entry["metrics"] = {
                    k: v
                    for k, v in target.items()
                    if isinstance(v, (int, float, str, bool)) and k not in ("alias",)
                }
            except Exception as exc:  # noqa: BLE001
                entry["metrics"] = {"_parse_error": f"{type(exc).__name__}: {exc}"}
        records.append(entry)
    return records


def split_env(name: str) -> list[str]:
    return [x for x in env.get(name, "").split("|") if x]


def main() -> int:
    limit = env.get("FEW_RUN_LIMIT", "")
    max_gen_toks = env.get("FEW_RUN_MAX_GEN_TOKS", "")
    cap = env.get("FEW_RUN_SERVER_MAX_TOKENS", "")
    meta = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_tag": env["FEW_RUN_TAG"],
        "run_dir": _rel(run_dir),
        "started_at_utc": env.get("FEW_RUN_STARTED", ""),
        "ended_at_utc": env.get("FEW_RUN_ENDED", ""),
        "dry_run": env.get("FEW_RUN_DRY") == "1",
        "mode": env.get("FEW_RUN_MODE", ""),
        "limit": int(limit) if limit.isdigit() else None,
        "tasks": env.get("FEW_RUN_TASKS", "").split(),
        "model": env.get("FEW_RUN_MODEL", ""),
        "backend": "local-chat-completions",
        "endpoint_url": env.get("FEW_RUN_CHAT_URL", ""),
        "endpoint_host": env.get("FEW_RUN_HOST", ""),
        "apply_chat_template": True,
        "tokenizer_backend": None,
        "temperature": env.get("FEW_RUN_TEMPERATURE", ""),
        "reasoning_effort": env.get("FEW_RUN_REASONING") or None,
        # 服务端能力上限，不是单题生成预算；单题预算见 gen_kwargs_redacted / 任务 yaml
        "server_max_tokens_capability": int(cap) if cap.isdigit() else None,
        "max_gen_toks_override": int(max_gen_toks) if max_gen_toks.isdigit() else None,
        # per-task 单题预算：优先级策略 + 预设表；每个任务【实际生效】的值见 per_task[].max_gen_toks
        "max_gen_toks_policy": env.get("FEW_RUN_POLICY") or "cli > preset > task yaml",
        "max_gen_toks_presets": {
            k: int(v) if v.isdigit() else v
            for k, v in (
                item.split("=", 1)
                for item in env.get("FEW_RUN_PRESETS", "").split("|")
                if "=" in item
            )
        },
        "num_concurrent": int(env.get("FEW_RUN_CONCURRENCY", "1")),
        "request_timeout_s": int(env.get("FEW_RUN_TIMEOUT", "0") or 0),
        # 脱敏副本：这两个数组本来就不含密钥（key 只经 OPENAI_API_KEY 注入）
        "model_args_redacted": split_env("FEW_RUN_MODEL_ARGS"),
        "gen_kwargs_redacted": split_env("FEW_RUN_GEN_KWARGS"),
        "api_key": (
            f"«redacted» prefix={env.get('FEW_RUN_KEYPREFIX', '')}… "
            f"len={env.get('FEW_RUN_KEYSIZE', '')} (injected via OPENAI_API_KEY)"
        ),
        "lm_eval_version": lm_eval_version(),
        "python_version": platform.python_version(),
        "git_head": sh(["git", "rev-parse", "--short", "HEAD"]),
        "git_dirty_files": len([x for x in sh(["git", "status", "--porcelain"]).splitlines() if x]),
        "hf_offline": os.environ.get("HF_HUB_OFFLINE") == "1",
        "per_task": collect_tasks(),
    }
    out = run_dir / "run_meta.json"
    out.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[run_eval] run_meta.json -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
