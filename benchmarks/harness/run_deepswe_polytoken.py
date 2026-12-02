#!/usr/bin/env python3
"""Run the exact 16 DeepSWE v1.1 Harbor tasks using Polytoken (`polytoken exec`)
against local albedo proxy (e.g. codex/gpt-6-luna) and grade with each task's
official Harbor verifier (`/tests/test.sh`)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "harness"))
import run_harbor_suite as harbor_mod  # noqa: E402
import schema  # noqa: E402

HARBOR_TASKS_CACHE = Path.home() / ".cache" / "harbor" / "tasks"
OUT_LOGS_ROOT = Path.home() / ".cache" / "inkspren-bench" / "deepswe-polytoken"

DEEPSWE_16 = [
    "abs-module-cache-flags",
    "abs-stepped-slices",
    "actionlint-action-pinning-lint",
    "adaptix-name-mapping-aliases",
    "aiomonitor-task-snapshots-diff",
    "anko-default-function-arguments",
    "anko-typed-variable-bindings",
    "arcane-drift-detection-baselines",
    "arktype-json-schema-refs-dependencies",
    "awilix-async-container-initialization",
    "bandit-incremental-cache-control",
    "bandit-interprocedural-taint-checks",
    "bandit-structured-nosec-directives",
    "boa-hierarchical-evaluation-cancellation",
    "cattrs-partial-structuring-recovery",
    "clack-async-autocomplete-options",
]


def find_task_dir(task_name: str) -> Path:
    matches = sorted(HARBOR_TASKS_CACHE.glob(f"*/{task_name}"))
    if not matches:
        raise FileNotFoundError(f"Cached Harbor task not found for {task_name} under {HARBOR_TASKS_CACHE}")
    return matches[0]


def parse_docker_image(task_dir: Path) -> str:
    txt = (task_dir / "task.toml").read_text(encoding="utf-8")
    m = re.search(r'docker_image\s*=\s*"([^"]+)"', txt)
    if not m:
        raise RuntimeError(f"No docker_image in {task_dir / 'task.toml'}")
    return m.group(1)


def render_polytoken_config(*, effort: str, max_turns: int) -> str:
    # Polytoken native catalog:codex provider (uses host ~/.local/share/polytoken/auth copied into container).
    cfg = {
        "version": 4,
        "default_model": "codex/gpt-6-luna",
        "default_reasoning_effort": effort,
        "providers": {
            "codex": {
                "kind": {"type": "catalog", "name": "codex"},
                "enabled": True,
                "auth": {"type": "codex_device", "profile": "codex"},
            }
        },
        "models": {},
        "modelgroups": {
            "polytoken:default_model_full": "codex/gpt-6-luna",
        },
        "daemon": {
            "spice_level": 2,
            "max_tool_turns": max_turns,
            "send_session_header": True,
            "provider_stream_idle_timeout_secs": 300,
            "disabled_tools": ["subagent", "message_subagent", "web_search", "web_fetch"],
        },
        "exec": {
            "max_turn_wall_secs": 2400,
            "provider_stream_idle_timeout_secs": 300,
        },
        "plugins": {},
        "mcp_servers": {},
    }
    return json.dumps(cfg, indent=2)


def run_one_task(
    *,
    task_name: str,
    model_id: str,
    effort: str,
    polytoken_bin: Path,
    auth_dir: Path,
    run_dir: Path,
    max_turns: int,
    timeout_s: int,
) -> dict[str, Any]:
    task_dir = find_task_dir(task_name)
    image = parse_docker_image(task_dir)
    instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
    tlog_dir = run_dir / task_name
    tlog_dir.mkdir(parents=True, exist_ok=True)
    verifier_logs = tlog_dir / "verifier"
    verifier_logs.mkdir(exist_ok=True)
    artifacts_dir = tlog_dir / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)

    cfg_dir = tlog_dir / "pt_cfg"
    cfg_dir.mkdir(exist_ok=True)
    (cfg_dir / "config.yaml").write_text(
        render_polytoken_config(effort=effort, max_turns=max_turns),
        encoding="utf-8",
    )
    prompt_file = tlog_dir / "prompt.txt"
    prompt_file.write_text(instruction, encoding="utf-8")

    cname = f"dswe_pt_{re.sub(r'[^a-z0-9]+', '_', task_name.lower())[:28]}_{os.getpid()}"
    t0 = time.monotonic()
    passed = False
    status = "error"
    notes = ""
    reward_val: float | None = None

    try:
        subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--name",
                cname,
                "--network",
                "bridge",
                "-v",
                f"{polytoken_bin}:/usr/local/bin/polytoken:ro",
                "-v",
                f"{cfg_dir}:/root/.config/polytoken:ro",
                "-v",
                f"{auth_dir}:/tmp/host_pt_auth:ro",
                "-v",
                f"{prompt_file}:/tmp/bench_prompt.txt:ro",
                "-v",
                f"{task_dir / 'tests'}:/tests:ro",
                "-v",
                f"{verifier_logs}:/logs/verifier",
                "-v",
                f"{artifacts_dir}:/logs/artifacts",
                image,
                "sleep",
                "infinity",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        agent_cmd = (
            "mkdir -p /root/.local/share/polytoken && cp -a /tmp/host_pt_auth /root/.local/share/polytoken/auth && "
            "cd /app 2>/dev/null || cd /testbed 2>/dev/null || true; "
            "HOME=/root XDG_CONFIG_HOME=/root/.config XDG_DATA_HOME=/root/.local/share "
            f"polytoken exec --accept-license-terms --model {model_id} --max-tool-turns {max_turns} "
            "--print-session-logs < /tmp/bench_prompt.txt"
        )
        ag_res = subprocess.run(
            ["docker", "exec", cname, "bash", "-lc", agent_cmd],
            timeout=timeout_s,
            capture_output=True,
            text=True,
        )
        (tlog_dir / "agent_stdout.txt").write_text(ag_res.stdout, encoding="utf-8", errors="replace")
        (tlog_dir / "agent_stderr.txt").write_text(ag_res.stderr, encoding="utf-8", errors="replace")

        # Run official Harbor verifier
        ver_res = subprocess.run(
            ["docker", "exec", cname, "bash", "-lc", "bash /tests/test.sh > /logs/verifier/test-stdout.txt 2>&1"],
            timeout=1200,
            capture_output=True,
            text=True,
        )
        rw_file = verifier_logs / "reward.txt"
        if rw_file.exists():
            try:
                reward_val = float(rw_file.read_text(encoding="utf-8").strip())
                passed = reward_val >= 1.0
                status = "ok"
            except ValueError:
                notes = f"bad reward.txt: {rw_file.read_text()[:80]}"
        else:
            notes = f"no reward.txt (ag_rc={ag_res.returncode}, ver_rc={ver_res.returncode})"
    except subprocess.TimeoutExpired:
        notes = f"timeout after {timeout_s}s"
        status = "ok"
        passed = False
    except Exception as e:
        notes = str(e)[:200]
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)

    wall_s = round(time.monotonic() - t0, 2)
    print(
        f"[deepswe-pt] {task_name:40s} status={status:5s} passed={str(passed):5s} wall={wall_s:6.1f}s {notes}",
        flush=True,
    )
    return schema.make_record(
        suite="eval_deepswe_v1_1",
        task=f"datacurve/{task_name}",
        model=model_id,
        config={
            "arm": f"{re.sub(r'[^a-zA-Z0-9._-]+', '_', model_id)}_polytoken",
            "label": f"{model_id} (polytoken 0.9.11, effort={effort})",
            "kv_mode": "remote_api",
            "effort": effort,
            "harness": "polytoken-0.9.11",
        },
        metrics={
            "passed": passed if status == "ok" else None,
            "score": reward_val,
            "wall_s": wall_s,
            "notes": notes,
        },
        status=status,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--albedo-model", default="codex/gpt-6-luna")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--n-concurrent", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=150)
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--rebuild-report", action="store_true")
    args = ap.parse_args()

    polytoken_bin = Path("/home/orual/.local/bin/polytoken")
    auth_dir = Path.home() / ".local" / "share" / "polytoken" / "auth"

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = OUT_LOGS_ROOT / f"{re.sub(r'[^a-zA-Z0-9._-]+', '_', args.albedo_model)}_{args.effort}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    tasks = DEEPSWE_16[: args.limit]
    out_jsonl = schema.RESULTS_DIR / f"eval_deepswe_v1_1_{re.sub(r'[^a-zA-Z0-9._-]+', '_', args.albedo_model)}_polytoken_{args.effort}.jsonl"

    recs: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.n_concurrent) as ex:
        futs = [
            ex.submit(
                run_one_task,
                task_name=t,
                model_id=args.albedo_model,
                effort=args.effort,
                polytoken_bin=polytoken_bin,
                auth_dir=auth_dir,
                run_dir=run_dir,
                max_turns=args.max_turns,
                timeout_s=args.timeout,
            )
            for t in tasks
        ]
        for f in concurrent.futures.as_completed(futs):
            rec = f.result()
            recs.append(rec)
            with out_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    ok = [r for r in recs if r["status"] == "ok"]
    passed = sum(1 for r in ok if r["metrics"].get("passed") is True)
    print(f"[deepswe-pt] DONE: {passed}/{len(ok)} ({100.0*passed/max(1,len(ok)):.1f}%) · {len(recs)-len(ok)} err -> {out_jsonl}", flush=True)
    if args.rebuild_report:
        subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks" / "report" / "build_report.py")], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
