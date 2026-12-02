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


def _load_host_polytoken_static_key(provider_name: str) -> str | None:
    """Read providers.<provider_name>.auth.key from host ~/.config/polytoken/config.yaml (never logged)."""
    cfg_path = Path.home() / ".config" / "polytoken" / "config.yaml"
    if not cfg_path.exists():
        return None
    txt = cfg_path.read_text(encoding="utf-8")
    m = re.search(
        rf"^  {re.escape(provider_name)}:\s*\n(.*?)(?=^  [a-zA-Z0-9_-]+:|^[a-zA-Z0-9_-]+:|\Z)",
        txt,
        re.S | re.M,
    )
    if not m:
        return None
    km = re.search(r"^\s+key:\s*['\"]?([^'\"\n#]+?)['\"]?\s*$", m.group(1), re.M)
    return km.group(1).strip() if km else None


def render_polytoken_config(
    *,
    effort: str,
    max_turns: int,
    inkspren_url: str = "",
    albedo_bridge_url: str = "",
    model_id: str = "codex/gpt-6-luna",
) -> str:
    if not inkspren_url and not albedo_bridge_url and model_id.startswith("neuralwatt/"):
        nw_key = _load_host_polytoken_static_key("neuralwatt")
        if not nw_key:
            raise RuntimeError("Could not find providers.neuralwatt.auth.key in ~/.config/polytoken/config.yaml")
        model_sel = f"{model_id}({effort})" if effort else model_id
        cfg = {
            "version": 4,
            "providers": {
                "neuralwatt": {
                    "kind": {"type": "catalog", "name": "neuralwatt"},
                    "enabled": True,
                    "auth": {"type": "static_key", "key": nw_key},
                }
            },
            "models": {},
            "modelgroups": {
                "polytoken:default_model_full": model_sel,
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

    if albedo_bridge_url:
        short_name = model_id.split("/", 1)[-1]
        pt_id = f"albedo/{short_name}"
        model_sel = f"{pt_id}({effort})" if effort else pt_id
        cfg = {
            "version": 4,
            "providers": {
                "albedo": {
                    "kind": {"type": "custom_open_ai_compatible"},
                    "enabled": True,
                    "url": albedo_bridge_url,
                    "protocol": "openai_chat_completions",
                    "auth": {"type": "static_key", "key": "albedo-bridge"},
                }
            },
            "models": {
                pt_id: {
                    "enabled": True,
                    "provider": "albedo",
                    "provider_name": model_id,
                    "class": "full",
                    "context_window": 262144,
                    "compaction_threshold": 0.8,
                    "compaction_strategy": "local",
                    "max_tokens": 131072,
                    "max_output_tokens_per_turn": 131072,
                    "tool_loading": "eager",
                }
            },
            "modelgroups": {
                "polytoken:default_model_full": model_sel,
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

    if inkspren_url:
        cfg = {
            "version": 4,
            "providers": {
                "inkspren": {
                    "kind": {"type": "custom_anthropic_compatible"},
                    "enabled": True,
                    "url": inkspren_url,
                    "protocol": "anthropic_messages",
                    "auth": {"type": "static_key", "key": "inkspren-local"},
                    "cache_control_strategy": "anthropic_breakpoints",
                }
            },
            "models": {
                "inkspren/inkling-2-mini": {
                    "enabled": True,
                    "provider": "inkspren",
                    "provider_name": "inkling-2-mini",
                    "variant": "claude",
                    "class": "full",
                    "context_window": 10000000,
                    "compaction_threshold": 0.8,
                    "compaction_strategy": "local",
                    "max_tokens": 1000000,
                    "max_output_tokens_per_turn": 1000000,
                    "tool_loading": "eager",
                    "supports_vision": True,
                }
            },
            "modelgroups": {
                "polytoken:default_model_full": "inkspren/inkling-2-mini",
            },
            "daemon": {
                "spice_level": 2,
                "max_tool_turns": max_turns,
                "send_session_header": True,
                "provider_stream_idle_timeout_secs": 600,
                "disabled_tools": ["subagent", "message_subagent", "web_search", "web_fetch"],
            },
            "exec": {
                "max_turn_wall_secs": 3600,
                "provider_stream_idle_timeout_secs": 600,
            },
            "plugins": {},
            "mcp_servers": {},
        }
        return json.dumps(cfg, indent=2)

    # Polytoken native catalog:codex provider (uses host ~/.local/share/polytoken/auth mounted rw).
    model_sel = f"codex/gpt-6-luna({effort})" if effort else "codex/gpt-6-luna"
    cfg = {
        "version": 4,
        "providers": {
            "codex": {
                "kind": {"type": "catalog", "name": "codex"},
                "enabled": True,
                "auth": {"type": "codex_device", "profile": "codex"},
            }
        },
        "models": {},
        "modelgroups": {
            "polytoken:default_model_full": model_sel,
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
    auth_dir: Path | None,
    inkspren_url: str,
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
        render_polytoken_config(effort=effort, max_turns=max_turns, inkspren_url=inkspren_url),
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
        docker_cmd = [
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
            f"{prompt_file}:/tmp/bench_prompt.txt:ro",
            "-v",
            f"{task_dir / 'tests'}:/tests:ro",
            "-v",
            f"{verifier_logs}:/logs/verifier",
            "-v",
            f"{artifacts_dir}:/logs/artifacts",
        ]
        if auth_dir is not None:
            docker_cmd.extend(["-v", f"{auth_dir}:/root/.local/share/polytoken/auth:rw"])
        docker_cmd.extend([image, "sleep", "infinity"])
        subprocess.run(docker_cmd, check=True, capture_output=True, text=True)

        pt_model = "inkspren/inkling-2-mini" if inkspren_url else (f"{model_id}({effort})" if effort else model_id)
        agent_cmd = (
            "cd /app 2>/dev/null || cd /testbed 2>/dev/null || true; "
            "HOME=/root XDG_CONFIG_HOME=/root/.config XDG_DATA_HOME=/root/.local/share "
            f"polytoken exec --accept-license-terms --model '{pt_model}' --max-tool-turns {max_turns} "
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

        if "AuthFailed" in ag_res.stderr or "provider auth failed" in ag_res.stderr:
            raise RuntimeError("polytoken AuthFailed (re-authenticate host codex profile)")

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
        model="inkling-2-mini-iq3" if inkspren_url else model_id,
        config={
            "arm": "kv8_default_polytoken" if inkspren_url else f"{re.sub(r'[^a-zA-Z0-9._-]+', '_', model_id)}_polytoken",
            "label": f"{'inkspren IQ3' if inkspren_url else model_id} (polytoken 0.9.11, effort={effort})",
            "kv_mode": "kv8_auto_sparse" if inkspren_url else "remote_api",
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
    ap.add_argument("--local-inkspren", action="store_true", help="Run against local inkspren serve on single GPU")
    ap.add_argument("--binary", default=str(REPO_ROOT / "target" / "release" / "inkspren"))
    ap.add_argument("--effort", default="high")
    ap.add_argument("--n-concurrent", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=150)
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--rebuild-report", action="store_true")
    args = ap.parse_args()

    polytoken_bin = Path("/home/orual/.local/bin/polytoken")
    auth_dir = None if args.local_inkspren else (Path.home() / ".local" / "share" / "polytoken" / "auth")
    workers = 1 if args.local_inkspren else max(1, args.n_concurrent)

    ink_proc: subprocess.Popen[bytes] | None = None
    inkspren_url = ""
    if args.local_inkspren:
        port = harbor_mod.pick_free_port("172.17.0.1")
        inkspren_url = f"http://172.17.0.1:{port}"
        ink_proc = harbor_mod.start_inkspren_server(
            binary=Path(args.binary),
            host="172.17.0.1",
            port=port,
            arm="kv8_default",
            effort=args.effort,
            log_tokens=False,
        )
        harbor_mod.wait_for_server(inkspren_url)

    ts = time.strftime("%Y%m%d_%H%M%S")
    slug = "kv8_default" if args.local_inkspren else re.sub(r"[^a-zA-Z0-9._-]+", "_", args.albedo_model)
    run_dir = OUT_LOGS_ROOT / f"{slug}_{args.effort}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    tasks = DEEPSWE_16[: args.limit]
    out_jsonl = schema.RESULTS_DIR / f"eval_deepswe_v1_1_{slug}_polytoken_{args.effort}.jsonl"

    recs: list[dict[str, Any]] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(
                    run_one_task,
                    task_name=t,
                    model_id=args.albedo_model,
                    effort=args.effort,
                    polytoken_bin=polytoken_bin,
                    auth_dir=auth_dir,
                    inkspren_url=inkspren_url,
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
    finally:
        if ink_proc is not None:
            ink_proc.terminate()
            try:
                ink_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                ink_proc.kill()

    ok = [r for r in recs if r["status"] == "ok"]
    passed = sum(1 for r in ok if r["metrics"].get("passed") is True)
    print(f"[deepswe-pt] DONE: {passed}/{len(ok)} ({100.0*passed/max(1,len(ok)):.1f}%) · {len(recs)-len(ok)} err -> {out_jsonl}", flush=True)
    if args.rebuild_report:
        subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks" / "report" / "build_report.py")], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
