#!/usr/bin/env python3
"""Run deterministic 16-task MaxxBench (seed=0) via either:
  - `--mode pier` (unLAP's official Pier 0.3.1 runner + mini-swe-agent, e.g. DeepSeek V4.1 Flash / Inky)
  - `--mode polytoken` (native Polytoken 0.9.11 + separate-container MaxxBench verifier, e.g. GPT-6 Luna / Inky)

Results are saved in inkspren.bench.v1 JSONL format to benchmarks/results/eval_maxxbench_*.jsonl.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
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
import run_deepswe_polytoken as pt_mod  # noqa: E402
import run_harbor_suite as harbor_mod  # noqa: E402
import schema  # noqa: E402

MAXXBENCH_REPO = Path.home() / ".cache" / "inkspren-bench" / "maxxbench"
MAXXBENCH_16_DIR = Path.home() / ".cache" / "inkspren-bench" / "maxxbench-seed0-16"
OUT_LOGS_ROOT = Path.home() / ".cache" / "inkspren-bench" / "maxxbench-runs"


def ensure_seed0_16() -> list[str]:
    all_tasks = sorted(d.name for d in (MAXXBENCH_REPO / "tasks").iterdir() if d.is_dir())
    sub = random.Random(0).sample(all_tasks, 16)
    MAXXBENCH_16_DIR.mkdir(parents=True, exist_ok=True)
    for t in sub:
        dst = MAXXBENCH_16_DIR / t
        if not dst.exists():
            dst.symlink_to(MAXXBENCH_REPO / "tasks" / t)
    return sub


def read_maxxbench_reward(verifier_logs: Path) -> float | None:
    rj = verifier_logs / "reward.json"
    if rj.exists():
        try:
            d = json.loads(rj.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                v = d.get("reward", next(iter(d.values()), None))
                return float(v) if v is not None else None
        except Exception:
            pass
    rt = verifier_logs / "reward.txt"
    if rt.exists():
        try:
            return float(rt.read_text(encoding="utf-8").strip())
        except Exception:
            pass
    return None


def run_one_polytoken_task(
    *,
    task_name: str,
    model_id: str,
    effort: str,
    polytoken_bin: Path,
    auth_dir: Path | None,
    inkspren_url: str,
    albedo_bridge_url: str = "",
    run_dir: Path,
    max_turns: int,
    timeout_s: int,
) -> dict[str, Any]:
    task_dir = MAXXBENCH_REPO / "tasks" / task_name
    instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
    tlog_dir = run_dir / task_name
    tlog_dir.mkdir(parents=True, exist_ok=True)
    verifier_logs = tlog_dir / "verifier"
    verifier_logs.mkdir(exist_ok=True)
    artifacts_dir = tlog_dir / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)

    cfg_dir = tlog_dir / "pt_cfg"
    cfg_dir.mkdir(exist_ok=True)
    cfg_file = cfg_dir / "config.yaml"
    cfg_file.write_text(
        pt_mod.render_polytoken_config(
            effort=effort,
            max_turns=max_turns,
            inkspren_url=inkspren_url,
            albedo_bridge_url=albedo_bridge_url,
            model_id=model_id,
        ),
        encoding="utf-8",
    )
    os.chmod(cfg_file, 0o600)
    prompt_file = tlog_dir / "prompt.txt"
    prompt_file.write_text(instruction, encoding="utf-8")

    slug = re.sub(r"[^a-z0-9]+", "_", task_name.lower())[:28]
    task_img = f"maxxbench-task:{slug}"
    ver_img = f"maxxbench-ver:{slug}"
    cname = f"mb_pt_{slug}_{os.getpid()}"
    t0 = time.monotonic()
    passed = False
    status = "error"
    notes = ""
    reward_val: float | None = None

    try:
        # 1. Build mutated task image
        subprocess.run(
            ["docker", "build", "-q", "-t", task_img, str(task_dir / "environment")],
            check=True,
            capture_output=True,
            text=True,
            timeout=1200,
        )

        # 2. Start agent container
        docker_cmd = [
            "docker", "run", "-d", "--name", cname, "--network", "bridge",
            "-v", f"{polytoken_bin}:/usr/local/bin/polytoken:ro",
            "-v", f"{cfg_dir}:/root/.config/polytoken:ro",
            "-v", f"{prompt_file}:/tmp/bench_prompt.txt:ro",
        ]
        if auth_dir is not None:
            docker_cmd.extend(["-v", f"{auth_dir}:/root/.local/share/polytoken/auth:rw"])
        docker_cmd.extend([task_img, "sleep", "infinity"])
        subprocess.run(docker_cmd, check=True, capture_output=True, text=True)

        if inkspren_url:
            pt_model = "inkspren/inkling-2-mini"
        elif albedo_bridge_url:
            short_name = model_id.split("/", 1)[-1]
            pt_model = f"albedo/{short_name}({effort})" if effort else f"albedo/{short_name}"
        else:
            pt_model = f"{model_id}({effort})" if effort else model_id
        agent_cmd = (
            "cd /app 2>/dev/null || cd /testbed 2>/dev/null || true; "
            "HOME=/root XDG_CONFIG_HOME=/root/.config XDG_DATA_HOME=/root/.local/share "
            f"polytoken exec --accept-license-terms --model '{pt_model}' --max-tool-turns {max_turns} "
            "--print-session-logs < /tmp/bench_prompt.txt"
        )
        # 2b. Record base HEAD SHA before agent runs (agent may git-commit its work!)
        base_sha_res = subprocess.run(
            ["docker", "exec", cname, "bash", "-lc", "cd /app && git config --global --add safe.directory /app && git rev-parse HEAD"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        base_sha = base_sha_res.stdout.strip() or "HEAD"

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

        # 3. Extract git diff vs base_sha (captures both committed AND uncommitted/untracked changes)
        diff_res = subprocess.run(
            [
                "docker", "exec", cname, "bash", "-lc",
                f"cd /app && git config --global --add safe.directory /app && git add -A && git diff --cached --binary {base_sha}",
            ],
            capture_output=True,
            timeout=120,
        )
        (artifacts_dir / "model.patch").write_bytes(diff_res.stdout)
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)

        # 4. Build separate verifier image (if tests/Dockerfile exists) and grade offline (--network=none)
        ver_df = task_dir / "tests" / "Dockerfile"
        grade_img = task_img
        if ver_df.exists():
            subprocess.run(
                [
                    "docker", "build", "-q",
                    "--build-arg", f"BASE_IMAGE={task_img}",
                    "-t", ver_img,
                    str(task_dir / "tests"),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=600,
            )
            grade_img = ver_img

        ver_res = subprocess.run(
            [
                "docker", "run", "--rm", "--network", "none",
                "-v", f"{task_dir / 'tests'}:/tests:ro",
                "-v", f"{verifier_logs}:/logs/verifier",
                "-v", f"{artifacts_dir}:/logs/artifacts:ro",
                grade_img,
                "bash", "-lc", "bash /tests/test.sh > /logs/verifier/test-stdout.txt 2>&1",
            ],
            timeout=1200,
            capture_output=True,
            text=True,
        )
        reward_val = read_maxxbench_reward(verifier_logs)
        if reward_val is not None and reward_val >= 0.0:
            passed = reward_val >= 1.0
            status = "ok"
        else:
            notes = f"reward={reward_val} (ag_rc={ag_res.returncode}, ver_rc={ver_res.returncode})"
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
        f"[maxxbench-pt] {task_name:40s} status={status:5s} passed={str(passed):5s} wall={wall_s:6.1f}s {notes}",
        flush=True,
    )
    return schema.make_record(
        suite="eval_maxxbench",
        task=f"maxxbench/{task_name}",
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


def run_pier_mode(args: argparse.Namespace) -> int:
    ensure_seed0_16()
    use_nw_direct = args.albedo_model.startswith("neuralwatt/")
    bridge = None
    run_env = os.environ.copy()
    if use_nw_direct:
        nw_key = pt_mod._load_host_polytoken_static_key("neuralwatt")
        if not nw_key:
            raise RuntimeError("Could not find providers.neuralwatt.auth.key in ~/.config/polytoken/config.yaml")
        base_url = "https://api.neuralwatt.com/v1"
        short_model = args.albedo_model.split("/", 1)[-1]
        model_arg = f"openai/{short_model}"
        run_env["OPENAI_API_KEY"] = nw_key
        run_env["OPENAI_BASE_URL"] = base_url
        run_env["OPENAI_API_BASE"] = base_url
        print(f"[maxxbench-pier] direct HTTPS to {base_url} (model={model_arg}, model_class=litellm)", flush=True)
    else:
        albedo_url, albedo_tok = harbor_mod.load_albedo_daemon()
        port = harbor_mod.pick_free_port("172.17.0.1")
        use_alias = "codex" in args.albedo_model.lower()
        bridge = harbor_mod.start_albedo_bridge(
            "172.17.0.1",
            port,
            albedo_url,
            albedo_tok,
            rewrite_model=args.albedo_model if use_alias else "",
        )
        base_url = f"http://172.17.0.1:{port}/v1"
        model_arg = "openai/albedo-chat-model" if use_alias else f"openai/{args.albedo_model}"
        run_env["OPENAI_API_KEY"] = "albedo-bridge"
        run_env["OPENAI_BASE_URL"] = base_url
        run_env["OPENAI_API_BASE"] = base_url
        print(f"[maxxbench-pier] albedo bridge listening on {base_url} -> {albedo_url}", flush=True)

    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.albedo_model).strip("_")
    ts = time.strftime("%Y%m%d_%H%M%S")
    job_name = f"maxxbench_{slug}_{args.effort}_{ts}"
    jobs_dir = harbor_mod.HARBOR_JOBS_ROOT
    jobs_dir.mkdir(parents=True, exist_ok=True)

    try:
        with tempfile.TemporaryDirectory(prefix="inkspren_mb_") as td:
            reg_path = Path(td) / "litellm_registry.json"
            entry = {
                "max_tokens": 128000,
                "max_input_tokens": 400000,
                "max_output_tokens": 128000,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
                "litellm_provider": "openai",
                "mode": "chat",
                "supports_function_calling": True,
                "supports_parallel_function_calling": True,
                "supports_prompt_caching": True,
                "supports_reasoning": True,
            }
            reg_dict = {
                args.albedo_model: entry,
                f"openai/{args.albedo_model}": entry,
                "albedo-chat-model": entry,
                "openai/albedo-chat-model": entry,
            }
            if use_nw_direct:
                short_model = args.albedo_model.split("/", 1)[-1]
                reg_dict[short_model] = entry
                reg_dict[f"openai/{short_model}"] = entry
            reg_path.write_text(json.dumps(reg_dict, indent=2), encoding="utf-8")
            cmd = [
                "uv", "run", "run.py", "run",
                "-p", str(MAXXBENCH_16_DIR),
                "--agent", "mini-swe-agent",
                "--model", model_arg,
                "--jobs-dir", str(jobs_dir),
                "--job-name", job_name,
                "--n-concurrent", str(args.n_concurrent),
                "--force-build",
                "--timeout-multiplier", "2.0",
                "--ae", f"OPENAI_BASE_URL={base_url}",
                "--ae", f"OPENAI_API_BASE={base_url}",
                "--ak", "model_class=litellm",
                "--ak", f"reasoning_effort={args.effort}",
                "--ak", "cost_limit=0",
                "--ak", "max_tokens=128000",
                "--ak", f"litellm_model_registry_file={reg_path}",
            ]
            for pat in args.include:
                cmd.extend(["--include-task-name", pat])
            print("[maxxbench-pier] launching:\n  " + " ".join(cmd), flush=True)
            rc = subprocess.run(cmd, cwd=str(MAXXBENCH_REPO), env=run_env).returncode
            print(f"[maxxbench-pier] Pier exited with code {rc}", flush=True)
    finally:
        if bridge is not None:
            bridge.shutdown()
            bridge.server_close()

    job_dir = jobs_dir / job_name
    out_jsonl = schema.RESULTS_DIR / f"eval_maxxbench_{slug}_{args.effort}.jsonl"
    recs: list[dict[str, Any]] = []
    for tf in sorted(job_dir.glob("*/result.json")):
        tr = json.loads(tf.read_text(encoding="utf-8"))
        tname = str(tr.get("task_name") or tf.parent.name).split("__")[0]
        vr = tr.get("verifier_result") or {}
        rewards = vr.get("rewards") or {}
        rw = None
        if isinstance(rewards, dict) and rewards:
            v0 = rewards.get("reward", next(iter(rewards.values())))
            try:
                rw = float(v0)
            except Exception:
                rw = None
        exc = tr.get("exception_info")
        exc_type = str(exc.get("exception_type") or "") if isinstance(exc, dict) else ""
        has_grade = rw is not None and (exc is None or exc_type == "AgentTimeoutError")
        passed = bool(has_grade and rw >= 1.0)
        status = "ok" if has_grade else "error"
        rec = schema.make_record(
            suite="eval_maxxbench",
            task=f"maxxbench/{tname}",
            model=args.albedo_model,
            config={
                "arm": slug,
                "label": f"{args.albedo_model} (Pier 0.3.1 / mini-swe-agent, effort={args.effort})",
                "kv_mode": "remote_api",
                "effort": args.effort,
                "harness": "pier-0.3.1/mini-swe-agent",
            },
            metrics={
                "passed": passed if status == "ok" else None,
                "score": rw,
                "wall_s": harbor_mod._parse_iso_duration(tr.get("started_at"), tr.get("finished_at")),
                "notes": exc_type,
            },
            status=status,
        )
        recs.append(rec)
    with out_jsonl.open("a", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = [r for r in recs if r["status"] == "ok"]
    p_cnt = sum(1 for r in ok if r["metrics"].get("passed") is True)
    print(f"[maxxbench-pier] DONE: {p_cnt}/{len(ok)} ({100.0*p_cnt/max(1,len(ok)):.1f}%) · {len(recs)-len(ok)} err -> {out_jsonl}", flush=True)
    if args.rebuild_report:
        subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks" / "report" / "build_report.py")], check=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pier", "polytoken"], required=True)
    ap.add_argument("--albedo-model", default="codex/gpt-6-luna")
    ap.add_argument("--local-inkspren", action="store_true")
    ap.add_argument("--binary", default=str(REPO_ROOT / "target" / "release" / "inkspren"))
    ap.add_argument("--effort", default="high")
    ap.add_argument("--n-concurrent", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=150)
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--include", action="append", default=[])
    ap.add_argument("--rebuild-report", action="store_true")
    args = ap.parse_args()

    if args.mode == "pier":
        return run_pier_mode(args)

    tasks = ensure_seed0_16()
    polytoken_bin = Path("/home/orual/.local/bin/polytoken")
    use_codex_native = (not args.local_inkspren) and args.albedo_model.startswith("codex/")
    use_nw_native = (not args.local_inkspren) and args.albedo_model.startswith("neuralwatt/")
    auth_dir = (Path.home() / ".local" / "share" / "polytoken" / "auth") if use_codex_native else None
    workers = 1 if args.local_inkspren else max(1, args.n_concurrent)

    ink_proc: subprocess.Popen[bytes] | None = None
    inkspren_url = ""
    bridge = None
    albedo_bridge_url = ""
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
    elif not use_codex_native and not use_nw_native:
        albedo_url, albedo_tok = harbor_mod.load_albedo_daemon()
        port = harbor_mod.pick_free_port("172.17.0.1")
        bridge = harbor_mod.start_albedo_bridge("172.17.0.1", port, albedo_url, albedo_tok)
        albedo_bridge_url = f"http://172.17.0.1:{port}/v1"
        print(f"[maxxbench-pt] albedo bridge listening on {albedo_bridge_url} -> {albedo_url}", flush=True)

    ts = time.strftime("%Y%m%d_%H%M%S")
    slug = "kv8_default" if args.local_inkspren else re.sub(r"[^a-zA-Z0-9._-]+", "_", args.albedo_model)
    run_dir = OUT_LOGS_ROOT / f"{slug}_polytoken_{args.effort}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = schema.RESULTS_DIR / f"eval_maxxbench_{slug}_polytoken_{args.effort}.jsonl"

    recs: list[dict[str, Any]] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(
                    run_one_polytoken_task,
                    task_name=t,
                    model_id=args.albedo_model,
                    effort=args.effort,
                    polytoken_bin=polytoken_bin,
                    auth_dir=auth_dir,
                    inkspren_url=inkspren_url,
                    albedo_bridge_url=albedo_bridge_url,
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
        if bridge is not None:
            bridge.shutdown()
            bridge.server_close()
        if ink_proc is not None:
            ink_proc.terminate()
            try:
                ink_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                ink_proc.kill()

    ok = [r for r in recs if r["status"] == "ok"]
    p_cnt = sum(1 for r in ok if r["metrics"].get("passed") is True)
    print(f"[maxxbench-pt] DONE: {p_cnt}/{len(ok)} ({100.0*p_cnt/max(1,len(ok)):.1f}%) · {len(recs)-len(ok)} err -> {out_jsonl}", flush=True)
    if args.rebuild_report:
        subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks" / "report" / "build_report.py")], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
