"""Submit or inspect the authorized four-card loop continuations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time


RUN = Path("/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1")
REPO = Path(__file__).resolve().parents[4]
RECEIPTS = RUN / "receipts"
RELEASE = "acp_pairwise_20261207"
ARMS = {
    "fixed_r2_matched": ("r2-control", 41000),
    "fixed_r3_parallel": ("r3-control", 51000),
    "paired_r4_finish": ("r4-resume", 51000),
}
COMPAT = RUN.parents[1] / "experiments/20260808_online_spectral_router_30b_v1/scripts/sco_acp_compat.sh"


@contextmanager
def management_env():
    with socket.socket() as reserving:
        reserving.bind(("127.0.0.1", 0))
        port = reserving.getsockname()[1]
    env = {**os.environ, "ACP_COMPAT_PORT": str(port)}
    server = subprocess.Popen(["python", str(RECEIPTS / "workspace_compat.py")], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(35):
            try:
                with socket.create_connection(("127.0.0.1", port), 0.2):
                    break
            except OSError:
                time.sleep(0.15)
        else:
            raise RuntimeError("ACP client compatibility service did not start")
        yield env
    finally:
        server.terminate()
        server.wait(timeout=5)


def platform(job, env):
    result = subprocess.run(["bash", str(COMPAT), "acp", "jobs", "describe", "--workspace-name",
                             "share-space", "-o", "json", job], env=env, text=True,
                            capture_output=True, timeout=25)
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    data = json.loads(result.stdout)
    return {key: data[key] for key in ("state", "start_time", "complete_time", "update_time") if key in data}


def accepted(arm):
    suffix, _ = ARMS[arm]
    for path in sorted(RECEIPTS.glob(f"submit-loop-pairwise-1207-{suffix}-a*.json"), reverse=True):
        data = json.loads(path.read_text())
        if data["status"] == "SUBMITTED":
            match = re.search(r"\bpt-[a-z0-9]+\b", data["raw_output"])
            if match:
                return match.group(), path
    return None, None


def progress(arm):
    last_train, last_eval, end = None, None, None
    folder = RUN / arm
    log = folder / "log.jsonl"
    if log.exists():
        for line in log.read_bytes().replace(b"\0", b"").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row["kind"] == "train":
                last_train = row
            elif row["kind"] == "eval":
                last_eval = row
            elif row["kind"] == "end":
                end = row
    checkpoint = folder / "latest.pt"
    completion = RECEIPTS / f"{arm}_pairwise_completed.json"
    return dict(train_step=last_train["step"] if last_train else None,
                train_loss=last_train["train/loss"] if last_train else None,
                tokens_per_sec=last_train.get("train/tokens_per_sec") if last_train else None,
                eval_step=last_eval["step"] if last_eval else None,
                eval_loss=last_eval["eval/loss"] if last_eval else None,
                checkpoint=checkpoint.readlink().name if checkpoint.is_symlink() and checkpoint.is_file() else None,
                final=(folder / "final.pt").is_file(), end=end, completion=completion.is_file())


def submit(arm, attempt, execute):
    suffix, _ = ARMS[arm]
    name = f"loop-pairwise-1207-{suffix}-a{attempt:02d}"
    launch = REPO / "templates/execution/acp_submit_template.sh"
    with (RECEIPTS / "submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with management_env() as env:
            if execute:
                assert json.loads((RECEIPTS / "pairwise_20261207_preflight.json").read_text())["status"] == "PASS"
                if list(RECEIPTS.glob(f"submit-{name}-*.json")):
                    raise RuntimeError(f"A submission receipt already exists for {name}")
                if (RUN / arm / "final.pt").exists():
                    raise RuntimeError(f"{arm} already has a final checkpoint")
                previous, _ = accepted(arm)
                if previous and platform(previous, env)["state"] not in ("FAILED", "SUSPENDED"):
                    raise RuntimeError(f"Previous job {previous} is not terminal")
            env.update(SCO_PROFILE="5090-4-spot", SCO_IMAGE="shphd-lite-0911", JOB_NAME=name,
                       REMOTE_DIR=str(RUN / f"release_{RELEASE}"), RUN_ROOT=str(RECEIPTS),
                       POD_LOG_DIR=str(RECEIPTS / "pod"), DRY_RUN="0" if execute else "1",
                       ALLOW_SUBMIT="1", PROTOCOL_APPROVED="1", SMOKE_GATE_PASSED="1",
                       REMOTE_CMD=f"LOOP_ATTEMPT={suffix}-{attempt:02d} LOOP_PER_NODE=4 "
                                  f"LOOP_RELEASE={RELEASE} LOOP_PAIRWISE={arm} bash worker.sh")
            subprocess.run(["bash", str(launch)], env=env, check=True)


def current():
    rows = []
    with management_env() as env, ThreadPoolExecutor(max_workers=3) as pool:
        futures = {}
        for arm in ARMS:
            job, path = accepted(arm)
            futures[arm] = (job, path, pool.submit(platform, job, env) if job else None)
        for arm, (job, path, lookup) in futures.items():
            row = dict(arm=arm, job=job, receipt=str(path) if path else None, **progress(arm))
            if lookup:
                try:
                    row.update(lookup.result())
                except Exception as error:
                    row["query_error"] = str(error)
            rows.append(row)
    return rows


def status():
    for row in current():
        print(json.dumps(row, ensure_ascii=False))


def monitor():
    history = RECEIPTS / "pairwise_20261207_monitor.jsonl"
    last = {}
    while True:
        observed = datetime.now(timezone.utc).isoformat()
        try:
            rows = current()
        except (OSError, RuntimeError) as error:
            print(f"{observed} status query will retry: {error}", flush=True)
            time.sleep(50)
            continue
        with history.open("a") as handle:
            for row in rows:
                row["observed_at_utc"] = observed
                line = json.dumps(row, ensure_ascii=False)
                handle.write(line + "\n")
                key = (row["job"], row.get("state"), row["eval_step"], row["completion"], row.get("query_error"))
                if key != last.get(row["arm"]):
                    print(line, flush=True)
                    last[row["arm"]] = key
        if all(row["completion"] and row["final"] and row["eval_step"] == ARMS[row["arm"]][1] for row in rows):
            return
        time.sleep(50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    start = sub.add_parser("submit")
    start.add_argument("arm", choices=ARMS)
    start.add_argument("--attempt", type=int, default=1)
    start.add_argument("--execute", action="store_true")
    sub.add_parser("status")
    sub.add_parser("monitor")
    args = parser.parse_args()
    if args.action == "submit":
        submit(args.arm, args.attempt, args.execute)
    elif args.action == "status":
        status()
    else:
        monitor()
