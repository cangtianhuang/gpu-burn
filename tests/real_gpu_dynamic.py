"""Opt-in real-GPU integration test for adaptive pause and resume."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).parents[1]
DEVICE = int(os.environ.get("GPU_BURN_TEST_DEVICE", "0"))
STATE_DIR = Path(f"/tmp/gpu-burn-real-test-{os.getpid()}")
RECORD = STATE_DIR / "instance.json"


def read_state() -> str | None:
    try:
        record = json.loads(RECORD.read_text(encoding="utf-8"))
        return record["device_states"][str(DEVICE)]["state"]
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return None


def wait_for_state(expected: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if read_state() == expected:
            print(f"device {DEVICE}: {expected}", flush=True)
            return
        time.sleep(0.2)
    raise RuntimeError(
        f"device {DEVICE} did not reach {expected!r}; current state={read_state()!r}"
    )


def main() -> int:
    shutil.rmtree(STATE_DIR, ignore_errors=True)
    environment = os.environ.copy()
    environment["GPU_BURN_STATE_DIR"] = str(STATE_DIR)
    environment["PYTHONPATH"] = str(ROOT / "src")
    supervisor = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "gpu_burn",
            "run",
            "-d",
            str(DEVICE),
            "-m",
            "1024",
            "-u",
            "20",
            "-P",
            "0.2",
            "-R",
            "0.1",
            "-i",
            "0.03",
            "-p",
            "0.5",
            "-l",
            "2",
        ],
        cwd=ROOT,
        env=environment,
    )
    holder = None
    try:
        wait_for_state("running", 30)
        holder_code = (
            "import time,paddle; "
            f"paddle.set_device('gpu:{DEVICE}'); "
            "x=paddle.randn([8192,8192],dtype='float16'); "
            "y=paddle.randn([8192,8192],dtype='float16'); "
            f"paddle.device.synchronize('gpu:{DEVICE}'); "
            "print('external holder ready',flush=True); time.sleep(8)"
        )
        holder = subprocess.Popen([sys.executable, "-c", holder_code], env=environment)
        wait_for_state("paused", 30)
        if holder.wait(timeout=30) != 0:
            raise RuntimeError(f"external holder exited with {holder.returncode}")
        holder = None
        wait_for_state("running", 30)
        print("adaptive real-GPU test passed", flush=True)
        return 0
    finally:
        if holder is not None and holder.poll() is None:
            holder.terminate()
            holder.wait(timeout=10)
        if supervisor.poll() is None:
            supervisor.send_signal(signal.SIGTERM)
            try:
                supervisor.wait(timeout=30)
            except subprocess.TimeoutExpired:
                supervisor.kill()
                supervisor.wait(timeout=10)
        if supervisor.returncode != 0:
            raise RuntimeError(f"supervisor exited with {supervisor.returncode}")
        shutil.rmtree(STATE_DIR, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
