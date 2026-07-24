import math
import io
from pathlib import Path

import pytest

from gpu_burn import __version__
from gpu_burn import cli


class FakeProcess:
    next_pid = 1000

    def __init__(self):
        self.pid = FakeProcess.next_pid
        FakeProcess.next_pid += 1
        self.exitcode = None
        self.alive = False

    def start(self):
        self.alive = True

    def is_alive(self):
        return self.alive

    def join(self, timeout=None):
        if not self.alive:
            self.exitcode = 0

    def terminate(self):
        self.alive = False
        self.exitcode = -15

    def kill(self):
        self.alive = False
        self.exitcode = -9


class FakeEvent:
    def __init__(self):
        self.set_called = False

    def set(self):
        self.set_called = True


class FakeContext:
    def Event(self):
        return FakeEvent()

    def Process(self, **_kwargs):
        return FakeProcess()


def test_utilization_defaults_to_100_percent():
    args = cli.build_parser().parse_args(["run"])
    assert args.utilization == 100.0
    assert cli.calculate_idle_seconds(2.0, args.utilization) == 0.0


def test_utilization_controls_compute_duty_cycle():
    assert cli.calculate_idle_seconds(2.0, 50.0) == pytest.approx(2.0)
    assert cli.calculate_idle_seconds(2.0, 25.0) == pytest.approx(6.0)


@pytest.mark.parametrize("value", [0.0, -1.0, 100.1, math.inf, math.nan])
def test_utilization_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="--util"):
        cli.validate_utilization(value)


def test_device_list_supports_ranges_and_deduplicates():
    assert cli.parse_device_list("0,2-3,2", available=4) == [0, 2, 3]


@pytest.mark.parametrize("spec", ["3-1", "4", "-1", ""])
def test_device_list_rejects_invalid_values(spec):
    with pytest.raises(ValueError):
        cli.parse_device_list(spec, available=4)


def test_background_command_uses_installed_module_and_preserves_arguments():
    args = cli.build_parser().parse_args(
        [
            "start", "--devs", "0,2", "--util", "37.5",
            "--pause", "5", "--resume", "2", "--idle", "10",
        ]
    )
    command = cli.workload_command("run", args)
    assert command[:4] == [cli.sys.executable, "-m", "gpu_burn", "run"]
    assert command[command.index("--devs") + 1] == "0,2"
    assert command[command.index("--util") + 1] == "37.5"
    assert command[command.index("--pause") + 1] == "5.0"
    assert command[command.index("--resume") + 1] == "2.0"
    assert command[command.index("--idle") + 1] == "10.0"


def test_version_has_single_source():
    assert cli.build_parser().parse_args(["status"]).command == "status"
    assert __version__ == "2.2.1"


def test_start_summary_shows_devices_workload_and_adaptive_policy(capsys, tmp_path):
    record = {
        "pid": 42,
        "devices": [0, 2],
        "workers": [{"device": 0, "pid": 100}],
        "device_states": {
            "0": {"state": "running", "external_memory_percent": None},
            "2": {"state": "paused", "external_memory_percent": 6.25},
        },
        "matrix_size": 16384,
        "dtype": "float16",
        "utilization": 100,
        "pause_percent": 5,
        "resume_percent": 2,
        "idle_minutes": 5,
        "poll_interval": 1,
    }

    cli.print_start_summary(record, tmp_path / "gpu-burn.log")

    output = capsys.readouterr().out
    assert "gpu-burn 2.2.1 started" in output
    assert "2 selected, 1 running, 1 paused" in output
    assert "gpu:0" in output and "running (pid 100)" in output
    assert "gpu:2" in output and "external memory 6.250%" in output
    assert "16384x16384 float16, util 100%" in output
    assert "pause >= 5%, resume <= 2%, idle 5 min, poll 1s" in output


def test_spinner_animates_and_restores_cursor(monkeypatch):
    class TTY(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.delenv("GPU_BURN_NO_SPINNER", raising=False)
    stream = TTY()
    spinner = cli.Spinner("Starting", stream)
    spinner.start()
    spinner.tick()
    spinner.finish("Ready")
    output = stream.getvalue()
    assert "⠋" in output and "⠙" in output
    assert "✓" in output and "Ready" in output
    assert "\x1b[?25l" in output and "\x1b[?25h" in output


def test_spinner_uses_plain_text_when_disabled(monkeypatch):
    monkeypatch.setenv("GPU_BURN_NO_SPINNER", "1")
    stream = io.StringIO()
    spinner = cli.Spinner("Starting", stream)
    spinner.start()
    spinner.finish("Ready")
    assert stream.getvalue() == "Starting\n"


def test_common_short_options():
    args = cli.build_parser().parse_args(
        ["run", "-d", "1", "-m", "1024", "-t", "float32",
         "-l", "5", "-u", "50", "-P", "5", "-R", "2", "-i", "10", "-p", "2"]
    )
    assert (args.devices, args.matrix_size, args.dtype) == ("1", 1024, "float32")
    assert (args.log_interval, args.utilization) == (5, 50)
    assert (args.pause_percent, args.resume_percent) == (5, 2)
    assert (args.idle_minutes, args.poll_interval) == (10, 2)


def test_query_external_memory_excludes_gpu_burn_workers(monkeypatch):
    output = "GPU-a, 10, 256\nGPU-a, 11, 128\nGPU-b, 12, 64\n"
    monkeypatch.setattr(cli, "run_nvidia_smi", lambda _query: output)
    usage = cli.query_external_memory_mib({0: "GPU-a", 1: "GPU-b"}, {10, 12})
    assert usage == {0: 128.0, 1: 0.0}


def test_query_gpu_uuids_respects_visible_device_remapping(monkeypatch):
    monkeypatch.setattr(
        cli, "run_nvidia_smi", lambda _query: "0, GPU-a, 1000\n1, GPU-b, 2000\n2, GPU-c, 3000\n"
    )
    assert cli.query_gpu_uuids("2,0") == {0: "GPU-c", 1: "GPU-a"}
    assert cli.query_gpu_uuids("GPU-b,GPU-c") == {0: "GPU-b", 1: "GPU-c"}


def test_query_external_memory_rejects_bad_output(monkeypatch):
    monkeypatch.setattr(cli, "run_nvidia_smi", lambda _query: "GPU-a, bad, 12")
    with pytest.raises(RuntimeError, match="invalid process memory"):
        cli.query_external_memory_mib({0: "GPU-a"}, set())


def test_external_memory_percentage_uses_total_device_memory(monkeypatch):
    monkeypatch.setattr(cli, "query_external_memory_mib", lambda *_args: {0: 50, 1: 500})
    info = {0: cli.GPUInfo("GPU-a", 1000), 1: cli.GPUInfo("GPU-b", 2000)}
    assert cli.query_external_memory_percent(info, set()) == {0: 5.0, 1: 25.0}


def test_external_percentage_is_confirmed_before_pausing(monkeypatch):
    samples = iter([{0: 5.0}, {0: 0.0}])
    monkeypatch.setattr(cli, "query_external_memory_percent", lambda *_args: next(samples))
    monkeypatch.setattr(cli.time, "sleep", lambda _seconds: None)
    info = {0: cli.GPUInfo("GPU-a", 1000)}
    assert cli.query_external_percent_with_retry(info, set()) == {0: 0.0}


@pytest.mark.parametrize("pause,resume", [(0, 0), (101, 1), (5, 5), (5, 10)])
def test_adaptive_thresholds_require_valid_hysteresis(pause, resume):
    with pytest.raises(ValueError):
        cli.validate_adaptive_thresholds(pause, resume)


def test_find_nvidia_smi_honors_explicit_override(monkeypatch):
    monkeypatch.setattr(cli, "NVIDIA_SMI", "/custom/nvidia-smi")
    assert cli.find_nvidia_smi() == "/custom/nvidia-smi"


def test_paddle_gpu_preflight_parses_device_count(monkeypatch):
    result = cli.subprocess.CompletedProcess([], 0, "4\n", "")
    monkeypatch.setattr(cli.subprocess, "run", lambda *_args, **_kwargs: result)
    assert cli.query_paddle_gpu_count() == 4


def test_paddle_gpu_preflight_reports_failure(monkeypatch):
    result = cli.subprocess.CompletedProcess([], 1, "", "ImportError: no paddle\n")
    monkeypatch.setattr(cli.subprocess, "run", lambda *_args, **_kwargs: result)
    with pytest.raises(RuntimeError, match="no paddle"):
        cli.query_paddle_gpu_count()


def workload_args(*extra):
    return cli.build_parser().parse_args(["run", *extra])


def test_reconcile_pauses_only_busy_device(monkeypatch):
    context = FakeContext()
    args = workload_args("-P", "5", "-R", "2", "-i", "10")
    states = {0: cli.WorkerState(0), 1: cli.WorkerState(1)}
    cli.start_worker(states[0], args, context)
    cli.start_worker(states[1], args, context)
    monkeypatch.setattr(cli, "stop_worker", lambda state, timeout=15: setattr(state, "process", None))

    cli.reconcile_workers(states, {0: 6, 1: 0}, args, context, now=100)

    assert states[0].process is None
    assert states[0].external_memory_percent == 6
    assert states[1].process is not None


def test_reconcile_restarts_after_continuous_idle_period():
    context = FakeContext()
    args = workload_args("-P", "5", "-R", "2", "-i", "0.1")
    state = cli.WorkerState(0, external_memory_percent=6)
    states = {0: state}

    cli.reconcile_workers(states, {0: 0}, args, context, now=100)
    assert state.process is None
    assert state.idle_since == 100
    cli.reconcile_workers(states, {0: 3}, args, context, now=105)
    assert state.idle_since is None
    cli.reconcile_workers(states, {0: 0}, args, context, now=110)
    cli.reconcile_workers(states, {0: 0}, args, context, now=115.9)
    assert state.process is None
    cli.reconcile_workers(states, {0: 0}, args, context, now=116)
    assert state.process is not None


def test_state_directory_uses_override(monkeypatch, tmp_path):
    state = tmp_path / "state"
    monkeypatch.setenv("GPU_BURN_STATE_DIR", str(state))
    assert cli.state_dir() == state
    assert state.stat().st_mode & 0o777 == 0o700


def test_stale_record_is_removed(monkeypatch, tmp_path):
    record = tmp_path / "instance.json"
    record.write_text('{"pid": 99999999, "uid": 0, "proc_start_time": 1}')
    monkeypatch.setattr(cli, "instance_is_alive", lambda _record: False)
    cli.remove_stale_record(record)
    assert not record.exists()


def test_project_declares_gpu_paddle_dependency():
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    content = pyproject.read_text(encoding="utf-8")
    assert '"paddlepaddle-gpu>=2.6.2,<4.0.0"' in content
    assert 'version = {attr = "gpu_burn.__version__"}' in content
