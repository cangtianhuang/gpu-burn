import math
import io
import os
import sys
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
    assert __version__ == "2.3.0"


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
    assert "gpu-burn 2.3.0 started" in output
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


def test_node_identity_ranks_by_endpoint_position(monkeypatch):
    monkeypatch.setenv("PADDLE_TRAINERS", "10.0.0.2:8080,10.0.0.1:8080")
    monkeypatch.delenv("PADDLE_TRAINER_ENDPOINTS", raising=False)
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "1")
    monkeypatch.setattr(cli, "local_ip_addresses", lambda: ["10.0.0.1"])
    identity = cli.node_identity()
    assert (identity.rank, identity.ip) == (1, "10.0.0.1")


def test_node_identity_falls_back_to_mpi_rank(monkeypatch):
    monkeypatch.delenv("PADDLE_TRAINERS", raising=False)
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "3")
    monkeypatch.setattr(cli, "local_ip_addresses", lambda: ["192.168.1.5"])
    identity = cli.node_identity()
    assert (identity.rank, identity.ip) == (3, "192.168.1.5")
    assert identity.tag == "rank=3 ip=192.168.1.5"


def test_endpoint_list_uses_first_populated_variable(monkeypatch):
    monkeypatch.setenv("PADDLE_TRAINERS", "10.0.0.1:80,10.0.0.2:80,10.0.0.1:81")
    monkeypatch.delenv("GPUTRAINER_ENDPOINTS", raising=False)
    monkeypatch.delenv("PADDLE_TRAINER_ENDPOINTS", raising=False)
    monkeypatch.delenv("TRAINER_INSTANCES", raising=False)
    assert cli.endpoint_ip_list() == ["10.0.0.1", "10.0.0.2"]


def test_node_line_is_parseable(monkeypatch):
    monkeypatch.setattr(cli, "node_identity", lambda: cli.NodeIdentity(0, "10.0.0.1"))
    line = cli.node_line_fields("start", 0, state="running", devices=4, pid=None)
    assert line.startswith("GPU_BURN_NODE rank=0 ip=10.0.0.1 action=start rc=0")
    assert "pid=" not in line
    fields = cli.parse_node_line(line)
    assert fields["state"] == "running" and fields["devices"] == "4"
    assert cli.parse_node_line("unrelated output") is None


def test_cluster_command_fans_out_one_worker_per_node(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("GPU_BURN_STATE_DIR", "/tmp/state")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    args = cli.build_parser().parse_args(["start", "--cluster", "-d", "0,1", "-u", "40"])
    command = cli.cluster_command("mpirun", "start", args)
    assert command[0] == "mpirun"
    forwarded = [command[i + 1] for i, part in enumerate(command) if part == "-x"]
    assert forwarded[0] == "GPU_BURN_NODE_WORKER"
    assert "PATH" in forwarded
    assert "GPU_BURN_STATE_DIR" in command
    assert command[command.index("-m") + 2] == "start"
    assert command[command.index("--start-wait") + 1] == "30.0"
    assert command[command.index("--devs") + 1] == "0,1"
    assert command[command.index("--util") + 1] == "40.0"
    assert "--cluster" not in command


def test_cluster_worker_arguments_cover_every_action():
    parser = cli.build_parser()
    stop = parser.parse_args(["stop", "--cluster", "-T", "5", "-f"])
    assert cli.cluster_worker_arguments("stop", stop) == ["-T", "5.0", "-f"]
    logs = parser.parse_args(["logs", "--cluster", "-n", "7"])
    assert cli.cluster_worker_arguments("logs", logs) == ["-n", "7"]
    status = parser.parse_args(["status", "--cluster"])
    assert cli.cluster_worker_arguments("status", status) == []


def test_cluster_return_code_follows_node_states():
    running = [{"rc": "0", "state": "running"}]
    stopped = [{"rc": "3", "state": "stopped"}]
    failed = [{"rc": "1", "state": "failed"}]
    assert cli.cluster_return_code("start", running) == 0
    assert cli.cluster_return_code("start", failed) == 1
    assert cli.cluster_return_code("status", running) == 0
    assert cli.cluster_return_code("status", stopped) == 3
    assert cli.cluster_return_code("status", running + stopped) == 1
    assert cli.cluster_return_code("start", []) == 1


def test_output_prefixer_tags_child_process_output(tmp_path):
    target = tmp_path / "out.txt"
    with target.open("w") as handle:
        saved = os.dup(1)
        try:
            os.dup2(handle.fileno(), 1)
            prefixer = cli.OutputPrefixer("rank=1 ip=10.0.0.2")
            prefixer.start()
            try:
                for message in ("first", "second"):
                    cli.subprocess.run(
                        [sys.executable, "-c", f"print('{message}')"], check=False
                    )
            finally:
                prefixer.stop()
        finally:
            os.dup2(saved, 1)
            os.close(saved)
    assert target.read_text() == "rank=1 ip=10.0.0.2 | first\nrank=1 ip=10.0.0.2 | second\n"


def test_cluster_status_reports_stopped_nodes(monkeypatch, tmp_path):
    record = tmp_path / "instance.json"
    record.write_text(
        '{"pid": 99999999, "uid": 0, "proc_start_time": 1, "gpus": 4, "devices": [0],'
        ' "matrix_size": 16384, "dtype": "float16", "started_at": "now", "workers": [],'
        ' "device_states": {"0": {"state": "paused", "external_memory_percent": 6.0}}}'
    )
    monkeypatch.setenv("GPU_BURN_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "instance_is_alive", lambda _record: False)
    assert cli.node_status_fields()["state"] == "stopped"
    monkeypatch.setattr(cli, "instance_is_alive", lambda _record: True)
    monkeypatch.setattr(cli, "process_matches", lambda _record: True)
    fields = cli.node_status_fields()
    assert fields["state"] == "running" and fields["running"] == 0


def test_find_training_processes_matches_known_training_commands(tmp_path):
    for pid, cmdline in (
        (100, b"python\x20ernie5/pretrain.py\x20-cfg.yaml\x00"),
        (101, b"python\x20-m\x20paddle.distributed.launch\x20--nproc\x00"),
        (102, b"python\x20-m\x20gpu_burn\x20run\x00"),
    ):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "cmdline").write_bytes(cmdline)
    found = cli.find_training_processes(proc_root=tmp_path)
    assert [pid for pid, _cmdline in found] == [100, 101]


def test_training_patterns_default_to_the_reference_script(monkeypatch):
    monkeypatch.delenv("GPU_BURN_TRAINING_PATTERNS", raising=False)
    assert cli.training_patterns() == [
        "ernie5/pretrain.py",
        "paddle.distributed.launch",
    ]
    monkeypatch.setenv("GPU_BURN_TRAINING_PATTERNS", "my_train.py, other.py")
    assert cli.training_patterns() == ["my_train.py", "other.py"]


def test_start_refuses_to_run_next_to_training(monkeypatch):
    monkeypatch.setattr(
        cli, "find_training_processes", lambda *args, **kwargs: [(123, "python pretrain.py")]
    )
    with pytest.raises(RuntimeError, match="training is running"):
        cli.ensure_training_absent(cli.build_parser().parse_args(["start"]))
    cli.ensure_training_absent(cli.build_parser().parse_args(["start", "--force"]))


def test_start_proceeds_when_no_training_is_found(monkeypatch):
    monkeypatch.setattr(cli, "find_training_processes", lambda *args, **kwargs: [])
    cli.ensure_training_absent(cli.build_parser().parse_args(["run"]))


def test_force_is_forwarded_to_the_supervisor():
    args = cli.build_parser().parse_args(["start", "--force"])
    assert "--force" in cli.workload_command("run", args)
    args = cli.build_parser().parse_args(["start"])
    assert "--force" not in cli.workload_command("run", args)


def test_training_scan_skips_the_shell_that_ran_gpu_burn(tmp_path):
    own = os.getpid()
    (tmp_path / str(own)).mkdir()
    (tmp_path / str(own) / "cmdline").write_bytes(b"zsh\x20-c\x20gpu-burn\x20start\x00")
    (tmp_path / "200").mkdir()
    (tmp_path / "200" / "cmdline").write_bytes(b"python\x20ernie5/pretrain.py\x00")
    found = cli.find_training_processes(proc_root=tmp_path)
    assert [pid for pid, _cmdline in found] == [200]


def test_ancestor_pids_stops_at_init(tmp_path):
    assert os.getpid() in cli.ancestor_pids(tmp_path)


def test_default_mpirun_arguments_pin_one_process_per_node(monkeypatch):
    monkeypatch.delenv("GPU_BURN_MPIRUN_ARGS", raising=False)
    monkeypatch.setattr(cli, "command_output", lambda *a, **k: "mpirun (OpenRTE) 4.1.5")
    assert cli.default_mpirun_arguments("mpirun") == ["--map-by", "ppr:1:node"]
    monkeypatch.setattr(cli, "command_output", lambda *a, **k: "mpiexec (MPICH) 4.0")
    assert cli.default_mpirun_arguments("mpirun") == []
    monkeypatch.setenv("GPU_BURN_MPIRUN_ARGS", "--hostfile /etc/hosts")
    assert cli.default_mpirun_arguments("mpirun") == ["--hostfile", "/etc/hosts"]


def test_cluster_command_forwards_the_job_endpoint_list(monkeypatch):
    monkeypatch.setenv("PADDLE_TRAINERS", "10.0.0.1:80,10.0.0.2:80")
    monkeypatch.setenv("POD_INDEX", "1")
    forwarded = cli.forwarded_environment_names()
    assert "PADDLE_TRAINERS" in forwarded and "POD_INDEX" in forwarded
    monkeypatch.delenv("PADDLE_TRAINERS")
    monkeypatch.delenv("POD_INDEX")
    assert "PADDLE_TRAINERS" not in cli.forwarded_environment_names()


def test_training_pauses_devices_and_blocks_restart():
    context = FakeContext()
    args = workload_args("-P", "5", "-R", "2", "-i", "0.1")
    states = {0: cli.WorkerState(0), 1: cli.WorkerState(1)}
    cli.start_worker(states[0], args, context)
    cli.start_worker(states[1], args, context)
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(cli, "stop_worker", lambda state, timeout=15: setattr(state, "process", None))
    try:
        cli.reconcile_workers(states, {0: 0, 1: 0}, args, context, now=100, training_active=True)
        assert states[0].process is None and states[1].process is None
        cli.reconcile_workers(states, {0: 0, 1: 0}, args, context, now=200, training_active=True)
        assert states[0].idle_since is None
        cli.reconcile_workers(states, {0: 0, 1: 0}, args, context, now=300)
        assert states[0].idle_since == 300
    finally:
        monkeypatch.undo()


def test_node_summary_reports_rank_and_job_size(monkeypatch):
    monkeypatch.setattr(cli, "node_identity", lambda: cli.NodeIdentity(1, "10.0.0.9"))
    monkeypatch.setattr(cli, "endpoint_ip_list", lambda: ["10.0.0.8", "10.0.0.9"])
    assert cli.node_summary() == "rank=1 ip=10.0.0.9 (2 nodes in this job)"
    assert cli.cluster_hint() == "2 nodes in this job; 'gpu-burn status --cluster' shows all"
    monkeypatch.setattr(cli, "endpoint_ip_list", lambda: ["10.0.0.9"])
    assert cli.node_summary() == "rank=1 ip=10.0.0.9"
    assert cli.cluster_hint() is None


def test_start_summary_shows_the_node_and_the_cluster_hint(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cli, "node_identity", lambda: cli.NodeIdentity(0, "10.0.0.8"))
    monkeypatch.setattr(cli, "endpoint_ip_list", lambda: ["10.0.0.8", "10.0.0.9"])
    record = {
        "pid": 42,
        "devices": [0],
        "workers": [{"device": 0, "pid": 100}],
        "device_states": {"0": {"state": "running", "external_memory_percent": None}},
        "matrix_size": 16384,
        "dtype": "float16",
        "utilization": 100,
        "pause_percent": 5,
        "resume_percent": 2,
        "idle_minutes": 5,
        "poll_interval": 1,
    }
    cli.print_start_summary(record, tmp_path / "gpu-burn.log", "already running")
    output = capsys.readouterr().out
    assert "node       : rank=0 ip=10.0.0.8 (2 nodes in this job)" in output
    assert "cluster    : 2 nodes in this job" in output
