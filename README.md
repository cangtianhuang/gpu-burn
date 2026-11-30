# gpu-burn

`gpu-burn` runs a configurable matrix-multiplication workload on one or more
NVIDIA GPUs using PaddlePaddle. It dynamically yields each GPU when another
process starts using a configured percentage of device memory, then resumes after
that GPU has remained idle for the configured period.

This project is not related to the CUDA/C++ project
[`wilicc/gpu-burn`](https://github.com/wilicc/gpu-burn). It does not validate
calculation results and should not be used as a hardware fault or ECC diagnostic.

## Requirements

- Linux and Python 3.10 or newer
- NVIDIA GPU and a compatible CUDA driver
- **PaddlePaddle with CUDA support**

The PyPI package explicitly depends on `paddlepaddle-gpu>=2.6.2,<4.0.0`.
PaddlePaddle publishes different packages and indexes for some CUDA versions, so
install the build recommended by the
[official PaddlePaddle installation guide](https://www.paddlepaddle.org.cn/install/quick)
when the default PyPI build does not match your CUDA environment.

## Installation

Install from PyPI:

```bash
python -m pip install gpu-burn
```

For a CUDA-specific PaddlePaddle build, install PaddlePaddle first and then avoid
letting pip replace it:

```bash
# Install the appropriate paddlepaddle-gpu build from the official Paddle index.
python -m pip install --no-deps gpu-burn
```

Install from a source checkout:

```bash
python -m pip install .
```

## Usage

Run on all detected GPUs in the foreground at full utilization:

```bash
gpu-burn run
```

Select devices and target an approximate compute duty cycle:

```bash
gpu-burn run --devs 0,2-3 --util 60
```

Configure adaptive yielding with hysteresis. This pauses only the affected GPU
when external compute processes use at least 5% of its total memory. Its worker
restarts after usage remains at or below 2% for 5 continuous minutes:

```bash
gpu-burn run -d 0,2-3 -u 60 -P 5 -R 2 -i 5 -p 1
```

Run as a per-user background process:

```bash
gpu-burn start --gpus 2 --util 80
gpu-burn status
gpu-burn logs -f
gpu-burn stop
```

With no options, `gpu-burn start` selects every Paddle-visible GPU and uses:

- `16384x16384` float16 matrix multiplication
- 100% compute duty-cycle target
- pause at 5% external memory, resume at or below 2%
- 5 continuous idle minutes before restart
- 1-second monitoring interval

After the supervisor becomes ready, startup output includes the resolved GPU
count, each device's running or paused state, worker PIDs, workload, adaptive
policy, supervisor PID, and log path:

```text
✓ gpu-burn is ready

gpu-burn 2.3.0 started
  supervisor : pid 42000
  devices    : 2 selected, 2 running, 0 paused
  gpu:0      : running (pid 42010)
  gpu:1      : running (pid 42011)
  workload   : 16384x16384 float16, util 100%
  adaptive   : pause >= 5%, resume <= 2%, idle 5 min, poll 1s
  log        : /tmp/gpu-burn-1000/gpu-burn.log
```

On an interactive terminal, the first line is an animated spinner while Paddle
and NVIDIA devices are checked. Redirected output automatically uses plain text.
Set `GPU_BURN_NO_SPINNER=1` to disable animation explicitly.

The main workload options are:

| Option | Meaning | Default |
| --- | --- | --- |
| `-g`, `--gpus N` | Use the first `N` visible GPUs | all |
| `-d`, `--devs LIST` | Device IDs/ranges such as `0,2-3` | all |
| `-u`, `--util PERCENT` | Approximate compute duty cycle in `(0, 100]` | `100` |
| `-m`, `--size N` | Square matrix dimension | `16384` |
| `-t`, `--type TYPE` | `float16` or `float32` | `float16` |
| `-l`, `--log-int SECONDS` | Worker progress log interval | `30` |
| `-P`, `--pause PERCENT` | Pause at this external memory percentage | `5` |
| `-R`, `--resume PERCENT` | Start the idle timer at or below this percentage | `2` |
| `-i`, `--idle MINUTES` | Continuous idle minutes before restart | `5` |
| `-p`, `--poll SECONDS` | Memory polling interval | `1` |
| `-f`, `--force` | Start even when training runs on this node (`restart`: also stop without waiting) | off |

`--gpus` and `--devs` are mutually exclusive. Lower utilization is
implemented by alternating synchronized matrix multiplication with idle time, so
the value observed by monitoring tools can vary with sampling intervals and GPU
power-management behavior.

The supervisor queries `nvidia-smi` compute applications and excludes its own
worker PIDs. Memory from other compute processes is summed per selected GPU and
divided by that GPU's total physical memory. At `--pause`, only that GPU's
worker is stopped, which releases its PaddlePaddle tensors and GPU memory. Once
usage reaches `--resume` or lower, it must remain there for `--idle` minutes
before a new worker starts. `--resume` must be lower than `--pause`; this
hysteresis prevents repeated stop/start cycles near one threshold. Display-only
contexts absent from NVIDIA's compute-app list are not considered.
Numeric and UUID-based `CUDA_VISIBLE_DEVICES` remapping is honored, so CLI device
IDs remain the same logical IDs that PaddlePaddle exposes.

## Training detection

`start` and `run` refuse to start on a node where a training job is running, so
the default all-GPU workload never lands on a node that is training. The check
scans `/proc` for command lines containing `ernie5/pretrain.py` or
`paddle.distributed.launch`, skipping gpu-burn itself and the shell that
launched it:

```text
gpu-burn: training is running on this node (pid=1749334 python3 -c ... paddle.distributed.launch --fake);
refusing to start. Set GPU_BURN_TRAINING_PATTERNS to change the detection, or rerun with --force to start anyway
```

Set `GPU_BURN_TRAINING_PATTERNS` to a comma-separated list to change the
patterns, or pass `--force` to start anyway. The match is a substring of the
whole command line, so a shell, editor or `tail` that merely mentions a pattern
also blocks the start; that direction is deliberate, and `--force` is the
override. `restart -f` forces the stop *and* starts anyway.

With `--cluster` the check runs per node: a node that is training refuses while
the others start, and the summary names both the node and the matching process.

The check is repeated every 30 seconds while the supervisor runs, so a job that
starts after gpu-burn also gets the GPUs: every device is paused as soon as a
training process appears, and restarts only after the device stays at or below
`--resume` percent for `--idle` minutes once training is gone. The memory
threshold is the second line of defence, for processes that do not match a
pattern.

## Multi-node

`--cluster` runs the same command on every node of the current MPI job, one
process per node, through `mpirun`:

```bash
gpu-burn start --cluster
gpu-burn status --cluster
gpu-burn logs --cluster -f
gpu-burn restart --cluster -m 8192 -u 50
gpu-burn stop --cluster
```

Every node keeps its own state directory, supervisor, workers and log, so a
replaced or rebooted node starts clean while the others keep running. Output of
all nodes is merged and tagged with the node identity:

```text
gpu-burn 2.3.0 cluster start: 2 node(s)
  rank=0 ip=10.51.208.76 rc=0 state=running devices=4 running=4 paused=0 pid=1690874 log=/tmp/gpu-burn-0/gpu-burn.log
  rank=1 ip=10.51.208.84 rc=0 state=running devices=4 running=4 paused=0 pid=2325134 log=/tmp/gpu-burn-0/gpu-burn.log
```

The rank is the position of the node's IP in the job endpoint list
(`GPUTRAINER_ENDPOINTS`, `PADDLE_TRAINER_ENDPOINTS`, `TRAINER_INSTANCES` or
`PADDLE_TRAINERS`), falling back to `OMPI_COMM_WORLD_RANK`, `PMIX_RANK`,
`PMI_RANK` or `POD_INDEX` when the IP is not listed, which happens after a node
is replaced. The endpoint list and `POD_INDEX` are forwarded to every node, so
the fallback works on the remote nodes too. `start` returns once every node
reports a ready supervisor. `status` exits 0 when all nodes run, 3 when all are
stopped and 1 when they disagree; the other commands exit 0 only when every node
succeeded. On a loaded node the memory query can take longer than the default
15 s stop timeout, so `stop` may need `-T 30` or `--force`.

By default one process is placed on each node even when the launcher advertises
several slots per node (Open MPI: `--map-by ppr:1:node`), so a node never gets a
second supervisor that would collide with the one-instance lock.

Set `GPU_BURN_MPIRUN` to select a different launcher and `GPU_BURN_MPIRUN_ARGS`
to replace the default launcher arguments, for example
`--hostfile /etc/hosts`. `--cluster` is refused inside an MPI job; run it on the
launcher node.

## State and cleanup

Only one managed instance is allowed per user. Runtime state and logs are stored
under `$GPU_BURN_STATE_DIR`, `$XDG_RUNTIME_DIR/gpu-burn`, or
`/tmp/gpu-burn-$UID`, in that order. The directory is node-local, so a cluster
instance is tracked per node. `gpu-burn stop --force` sends `SIGKILL` if a
worker does not stop before the configured timeout.

## Development

The PEP 517 build requirement uses a compatible lower bound
(`setuptools>=77`) instead of pinning one exact backend release. An exact pin
makes builds byte-for-byte easier to reproduce, but also forces every source
installer to download that precise release and can unnecessarily break offline
or constrained environments. This pure-Python project does not need `wheel` in
`build-system.requires`; setuptools implements the wheel build hook itself.
Release CI pins the user-facing `build` and `twine` tools separately.

```bash
python -m pip install --no-deps -e .
python -m pytest
python -m build
```

Run the opt-in adaptive lifecycle test on a real GPU:

```bash
GPU_BURN_TEST_DEVICE=0 python tests/real_gpu_dynamic.py
```

## License

MIT
