# FP32 PLA checkpoint and rate8 timeout reproduction

This directory reproduces the PR82 PLA checkpoint timeout on real 20K serving inputs. It does **not** enable the Triton checkpoint fallback and does not apply any BF16-resident or Decode compatibility patch.

## Exact versions

- PLA PR82 head: `d1641fa530075a3c2156d265ceba3a479e83b2c1`
- PLA base: `9ba5099f7cc857c750f7a580ec64d694addb22ed`
- Raw PR82 wheel SHA256: `e922e0c94b7d5539b265d92a2b02d9a1e5b4dee63ca5adec28381011e7c06947`
- Torch: 2.13
- PPU SDK: 2.2.1 / SM89
- Model: `/f-model/GLM-5.3-Flash-Quant-W-FP8-PerChannel-A-FP8-PerToken`
- Public checkpoint: FP32
- Resident accumulation: FP32
- Verified execution: c87 Prefill CP8, c88 Decode DP8 and Router, Mooncake RDMA

The SGLang wrapper uses PLA for both ordinary prefill and sparse tracking. PR82 removed `state_accum_dtype` from the Python API, so the wrapper does not pass it.

## Build PR82 and install its wheel

```bash
export RUN=/o-work/lzs/GLM-5.3-Flash/1201/c87/pr82_repro
mkdir -p "$RUN"
git clone https://github.com/t-head/pla.git "$RUN/pla_source"
git -C "$RUN/pla_source" fetch origin pull/82/head
git -C "$RUN/pla_source" checkout d1641fa530075a3c2156d265ceba3a479e83b2c1

export PPU_ACTLIZE_DIR=/o-work/lzs/GLM-5.3-Flash/1130/c63/pla_pr80_ab/candidate_bf16/actlize
export PLA_BUILD_NAMESPACE=pla.decode,pla.decode.kda_mtp_sglang,pla.decode.kda_replayssm_vllm,pla.prefill.flashkdapro
cd "$RUN/pla_source"
python3 setup.py bdist_wheel
python3 -m pip install --no-deps --target "$RUN/runtime" "$RUN/pla_source/dist/pla-1.1.0-cp312-cp312-linux_x86_64.whl"
```

Set the integration paths before launching:

```bash
export PLA_REPRO_RUN_ROOT="$RUN"
export PLA_SGLANG_SOURCE=/path/to/sglang-for-sail
export PLA_PREVIOUS_RUNTIME=/o-work/lzs/GLM-5.3-Flash/1124/c87/runtime
export VLLM_PYTHON=/o-work/lzs/GLM-5.3-Flash/1107/c219/vllm_venv/bin/python
```

`launch_integrated.py` starts with FP32 public state and `--mamba-ssm-accum-dtype float32`.

## Start Prefill, Decode and Router

On c87:

```bash
python3 /path/to/sglang-for-sail/scripts/repro/pla_fp32_checkpoint/launch_integrated.py launch prefill --run-root "$RUN"
```

On c88:

```bash
python3 /path/to/sglang-for-sail/scripts/repro/pla_fp32_checkpoint/launch_integrated.py launch decode --run-root "$RUN"
python3 /path/to/sglang-for-sail/scripts/repro/pla_fp32_checkpoint/launch_integrated.py launch router --run-root "$RUN" --prefill-host 172.17.0.87 --decode-host 172.17.0.88
python3 /path/to/sglang-for-sail/scripts/repro/pla_fp32_checkpoint/wait_ready.py
```

Warm up the endpoint once:

```bash
bash /path/to/sglang-for-sail/scripts/repro/pla_fp32_checkpoint/warmup.sh
```

## Run rate8 and take the second round

The workload is fixed by `run_evaluations.py`:

- rate=8, seed=10801
- 500 prompts, 20 prefixes
- prefix length 17408, suffix length 3072, output length 200
- `cache_salt=run-004`
- cache flush before each round
- two independent rounds; compare round 2

```bash
python3 /path/to/sglang-for-sail/scripts/repro/pla_fp32_checkpoint/run_evaluations.py rate8
```

The current PR82 candidate fails in round 1 because of the KV waiting timeout, so the stock loop stops before round 2. To reproduce the explicit second round, stop and relaunch the same services, run warmup once, then execute:

```bash
python3 /path/to/sglang-for-sail/scripts/repro/pla_fp32_checkpoint/run_evaluations_second.py rate8
```

Stop services:

```bash
python3 /path/to/sglang-for-sail/scripts/repro/pla_fp32_checkpoint/launch_integrated.py stop router --run-root "$RUN"
python3 /path/to/sglang-for-sail/scripts/repro/pla_fp32_checkpoint/launch_integrated.py stop decode --run-root "$RUN"
python3 /path/to/sglang-for-sail/scripts/repro/pla_fp32_checkpoint/launch_integrated.py stop prefill --run-root "$RUN"
```

## Expected result

PR82 raw FP32 PLA checkpoint:

| Round | Audited | Successful | Generated tokens | Result |
|---|---:|---:|---:|---|
| R1 | 405 | 401 | 80,200 | KV waiting timeout after about 350 s |
| R2 | 403 | 401 | 80,200 | KV waiting timeout after about 350 s |

The timeout mechanism is:

1. Real inputs still take about 121.36 ms in the condition-dependent PLA repair path, while synthetic checkpoint inputs take about 1.69 ms.
2. KDA EXTEND and DRAFT layers amplify this into multi-second Prefill latency.
3. New work arrives at 8 requests/s, so Prefill queues grow.
4. Decode waits in `KVPoll.WaitingForInput` and aborts after 300 seconds without receiving KV.
5. The client then reports `Never received a valid chunk`.

The 300-second transfer timeout is a consequence of unsustainable Prefill, not a Mooncake root cause. Increasing the timeout only delays the failure.

External FP32 R2 on the same nodes completes 500/500:

- Output throughput: 1524.42 tok/s
- Mean TTFT: 6270.95 ms
- Mean TPOT: 16.58 ms

## Included evidence

- `results.json`: exact PR82 R1/R2 and external R2 results
- `unit_results.json`: dispatch, TC02, MTP, vLLM and operator results
- `source_manifest.json`: source hashes, API policy and raw wheel hash
- `launch_integrated.py`: FP32 PD startup and safe process-group shutdown
- `bench_fixed.py`: benchmark client with per-request audit
- `run_evaluations.py`: warmup/cache-flush and two-round protocol
- `run_evaluations_second.py`: explicit `repetition=2` path
- `wait_ready.py`, `warmup.sh`: readiness and warmup helpers

Raw PR82 tests already validated on PPU:

- Dispatch: 39 tests + 99 subtests
- TC02/checkpoint/Graph: 196/196
- SGLang MTP Decode: 33/33
- vLLM functional: 77/77
