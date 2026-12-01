# 复现 PR82 PLA checkpoint 超时问题

本文给出可直接执行的复现步骤。目标是复现 **PR82 原生 PLA checkpoint 在真实 20K 输入下导致的 rate8/KV 等待超时**，不是验证 Triton workaround。

## 1. 环境

本文使用：

- c87：Prefill CP8
- c88：Decode DP8 + Router + benchmark client
- 容器：`lzs_v0.5.23_1125`
- PPU：SM89，SDK 2.2.1，Torch 2.13
- 模型：`/f-model/GLM-5.3-Flash-Quant-W-FP8-PerChannel-A-FP8-PerToken`
- PLA PR82：`d1641fa530075a3c2156d265ceba3a479e83b2c1`
- Public checkpoint：FP32
- Resident accumulation：FP32
- **不使用 Triton checkpoint fallback，不使用 BF16 resident 或 Decode 兼容补丁**

先切换到复现分支：

```bash
export SGLANG_SRC=/o-work/lzs/opensource/sglang-for-sail
git -C "$SGLANG_SRC" switch lzs/pla-fp32-checkpoint-repro
```

设置输出目录和依赖路径：

```bash
export RUN=/o-work/lzs/GLM-5.3-Flash/1201/c87/pr82_repro
export PLA_REPRO_RUN_ROOT="$RUN"
export PLA_SGLANG_SOURCE="$SGLANG_SRC"
export PLA_PREVIOUS_RUNTIME=/o-work/lzs/GLM-5.3-Flash/1124/c87/runtime
export VLLM_PYTHON=/o-work/lzs/GLM-5.3-Flash/1107/c219/vllm_venv/bin/python
mkdir -p "$RUN"
```

## 2. 构建原始 PR82 wheel

在 c87 容器中执行：

```bash
docker exec -w "$RUN" lzs_v0.5.23_1125 bash -c '
  set -e
  git clone https://github.com/t-head/pla.git pla_source
  git -C pla_source fetch origin pull/82/head
  git -C pla_source checkout d1641fa530075a3c2156d265ceba3a479e83b2c1
  export PPU_ACTLIZE_DIR=/o-work/lzs/GLM-5.3-Flash/1130/c63/pla_pr80_ab/candidate_bf16/actlize
  export PLA_BUILD_NAMESPACE=pla.decode,pla.decode.kda_mtp_sglang,pla.decode.kda_replayssm_vllm,pla.prefill.flashkdapro
  cd pla_source
  python3 setup.py bdist_wheel
  python3 -m pip install --no-deps --target "$PLA_REPRO_RUN_ROOT/runtime" dist/pla-1.1.0-cp312-cp312-linux_x86_64.whl
'
```

本文使用的原始 wheel SHA256：

```text
e922e0c94b7d5539b265d92a2b02d9a1e5b4dee63ca5adec28381011e7c06947
```

如果已有同版本 wheel，可以跳过构建，直接安装：

```bash
docker exec lzs_v0.5.23_1125 \
  python3 -m pip install --no-deps --target "$RUN/runtime" \
  /path/to/pla-1.1.0-cp312-cp312-linux_x86_64.whl
```

## 3. 启动全 FP32 PD 服务

### c87：启动 Prefill

```bash
docker exec lzs_v0.5.23_1125 \
  python3 "$SGLANG_SRC/scripts/repro/pla_fp32_checkpoint/launch_integrated.py" \
  launch prefill --run-root "$RUN"
```

启动参数必须包含：

```text
--mamba-ssm-dtype float32
--mamba-ssm-accum-dtype float32
```

### c88：启动 Decode 和 Router

```bash
docker exec lzs_v0.5.23_1125 \
  python3 "$SGLANG_SRC/scripts/repro/pla_fp32_checkpoint/launch_integrated.py" \
  launch decode --run-root "$RUN"

docker exec lzs_v0.5.23_1125 \
  python3 "$SGLANG_SRC/scripts/repro/pla_fp32_checkpoint/launch_integrated.py" \
  launch router --run-root "$RUN" \
  --prefill-host 172.17.0.87 --decode-host 172.17.0.88
```

等待服务健康：

```bash
docker exec lzs_v0.5.23_1125 \
  python3 "$SGLANG_SRC/scripts/repro/pla_fp32_checkpoint/wait_ready.py"
```

预热一次：

```bash
docker exec lzs_v0.5.23_1125 \
  bash "$SGLANG_SRC/scripts/repro/pla_fp32_checkpoint/warmup.sh"
```

## 4. 执行第一遍 rate8

在 c88 执行：

```bash
docker exec lzs_v0.5.23_1125 \
  python3 "$SGLANG_SRC/scripts/repro/pla_fp32_checkpoint/run_evaluations.py" rate8
```

压测参数固定为：

- rate=8
- seed=10801
- 500 prompts，20 prefixes
- prefix 17408，suffix 3072，output 200
- `cache_salt=run-004`
- 每轮前 flush P/D cache

当前 PR82 通常在约 350 秒后出现：

```text
Request ... timed out after 300.0s in KVPoll.WaitingForInput
```

客户端同时出现：

```text
Never received a valid chunk to calculate TTFT
```

第一遍预期审计结果：

```text
405 audited / 401 successful / 80,200 generated tokens
```

服务日志位于：

```text
$RUN/logs/prefill_server.log
$RUN/logs/decode_server.log
$RUN/rate8/round1/output.log
$RUN/rate8/round1/request_audit.jsonl
```

## 5. 停止并重新启动，显式执行第二遍

由于第一遍失败会让标准脚本提前退出，必须显式执行 `repetition=2`，不能只写“测两遍”。

### 停止当前服务

c88：

```bash
docker exec lzs_v0.5.23_1125 \
  python3 "$SGLANG_SRC/scripts/repro/pla_fp32_checkpoint/launch_integrated.py" \
  stop router --run-root "$RUN"
```

c87：

```bash
docker exec lzs_v0.5.23_1125 \
  python3 "$SGLANG_SRC/scripts/repro/pla_fp32_checkpoint/launch_integrated.py" \
  stop prefill --run-root "$RUN"
```

c88：

```bash
docker exec lzs_v0.5.23_1125 \
  python3 "$SGLANG_SRC/scripts/repro/pla_fp32_checkpoint/launch_integrated.py" \
  stop decode --run-root "$RUN"
```

保留当前 `rate8` 目录，重新启动三个服务并再次 warmup，然后执行：

```bash
docker exec lzs_v0.5.23_1125 \
  python3 "$SGLANG_SRC/scripts/repro/pla_fp32_checkpoint/run_evaluations_second.py" rate8
```

第二遍写入：

```text
$RUN/rate8/round2/output.log
$RUN/rate8/round2/request_audit.jsonl
```

第二遍预期结果：

```text
403 audited / 401 successful / 80,200 generated tokens
```

**两遍都以第二遍为正式结果；当前 PR82 第二遍仍因 KV 等待超时失败，不应伪造 500/500 指标。**

## 6. 为什么超时

实际链路是：

1. 真实输入仍进入 PLA condition-dependent repair 慢路径：约 121.36 ms，而合成输入约 1.69 ms。
2. KDA EXTEND/DRAFT 多层调用将其放大成数秒 Prefill。
3. rate=8 下新请求持续到达，Prefill 队列不可持续。
4. Decode 在 `KVPoll.WaitingForInput` 中等待 KV，超过 300 秒后中止。
5. 客户端因没有收到有效流式 chunk 而报错。

所以，**300 秒超时是 Prefill 排队的结果，不是 Mooncake 首先发生故障。调大超时只会推迟失败。**

## 7. external FP32 对照

同节点、同负载的 external FP32 R2 结果：

```text
500/500 successful
Output token throughput: 1524.42 tok/s
Mean TTFT: 6270.95 ms
Mean TPOT: 16.58 ms
```

这证明当前节点和负载可以稳定运行，PR82 超时来自真实输入下的 PLA Prefill/repair 路径。

## 8. 原始单测结果

原始 PR82 已通过：

- Dispatch：39 项 + 99 子测试
- TC02/checkpoint/Graph：196/196
- SGLang MTP Decode：33/33
- vLLM functional：77/77

这些测试说明 PR82 的常规功能正确，但不能覆盖真实 20K serving 输入下的性能问题。

## 9. 复现检查清单

若没有复现超时，逐项检查：

- 使用的是原始 PR82 `d1641fa...`，不是其他 PLA 版本。
- 没有启用 Triton checkpoint fallback。
- public checkpoint 和 resident 都是 FP32。
- 使用 20K prefix-repetition 负载，而不是随机短输入。
- 每轮前都 flush cache。
- 使用 c87 Prefill + c88 Decode/Router 的 PD 配置。
- 第二遍由 `run_evaluations_second.py` 显式执行，输出在 `rate8/round2`。
