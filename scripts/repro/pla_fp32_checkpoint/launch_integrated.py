import argparse
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(os.environ.get('PLA_REPRO_RUN_ROOT', Path(__file__).resolve().parent))
PREVIOUS = Path(os.environ.get('PLA_PREVIOUS_RUNTIME', '/o-work/lzs/GLM-5.3-Flash/1124/c87/runtime'))
REPO = Path(__file__).resolve().parents[2]
MODEL = os.environ.get('PLA_MODEL_PATH', '/f-model/GLM-5.3-Flash-Quant-W-FP8-PerChannel-A-FP8-PerToken')
SERVED = 'GLM-5.3-Flash'
parser = argparse.ArgumentParser()
parser.add_argument('action', choices=('launch', 'stop'))
parser.add_argument('role', choices=('prefill', 'decode', 'router'))
parser.add_argument('--run-root', type=Path, default=ROOT)
parser.add_argument('--prefill-host', default=os.environ.get('PLA_PREFILL_HOST', '172.17.0.87'))
parser.add_argument('--decode-host', default=os.environ.get('PLA_DECODE_HOST', '172.17.0.88'))
args = parser.parse_args()
run = args.run_root
run.mkdir(parents=True, exist_ok=True)
(run / 'logs').mkdir(exist_ok=True)
state = run / f'{args.role}_server.json'
if args.action == 'stop':
    record = json.loads(state.read_text())
    fields = Path(f'/proc/{record["pid"]}/stat').read_text().rsplit(')', 1)[1].split()
    assert fields[19] == record['start_ticks'] and os.getpgid(record['pid']) == record['pgid']
    os.killpg(record['pgid'], signal.SIGTERM)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        live = []
        for path in Path('/proc').iterdir():
            if not path.name.isdigit():
                continue
            try:
                stat = (path / 'stat').read_text().rsplit(')', 1)[1].split()
                if stat[0] != 'Z' and int(stat[2]) == record['pgid']:
                    live.append(int(path.name))
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                pass
        if not live:
            print(json.dumps(dict(role=args.role, stopped=True)), flush=True)
            raise SystemExit
        time.sleep(0.5)
    os.killpg(record['pgid'], signal.SIGKILL)
    print(json.dumps(dict(role=args.role, term_timeout=True, kill_sent=True)), flush=True)
    raise SystemExit
assert not state.exists(), state
source = Path(os.environ.get('PLA_SGLANG_SOURCE', str(REPO)))
assert source.is_dir(), source
env = {key: value for key, value in os.environ.items()
       if not key.startswith(('SGLANG_', 'SGL_', 'DG_', 'MEGA_', 'ULTRA_', 'PD_TASK_', 'MOONCAKE_', 'MC_'))}
env.update(PYTHONPATH=f'{run}/runtime:{PREVIOUS}:{source}/python',
           PATH='/usr/local/PPU_SDK/bin:' + env['PATH'], CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',
           HF_HUB_OFFLINE='1', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
           GLOO_SOCKET_IFNAME='eth0', NCCL_SOCKET_IFNAME='eth0', TP_SOCKET_IFNAME='eth0',
           MOONCAKE_PROTOCOL='rdma', MC_GID_INDEX='3', NCCL_IB_GID_INDEX='3', NVSHMEM_IB_GID_INDEX='3',
           HGGC_EMBEDDED_COPY_THRESHOLD='0x10000', SGLANG_JIT_DEEPGEMM_PRECOMPILE='0',
           SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND='python', SGLANG_USE_PPU_KDA_REPLAYSSM='off',
           SGLANG_SAIL_PLA_CUDA='1',
           SGLANG_CACHE_DIR=str(run / 'cache' / args.role / 'sglang'),
           SGLANG_DG_CACHE_DIR=str(run / 'cache' / args.role / 'deep_gemm'),
           DG_JIT_CACHE_DIR=str(run / 'cache' / args.role / 'deep_gemm'),
           PD_TASK_ROOT=str(run), PD_TASK_ROLE=args.role)
env.pop('MC_FORCE_TCP', None)
if args.role == 'router':
    env.pop('PYTHONPATH', None)
    env['CUDA_VISIBLE_DEVICES'] = ''
    command = ['python3', '-m', 'sglang_router.launch_router', '--host', '0.0.0.0', '--port', '18888',
               '--pd-disaggregation', '--prefill', f'http://{args.prefill_host}:8000', '8998',
               '--decode', f'http://{args.decode_host}:9000', '--prefill-policy', 'cache_aware',
               '--decode-policy', 'cache_aware', '--request-timeout-secs', '3600',
               '--worker-startup-timeout-secs', '3600', '--health-check-interval-secs', '10',
               '--health-check-timeout-secs', '30', '--prometheus-port', '29127']
else:
    usage = subprocess.check_output(['ppu-smi'], text=True)
    assert 'No running processes found' in usage, usage
    port = '8000' if args.role == 'prefill' else '9000'
    command = ['python3', '-m', 'sglang.launch_server', '--host', '0.0.0.0', '--port', port,
               '--nccl-port', '28800' if args.role == 'prefill' else '28900', '--model-path', MODEL,
               '--served-model-name', SERVED, '--trust-remote-code',
               '--tp-size', '8', '--ep-size', '8', '--moe-runner-backend', 'deep_gemm',
               '--disable-shared-experts-fusion', '--kv-cache-dtype', 'fp8_e4m3',
               '--dsa-prefill-backend', 'flashmla_sparse_q8', '--dsa-decode-backend', 'flashmla_sparse_q8',
               '--mamba-ssm-dtype', 'float32',
               '--mamba-ssm-accum-dtype', 'float32', '--mamba-radix-cache-strategy', 'extra_buffer',
               '--speculative-algorithm', 'NEXTN',
               '--speculative-num-steps', '3', '--speculative-eagle-topk', '1', '--speculative-num-draft-tokens', '4',
               '--reasoning-parser', 'glm45', '--tool-call-parser', 'glm47', '--stream-interval', '1',
               '--enable-cache-report', '--enable-metrics', '--watchdog-timeout', '3600', '--dist-timeout', '3600',
               '--disaggregation-mode', args.role, '--disaggregation-transfer-backend', 'mooncake',
               '--disaggregation-ib-device', 'mlx5_bond_0,mlx5_bond_1,mlx5_bond_2,mlx5_bond_3']
    if args.role == 'prefill':
        command += ['--attn-cp-size', '8', '--enable-prefill-cp', '--cp-strategy', 'interleave',
                    '--moe-a2a-backend', 'megamoe', '--mem-fraction-static', '0.72',
                    '--chunked-prefill-size', '65536',
                    '--disable-cuda-graph', '--disable-overlap-schedule', '--disaggregation-bootstrap-port', '8998']
        env.update(SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK='8192',
                   MEGA_MOE_QUANT_MODE='separate', SGLANG_OPT_ULTRA_EP_PPU='1',
                   SGLANG_OPT_ULTRA_EP_PPU_REDUNDANT_PER_RANK='8',
                   ULTRA_EP_QUOTA_MIN_TOKENS_PER_REPLICA='1024')
    else:
        command += ['--dp-size', '8', '--enable-dp-attention', '--moe-dense-tp-size', '1',
                    '--enable-dp-lm-head', '--moe-a2a-backend', 'deepep', '--deepep-mode', 'auto',
                    '--mem-fraction-static', '0.85', '--max-running-requests', '768',
                    '--cuda-graph-max-bs-decode', '96', '--disable-prefill-cuda-graph',
                    '--disaggregation-decode-enable-radix-cache', '--enable-linear-replayssm-spec']
        env.update(SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK='768',
                   SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH='1', SGLANG_RAGGED_VERIFY_MODE='static',
                   SGLANG_DECODE_STATE_FREE_RADIX='1', SGLANG_OPT_ULTRA_EP_PPU='0')
log = run / 'logs' / f'{args.role}_server.log'
with log.open('x') as output:
    process = subprocess.Popen(command, cwd=run, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
record = dict(role=args.role, pid=process.pid, pgid=os.getpgid(process.pid),
              start_ticks=Path(f'/proc/{process.pid}/stat').read_text().rsplit(')', 1)[1].split()[19],
              command=command, log=str(log), source=str(source),
              environment={key: value for key, value in env.items()
                           if key.startswith(('SGLANG_', 'DG_', 'MOONCAKE_', 'MC_')) or key in ('PYTHONPATH', 'CUDA_VISIBLE_DEVICES')})
state.write_text(json.dumps(record, indent=2))
print(json.dumps(record), flush=True)
