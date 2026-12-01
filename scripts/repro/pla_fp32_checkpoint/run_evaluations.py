import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

parser = argparse.ArgumentParser()
parser.add_argument('phase', choices=('gsm8k', 'rate8'), nargs='?', default='gsm8k')
args = parser.parse_args()
root = Path(os.environ.get('PLA_REPRO_RUN_ROOT', Path(__file__).resolve().parent))
servers = {
    'prefill': os.environ.get('PLA_PREFILL_URL', 'http://172.17.0.87:8000'),
    'decode': os.environ.get('PLA_DECODE_URL', 'http://127.0.0.1:9000'),
    'router': os.environ.get('PLA_ROUTER_URL', 'http://127.0.0.1:18888'),
}

def event(stage, **fields):
    row = json.dumps(dict(stage=stage, time=time.time(), **fields))
    with (root / 'status_all.log').open('a') as f:
        f.write(row + '\n')
    print(row, flush=True)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2))


def snapshot(path, moment):
    for role, url in servers.items():
        if role == 'router':
            continue
        metrics = requests.get(url + '/metrics', timeout=30)
        metrics.raise_for_status()
        (path / f'{role}_{moment}.prom').write_text(metrics.text)
        info = requests.get(url + '/server_info', timeout=30)
        info.raise_for_status()
        save_json(path / f'{role}_{moment}_server_info.json', info.json())


def flush(path):
    receipts = {}
    for role in ('prefill', 'decode'):
        result = requests.post(servers[role] + '/flush_cache', timeout=120)
        result.raise_for_status()
        assert result.text.startswith('Cache flushed.'), (role, result.text)
        receipts[role] = result.text
    save_json(path / 'cache_flush.json', receipts)


def run(dir, command, env, deadline=3600):
    save_json(dir / 'command.json', command)
    with (dir / 'output.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                       cwd=dir, check=True, timeout=deadline)
    return (dir / 'output.log').read_text(errors='replace')


base_env = os.environ | {'CUDA_VISIBLE_DEVICES': '0', 'HF_HUB_OFFLINE': '1', 'PYTHONUNBUFFERED': '1'}
for url in servers.values():
    requests.get(url + '/health', timeout=30).raise_for_status()

if args.phase == 'gsm8k':
    for rep in (1, 2):
        path = root / 'eval' / f'round{rep}'
        path.mkdir(parents=True)
        if rep == 1:
            flush(path)
        snapshot(path, 'before')
        event('gsm8k_started', repetition=rep, cache='cold' if rep == 1 else 'retained')
        env = base_env | dict(PD_TASK_ROOT=str(root), PD_TASK_ROLE='eval', PD_TASK_EVAL_ROUND=str(rep),
                              PYTHONPATH=f'{root}/hooks:{root}/runtime:{root}/src/sglang/python')
        text = run(path, [sys.executable, '-m', 'sglang.test.run_eval', '--eval-name', 'gsm8k',
                          '--api', 'chat', '--num-examples', '1319', '--num-shots', '1',
                          '--gsm8k-data-path', '/o-work/lzs/test.jsonl', '--port', '18888'], env)
        responses = [json.loads(line) for line in (path / 'responses.jsonl').read_text().splitlines()]
        success = {item['prompt_sha256'] for item in responses if item['http_status'] == 200}
        reports = list(path.glob('gsm8k_*.json'))
        assert len(reports) == 1 and len(success) == 1318, (reports, len(success))
        result = json.loads(reports[0].read_text())
        snapshot(path, 'after')
        event('gsm8k_completed', repetition=rep, scored=len(success), score=result['score'],
              failed_attempts=sum(x['http_status'] != 200 for x in responses))
else:
    tokenizer = '/bmcp_lvm_fs/cusa/models/PTG/GLM-5.3-Flash-Quant-W-FP8-PerChannel-A-FP8-PerToken'
    if not (Path(tokenizer) / 'config.json').is_file():
        tokenizer = '/f-model/GLM-5.3-Flash-Quant-W-FP8-PerChannel-A-FP8-PerToken'
    interpreter = os.environ.get('VLLM_PYTHON', '/o-work/lzs/GLM-5.3-Flash/1107/c219/vllm_venv/bin/python')
    client_env = base_env | {'CUDA_VISIBLE_DEVICES': ''}
    client_env.pop('PYTHONPATH', None)
    command = [interpreter, str(root / 'bench_fixed.py'), 'bench', 'serve', '--backend', 'openai-chat',
               '--model', 'GLM-5.3-Flash', '--tokenizer', tokenizer, '--trust-remote-code',
               '--endpoint', '/v1/chat/completions', '--base-url', servers['router'],
               '--percentile-metrics', 'ttft,tpot,itl,e2el', '--metric-percentiles', '50,95,99',
               '--request-rate', '8', '--num-prompts', '500', '--ignore-eos', '--temperature', '1',
               '--seed', '10801', '--extra-body', '{"cache_salt":"run-004"}',
               '--dataset-name', 'prefix_repetition', '--prefix-repetition-prefix-len', '17408',
               '--prefix-repetition-suffix-len', '3072', '--prefix-repetition-output-len', '200',
               '--prefix-repetition-num-prefixes', '20']
    for rep in (1, 2):
        path = root / 'rate8' / f'round{rep}'
        path.mkdir(parents=True)
        flush(path)
        snapshot(path, 'before')
        event('rate8_started', repetition=rep, tokenizer=tokenizer)
        text = run(path, command, client_env)
        rows = [json.loads(line) for line in (path / 'request_audit.jsonl').read_text().splitlines()]
        assert len(rows) == len({item['prompt_sha256'] for item in rows}) == 500
        assert all(item['success'] and item['output_tokens'] == 200 for item in rows)
        labels = ('Mean TTFT (ms)', 'Mean TPOT (ms)', 'Request throughput (req/s)', 'Benchmark duration (s)')
        measure = {label: float(re.search(r'^' + re.escape(label) + r':\s+([0-9.]+)', text, re.M)[1]) for label in labels}
        measure['max_e2e_s'] = max(item['latency_s'] for item in rows)
        assert measure['Benchmark duration (s)'] <= 500 / 8 + measure['max_e2e_s'] + 5, measure
        measure['input_token_range'] = [min(item['prompt_tokens'] for item in rows), max(item['prompt_tokens'] for item in rows)]
        assert measure['input_token_range'] == [20492, 20493], measure
        measure['verified_requests'] = len(rows)
        measure['generated_tokens'] = sum(item['output_tokens'] for item in rows)
        snapshot(path, 'after')
        save_json(path / 'metrics.json', measure)
        event('rate8_completed', repetition=rep, metrics=measure)
