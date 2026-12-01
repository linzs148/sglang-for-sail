#!/o-work/lzs/GLM-5.3-Flash/1107/c219/vllm_venv/bin/python
import atexit
import hashlib
import json
import sys
from pathlib import Path

from vllm.benchmarks.lib import endpoint_request_func as endpoint
from vllm.benchmarks import serve
from vllm.utils.argparse_utils import FlexibleArgumentParser

original_classifier = endpoint._choice_has_streamed_output
original_request = endpoint.async_request_openai_chat_completions
audit_records = []


def write_audit():
    path = Path.cwd() / 'request_audit.jsonl'
    path.write_text(''.join(json.dumps(record) + '\n' for record in audit_records))


atexit.register(write_audit)


def has_streamed_output(choice):
    delta = choice.get('delta')
    return original_classifier(choice) or (
        isinstance(delta, dict) and bool(delta.get('reasoning_content'))
    )


async def audited_request(request_func_input, session, pbar=None, mm_position='last'):
    result = await original_request(request_func_input=request_func_input, session=session,
                                    pbar=pbar, mm_position=mm_position)
    record = dict(prompt_sha256=hashlib.sha256(request_func_input.prompt.encode()).hexdigest(),
                  success=result.success, error=result.error,
                  configured_prompt_tokens=request_func_input.prompt_len,
                  prompt_tokens=result.prompt_len, output_tokens=result.output_tokens,
                  ttft_s=result.ttft, latency_s=result.latency, itl_s=result.itl)
    audit_records.append(record)
    if result.success and result.output_tokens != 200:
        raise RuntimeError(f'Actual output length differs from 200: {record}')
    if not result.success and any(marker in (result.error or '') for marker in (
        'JSONDecodeError', 'TypeError', 'KeyError', 'ValueError', 'AttributeError',
        'Never received a valid chunk',
    )):
        raise RuntimeError(f'Client parsing failure, not an SLO failure: {record}')
    return result


endpoint._choice_has_streamed_output = has_streamed_output
endpoint.ASYNC_REQUEST_FUNCS['openai-chat'] = audited_request
assert sys.argv[1:3] == ['bench', 'serve']
parser = FlexibleArgumentParser()
serve.add_cli_args(parser)
if '--trust-remote-code' not in parser._option_string_actions:
    parser.add_argument('--trust-remote-code', action='store_true')
args = parser.parse_args(sys.argv[3:])
serve.main(args)
