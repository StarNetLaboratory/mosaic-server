"""Policy errors and context restoration tested in fresh subprocesses."""
import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize('code,mode', [
    ("import torch; configure_cpu_runtime()", '1'),
    ("configure_cpu_runtime()", 'invalid'),
    ("import os; os.environ['MKL_CBWR']='AVX2'; configure_cpu_runtime()", '1'),
    ("import os; os.environ['MKL_CBWR']='AUTO'; configure_cpu_runtime()", '1'),
    ("import os; os.environ['MOSAIC_TORCH_THREADS']='1'; configure_cpu_runtime()", '1'),
])
def test_policy_rejects_unsupported(code, mode):
    env = {**os.environ, 'MOSAIC_CPU_REPRODUCIBILITY': mode}
    env.pop('MKL_CBWR', None)
    program = ('from mosaic_inference import configure_cpu_runtime, RequestError\n'
               'try:\n ' + code + '\nexcept RequestError:\n pass\n'
               'else:\n raise AssertionError("Unsupported configuration accepted")')
    subprocess.run([sys.executable, '-c', program], env=env, check=True, capture_output=True)


def test_policy_context_and_mutation():
    code = '''
from mosaic_inference import configure_cpu_runtime, RequestError
assert configure_cpu_runtime() == 'reproducible'
import torch, os
from types import SimpleNamespace
from mosaic_inference.runtime import inference_runtime
model = torch.nn.Linear(1, 1).eval()
model.config = SimpleNamespace(_attn_implementation='sdpa')
def flags():
 return (torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.math_sdp_enabled(),
         torch.backends.cuda.mem_efficient_sdp_enabled(), torch.backends.cuda.cudnn_sdp_enabled())
before = flags()
try:
 with inference_runtime('reproducible', model) as runtime:
  assert runtime['attention_policy'] == 'math_only'
  assert flags() == (False, True, False, False)
  raise LookupError('test restoration on error')
except LookupError:
 pass
assert flags() == before
for change in ['threads', 'autocast', 'mode', 'dtype']:
 torch.set_num_threads(2)
 os.environ['MOSAIC_CPU_REPRODUCIBILITY']='1'
 model.float()
 if change == 'threads': torch.set_num_threads(1)
 if change == 'mode': os.environ['MOSAIC_CPU_REPRODUCIBILITY']='0'
 if change == 'dtype': model.double()
 try:
  with torch.autocast('cpu', enabled=(change == 'autocast')):
   with inference_runtime('reproducible', model): pass
 except RequestError: pass
 else: raise AssertionError(change)
assert flags() == before
'''
    subprocess.run([sys.executable, '-c', code], env={**os.environ, 'MOSAIC_CPU_REPRODUCIBILITY': '1', 'MKL_CBWR': 'AVX2'}, check=True, capture_output=True)
