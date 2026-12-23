"""Replicated LoRA params whose grads are TP/EP partial sums (``_lora_grad_sum_group``) in the command-grained
multi-LoRA executor: forward_backward runs Megatron's finalize hook after EVERY call while main_grad keeps
accumulating, so summing the marked grads there counts earlier calls TP-size times. The executor now leaves them
partial per call and sums them once, at optim_step, for the stepped slot only. Two CPU processes (gloo) play a TP
group of 2 (marked_grad_worker.py)."""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

WORKER = Path(__file__).with_name("marked_grad_worker.py")


def test_marked_grads_are_summed_once_per_window(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    outs = [tmp_path / f"rank{r}.json" for r in (0, 1)]
    procs = [subprocess.Popen([sys.executable, str(WORKER), str(r), str(port), str(outs[r])], env=os.environ.copy())
             for r in (0, 1)]
    for p in procs:
        assert p.wait(timeout=180) == 0
    exact = 33.0  # sum over the TP group of both calls' partial grads: (1 + 2) + (10 + 20)
    for r in (0, 1):
        got = json.loads(outs[r].read_text())
        assert got["per_window"][0] == exact
        assert got["per_call"][0] == 36.0  # the old hook: call 1 re-summed, (1 + 2) * 2 + (10 + 20)
        assert got["per_window"][1] == 11.0 + 11 * r  # slot B not stepped: still this rank's own partial sum
