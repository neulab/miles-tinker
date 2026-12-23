"""One rank of test_lora_marked_grad_window.py (run as a script: rank, port, out json)."""
import json
import sys

import torch
import torch.distributed as dist


def main(rank: int, port: int, out: str) -> None:
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    # a stub megatron.core.parallel_state (the real package loads transformer_engine, which needs libcuda)
    import types

    ps = types.ModuleType("megatron.core.parallel_state")
    core = types.ModuleType("megatron.core")
    core.parallel_state = ps
    sys.modules.setdefault("megatron", types.ModuleType("megatron")).core = core
    sys.modules["megatron.core"] = core
    sys.modules["megatron.core.parallel_state"] = ps
    ps.get_tensor_model_parallel_group = lambda *a, **k: dist.group.WORLD
    ps.get_tensor_model_parallel_world_size = lambda *a, **k: 2
    ps.get_expert_model_parallel_group = lambda *a, **k: None
    ps.get_expert_model_parallel_world_size = lambda *a, **k: 1
    from miles.backends.megatron_utils.lora import utils as lu

    # this rank's partial grads of two forward_backward calls (one optimizer window)
    g = {1: torch.tensor([1.0 + rank]), 2: torch.tensor([10.0 + 10 * rank])}
    results = {}
    for mode in ("per_call", "per_window"):
        a = torch.nn.Parameter(torch.zeros(1))
        b = torch.nn.Parameter(torch.zeros(1))
        a._lora_grad_sum_group = b._lora_grad_sum_group = "tp"
        a.main_grad, b.main_grad = torch.zeros(1), torch.zeros(1)
        m = torch.nn.Module()
        m.register_parameter("a", a)
        m.register_parameter("b", b)
        lu._marked_lora_grad_params_cache.clear()
        for call in (1, 2):
            a.main_grad += g[call]
            b.main_grad += g[call]
            if mode == "per_call":
                lu.reduce_marked_lora_grads([m])  # the old per-call finalize hook
        if mode == "per_window":
            lu.reduce_marked_lora_grads([m], only=[a])  # optim_step of slot A only
        results[mode] = [float(a.main_grad), float(b.main_grad)]
    with open(out, "w") as f:
        json.dump(results, f)
    dist.destroy_process_group()


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
