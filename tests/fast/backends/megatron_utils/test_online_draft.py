import json
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch import nn

from miles.backends.megatron_utils.full.dflash import DFlash2
from miles.backends.megatron_utils.full.online_draft import OnlineDraft, _anchors, _continuation_mask
from miles.backends.training_utils.checkpoint.adapter.adapter_state import RanksFailedError
from miles.utils.distributed_utils import init_gloo_group


def test_no_cross_row_padding_or_truncated_context():
    mask = torch.ones(28)
    mask[4] = 0
    _, valid = _anchors([8, 16], mask, 0, 14, 4, 4)
    # Labels are replicated; only the pre-anchor states must be on this TP rank.
    assert valid.nonzero().flatten().tolist() == [1, 2, 3, 9, 10, 11, 12, 13]
    _, valid = _anchors([8, 16], mask, 14, 28, 4, 4)
    assert (valid.nonzero().flatten() + 14).tolist() == [18, 19, 20]


def tiny_draft(path, tp, *, padded_vocab=16):
    cfg = dict(
        architectures=["DFlash2DraftModel"],
        is_causal=False,
        num_target_layers=3,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        hidden_size=8,
        intermediate_size=16,
        vocab_size=16,
        sliding_window=4,
        rms_norm_eps=1e-5,
        rope_parameters={"rope_theta": 10000.0},
        dflash_config=dict(
            conv_kernel_size=2,
            conv_group_size=2,
            mask_token_id=15,
            block_size=4,
            selector_rank=4,
            selector_top_k=16,
            target_layer_ids=[0, 2],
        ),
    )
    torch.manual_seed(42)
    model = DFlash2(cfg)
    for name, p in model.named_parameters():
        if "norm" not in name:
            nn.init.normal_(p, std=0.15)
    if tp.rank == 0:
        (path / "config.json").write_text(json.dumps(cfg))
        save_file(model.bfloat16().state_dict(), path / "model.safetensors")
    if tp.size > 1:
        torch.distributed.barrier()
    policy = nn.Module()
    policy.config = SimpleNamespace(sequence_parallel=True)
    policy.decoder = nn.Module()
    policy.decoder.layers = nn.ModuleList(nn.Linear(8, 8) for _ in range(3))
    policy.embedding = nn.Module()
    policy.embedding.word_embeddings = nn.Embedding(padded_vocab // tp.size, 8)
    policy.output_layer = nn.Linear(8, padded_vocab // tp.size, bias=False)
    return OnlineDraft(policy.bfloat16(), path, tp)


def _batch():
    tokens = torch.arange(16)
    return {
        "tokens": tokens[None],
        "unconcat_tokens": tokens.chunk(2),
        "target_tokens": [list(range(2, 8)), list(range(10, 16))],
        "total_lengths": [8, 8],
        "response_lengths": [6, 6],
        "loss_masks": [torch.ones(6), torch.ones(6)],
        "advantages": [torch.ones(6), torch.zeros(6)],
        "input_loss_masks": torch.ones(1, 16),
    }


def test_alternative_labels_break_a_draft_block_without_changing_policy_targets():
    batch = _batch()
    batch["target_tokens"][0][2] = 11
    batch["advantages"][1].fill_(1)
    batch["target_tokens"][1][-1] = 3
    mask = _continuation_mask(batch)
    assert mask.nonzero().flatten().tolist() == [1, 2, 4, 5, 6, 9, 10, 11, 12, 13]
    assert batch["target_tokens"][0][2] == 11 and batch["loss_masks"][0].all()


def train_window(trainer):
    policy = trainer.policy
    batch = _batch()
    with trainer.capture(batch):
        x = torch.randn(16 // trainer.tp.size, 1, 8, dtype=torch.bfloat16)
        for layer in policy.decoder.layers:
            x = layer(x)
    if not trainer.tp.rank:
        assert len(trainer.pool.samples) == 4
    else:
        assert not trainer.pool.samples
    stats = trainer.prepare(1.0)
    assert stats["draft_tokens"] == 12 and stats["draft_topk_recall"] == 1
    assert stats["draft_selector_loss"] > 0
    assert all(p.grad is None for p in policy.parameters())
    trainer.step(dict(learning_rate=0.01, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0))
    trainer.clear()


def test_update_reset_and_resume(tmp_path):
    trainer = tiny_draft(tmp_path, SimpleNamespace(rank=0, size=1, group=None))
    initial = trainer.draft.fc.weight.detach().clone()
    selector = trainer.draft.candidate_selector.hidden_projection.weight.detach().clone()
    train_window(trainer)
    updated = trainer.draft.fc.weight.detach().clone()
    assert not torch.equal(updated, initial)
    assert not torch.equal(selector, trainer.draft.candidate_selector.hidden_projection.weight)
    trainer.save(tmp_path)
    trainer.reset()
    torch.testing.assert_close(trainer.draft.fc.weight, initial)
    trainer.restore(tmp_path, load_optimizer=True)
    torch.testing.assert_close(trainer.draft.fc.weight, updated)
    assert trainer.updates == 1 and trainer.optimizer.state
    trainer.restore(tmp_path, load_optimizer=False)
    assert not trainer.optimizer.state and not trainer.updates
    assert trainer.prepare(1.0) == {"draft_tokens": 0}


def test_padding_rows_never_enter_draft_topk(tmp_path):
    trainer = tiny_draft(tmp_path, SimpleNamespace(rank=0, size=1, group=None), padded_vocab=18)
    # Opposite signs guarantee a padded row would outrank a real candidate.
    with torch.no_grad():
        trainer.policy.output_layer.weight[-2:].fill_(1000)
        trainer.policy.output_layer.weight[-1].neg_()
    train_window(trainer)


def _two_rank_window(rank, tmp_path):
    torch.set_num_threads(1)
    dist.init_process_group(
        backend="gloo",
        init_method=(tmp_path / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        init_gloo_group()
        trainer = tiny_draft(tmp_path, SimpleNamespace(rank=rank, size=2, group=dist.group.WORLD))
        # Rank 1 has no eligible blocks, but owns half the FP32 optimizer
        # shards and must participate in both the reduction and refresh.
        train_window(trainer)
        expected = trainer.draft.fc.weight.detach().clone()
        dist.broadcast(expected, src=0)
        torch.testing.assert_close(trainer.draft.fc.weight, expected)
        assert trainer.updates == 1 and trainer.optimizer.state
        trainer.save(tmp_path)
        trainer.reset()
        trainer.restore(tmp_path, load_optimizer=True)
        torch.testing.assert_close(trainer.draft.fc.weight, expected)
        assert trainer.prepare(1.0) == {"draft_tokens": 0}

        if rank == 1:
            trainer._file(tmp_path).unlink()
        dist.barrier()
        with pytest.raises(RanksFailedError, match="FileNotFoundError"):
            trainer.restore(tmp_path, load_optimizer=True)
    finally:
        dist.destroy_process_group()


def test_distributed_step_and_recovery(tmp_path):
    torch.multiprocessing.spawn(_two_rank_window, args=(tmp_path,), nprocs=2, join=True)
