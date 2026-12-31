"""Online DFlash-2 for the single-slot, PP1/CP1, sequence-parallel Glimmer trainer.

Keep a bounded sample of pre-anchor states per rank. Train between policy backward
and the optimizer commit, so neither the draft activations nor its gradients have
to coexist with the full policy activation peak. The draft is replicated in BF16;
each rank owns a disjoint FP32 master/Adam slice of every tensor.
"""

import json
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file

from miles.backends.megatron_utils.adam_params import apply_adam_params
from miles.backends.megatron_utils.full.dflash import DFlash2
from miles.backends.megatron_utils.tinker_mtp import target_mask
from miles.backends.training_utils.checkpoint.adapter.adapter_state import agree_on_failure_context


def _continuation_mask(batch):
    """Keep only labels that are actual next tokens in the sampled context.

    Tinker can score arbitrary alternatives at each position. A divergent
    label breaks the teacher-forced draft block but does not affect policy loss.
    """
    mask = target_mask(batch, qkv_format="thd").flatten().bool()
    offset = 0
    for tokens, labels in zip(batch["unconcat_tokens"], batch["target_tokens"], strict=True):
        start = offset + len(tokens) - len(labels)
        offset += len(tokens)
        targets = torch.as_tensor(labels, device=tokens.device, dtype=tokens.dtype)
        mask[start - 1 : offset - 1] &= tokens[len(tokens) - len(labels) :] == targets
    return mask


def _anchors(lengths, mask, start, end, window, block):
    """mask[i] supervises token i+1. Never shorten real context at a TP boundary."""
    local = torch.arange(start, end, device=mask.device)
    boundaries = torch.tensor([0, *lengths], device=mask.device).cumsum(0)
    row = torch.bucketize(local, boundaries[1:], right=True)
    offset = local - boundaries[row]
    available = boundaries[1:].index_select(0, row.clamp_max(len(lengths) - 1)) - local
    valid = (offset > 0) & (available >= block) & (local - offset.clamp_max(window) >= start)
    return offset, valid & mask[start:end].bool()


class DraftSamples:
    def __init__(self, draft, tp_rank, tp_size, capacity=16):
        self.draft = draft
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.capacity = capacity
        self.samples = []
        self.generator = None

    @contextmanager
    def capture(self, layers, batch):
        tokens = batch["tokens"].flatten()
        mask = _continuation_mask(batch)
        width, rest = divmod(tokens.numel(), self.tp_size)
        if rest:
            raise ValueError("sequence-parallel batch is not TP padded")
        start = width * self.tp_rank
        block, window = self.draft.block, self.draft.window
        offsets, valid = _anchors(batch["total_lengths"], mask, start, start + width, window, block)
        if self.generator is None:
            # Sampling should not advance the policy dropout / recompute RNG.
            self.generator = torch.Generator(device=tokens.device)
            self.generator.seed()
        priority = torch.rand(width, device=tokens.device, generator=self.generator)
        scores, indices = priority.masked_fill(~valid, -1).topk(min(width, self.capacity))
        entries = [(item[0], i, False) for i, item in enumerate(self.samples)]
        entries.extend((score, i, True) for i, score in enumerate(scores.tolist()) if score >= 0)
        kept = sorted(entries, reverse=True)[: self.capacity]
        new = [(score, i) for score, i, fresh in kept if fresh]
        if not new:
            yield
            return
        self.samples = [self.samples[i] for _, i, fresh in kept if not fresh]
        local = indices[[i for _, i in new]]
        positions = offsets[local]
        history = local[:, None] + torch.arange(-window, 0, device=tokens.device)
        # Left padding is masked out; never read features from another packed row.
        history = history.maximum((local - positions)[:, None])
        rows = local[:, None] + start + torch.arange(block, device=tokens.device)
        targets = tokens[rows]
        supervised = mask[rows[:, :-1]].bool().cumprod(-1).bool()
        features = []

        def collect(_layer, _inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            if h.shape[:2] != (width, 1):
                raise RuntimeError(f"expected sequence-parallel Glimmer output, got {h.shape}")
            features.append(h.detach()[:, 0][history])

        # Remove the hooks before backward: activation recomputation must not count twice.
        with ExitStack() as stack:
            for layer in self.draft.layer_ids:
                stack.enter_context(layers[layer].register_forward_hook(collect))
            yield
        if len(features) != len(self.draft.layer_ids):
            raise RuntimeError("missing or repeated target layer in DFlash capture")
        for j, (score, _) in enumerate(new):
            context = torch.cat([h[j] for h in features], dim=-1)
            self.samples.append((score, context, targets[j], supervised[j], positions[j]))


def _gather_rows(local, size, group):
    if size == 1:
        return local
    out = local.new_empty((size * local.size(0), *local.shape[1:]))
    dist.all_gather_into_tensor(out, local.contiguous(), group=group)
    return out


class OnlineDraft:
    def __init__(self, policy, path, tp):
        self.path = Path(path)
        self.tp = tp
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        while hasattr(policy, "module"):  # config-access-exempt: unwrap any Megatron DDP wrappers
            policy = policy.module
        self.policy = policy
        self.config = json.loads((self.path / "config.json").read_text())
        if len(policy.decoder.layers) != self.config["num_target_layers"]:
            raise ValueError("assistant and policy depth differ")
        for weight in (policy.embedding.word_embeddings.weight, policy.output_layer.weight):
            if weight.size(0) * tp.size < self.config["vocab_size"] or weight.size(1) != self.config["hidden_size"]:
                raise ValueError("policy vocabulary projection is incompatible with the DFlash assistant")
        if tp.size > 1 and not policy.config.sequence_parallel:
            raise ValueError("Glimmer DFlash capture requires sequence parallelism at TP > 1")
        self.device = policy.output_layer.weight.device
        with torch.device("meta"):
            self.draft = DFlash2(self.config)
        self.reset()

    def reset(self):
        weights = load_file(str(self.path / "model.safetensors"))
        self.draft.load_state_dict(weights, strict=True, assign=True)
        self.draft.to(device=self.device, dtype=torch.bfloat16)
        self.pool = DraftSamples(self.draft, self.tp.rank, self.tp.size)
        self.masters = []
        for p in self.draft.parameters():
            if p.numel() % self.world:
                raise ValueError("DFlash tensors must divide evenly across the trainer world")
            part = p.detach().view(self.world, -1)[self.rank]
            self.masters.append(torch.nn.Parameter(part.float()))
        self.optimizer = torch.optim.AdamW(self.masters, foreach=False)
        self.updates = 0

    def capture(self, batch):
        return self.pool.capture(self.policy.decoder.layers, batch)

    def clear(self):
        self.pool.samples.clear()
        self.draft.zero_grad(set_to_none=True)
        self.optimizer.zero_grad(set_to_none=True)

    def _noise(self):
        # Each TP rank sampled different anchors. Gather only the requested vocabulary rows.
        embed = self.policy.embedding.word_embeddings.weight.detach()
        ids = torch.full(
            (self.pool.capacity, self.draft.block), self.draft.mask_id, device=self.device, dtype=torch.long
        )
        for i, (_, _, tokens, _, _) in enumerate(self.pool.samples):
            ids[i, 0] = tokens[0]
        local = _gather_rows(ids, self.tp.size, self.tp.group) - self.tp.rank * embed.size(0)
        values = F.embedding(local.clamp(0, embed.size(0) - 1), embed)
        values.masked_fill_(((local < 0) | (local >= embed.size(0))).unsqueeze(-1), 0)
        if self.tp.size > 1:
            dist.all_reduce(values, group=self.tp.group)
        return values.chunk(self.tp.size)[self.tp.rank]

    def prepare(self, clip):
        noise = self._noise()
        # SGLang excludes Megatron's alignment padding from the candidate set.
        head = _gather_rows(self.policy.output_layer.weight.detach(), self.tp.size, self.tp.group)
        head = head[: self.config["vocab_size"]]
        stats = torch.zeros(4, device=self.device)
        with torch.enable_grad():
            for i, (_, features, tokens, valid, anchor) in enumerate(self.pool.samples):
                hidden = self.draft(features[None], noise[i : i + 1], anchor[None])
                loss, counts = self.draft.loss(hidden, head, tokens[None], valid[None])
                loss.backward()
                stats.add_(counts)
        del head
        if self.world > 1:
            dist.all_reduce(stats)
        unary, selector, hits, count = stats.tolist()
        if not count:
            # Short or masked datums can still be valid for the policy. All
            # ranks agree on zero here, so none should advance draft AdamW.
            return {"draft_tokens": 0}
        norm2 = torch.zeros((), device=self.device)
        for p, master in zip(self.draft.parameters(), self.masters, strict=True):
            grad = torch.zeros_like(p) if p.grad is None else p.grad
            shard = torch.empty_like(master)
            if self.world > 1:
                dist.reduce_scatter_tensor(shard, grad.contiguous().flatten().float())
            else:
                shard.copy_(grad.flatten())
            p.grad = None
            master.grad = shard.div_(count)
            norm2.add_(master.grad.norm().square())
        if self.world > 1:
            dist.all_reduce(norm2)
        norm = norm2.sqrt()
        if not torch.isfinite(stats).all() or not torch.isfinite(norm) or not norm:
            raise RuntimeError("invalid online DFlash loss or gradient norm")
        if clip > 0:
            scale = (clip / (norm + 1e-6)).clamp_max(1)
            for master in self.masters:
                master.grad.mul_(scale)
        metrics = {
            "draft_loss": unary / count,
            "draft_tokens": count,
            "draft_grad_norm": norm.item(),
            "draft_topk_recall": hits / count,
        }
        if hits:
            metrics["draft_selector_loss"] = selector / hits
        return metrics

    @torch.no_grad()
    def _refresh(self):
        for p, master in zip(self.draft.parameters(), self.masters, strict=True):
            local = master.to(p.dtype)
            if self.world > 1:
                dist.all_gather_into_tensor(p.view(-1), local)
            else:
                p.copy_(local.view_as(p))

    def step(self, adam):
        apply_adam_params(self.optimizer.param_groups, adam)
        self.optimizer.step()
        self._refresh()
        self.updates += 1

    def _file(self, root):
        return Path(root) / f"dflash-{self.rank}-of-{self.world}.pt"

    def save(self, root):
        torch.save(
            {
                "config": self.config,
                "masters": [p.detach() for p in self.masters],
                "optimizer": self.optimizer.state_dict(),
                "updates": self.updates,
            },
            self._file(root),
        )

    @torch.no_grad()
    def restore(self, root, load_optimizer):
        # A missing shard must fail all ranks before any of them overwrite
        # their masters or enter the weight all-gather.
        with agree_on_failure_context():
            state = torch.load(self._file(root), map_location="cpu", weights_only=True)
            if state["config"] != self.config:
                raise ValueError("assistant checkpoint config mismatch")
            for p, src in zip(self.masters, state["masters"], strict=True):
                if p.shape != src.shape:
                    raise ValueError("assistant master shard shape mismatch")
        with agree_on_failure_context():
            for p, src in zip(self.masters, state["masters"], strict=True):
                p.copy_(src)
            if load_optimizer:
                self.optimizer.load_state_dict(state["optimizer"])
            else:
                self.optimizer.state.clear()
            self.updates = state["updates"] if load_optimizer else 0
        self._refresh()
        self.clear()
