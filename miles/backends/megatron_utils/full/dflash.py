"""Detached BF16 Glimmer DFlash-2 training. The tensor names are the assistant's HF state dict.

An example has context strictly before the verified anchor. Every draft layer attends to
that projected context and the entire noisy block, never to future target hidden states.
Only the selector sees the previous reference token, as in a teacher-forced Markov chain.
"""

import torch
import torch.nn.functional as F
from torch import nn


class GroupedConv(nn.Module):
    def __init__(self, width, taps, group_size):
        super().__init__()
        self.base_kernel = nn.Parameter(torch.empty(2, taps, width))
        self.kernel_projection = nn.Linear(width, 2 * taps * (width // group_size), bias=False)
        self.group_size = group_size

    def kernels(self, x):
        # [batch, slots, input/output, taps, channels]
        delta = self.kernel_projection(x).unflatten(-1, (2, self.base_kernel.size(1), -1))
        return (self.base_kernel + delta.repeat_interleave(self.group_size, -1)).unbind(2)

    @staticmethod
    def apply_kernel(x, kernel):
        out = x * kernel[:, :, 0]
        for tap in range(1, kernel.size(2)):
            out = out + F.pad(x[:, :-tap], (0, 0, tap, 0)) * kernel[:, :, tap]
        return out


def _rope(x, positions, theta):
    freq = theta ** (-torch.arange(0, x.size(-1), 2, device=x.device).float() / x.size(-1))
    angles = positions[:, None, :, None] * freq
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        self.dim = config["head_dim"]
        self.theta = config["rope_parameters"]["rope_theta"]
        nq = config["num_attention_heads"] * self.dim
        nk = config["num_key_value_heads"] * self.dim
        self.q_proj = nn.Linear(width, nq, bias=False)
        self.k_proj = nn.Linear(width, nk, bias=False)
        self.v_proj = nn.Linear(width, nk, bias=False)
        self.o_proj = nn.Linear(nq, width, bias=False)
        self.q_norm = nn.RMSNorm(self.dim, eps=config["rms_norm_eps"])
        self.k_norm = nn.RMSNorm(self.dim, eps=config["rms_norm_eps"])

    def forward(self, x, context, positions, mask):
        kv = torch.cat((context, x), dim=1)
        q = self.q_norm(self.q_proj(x).unflatten(-1, (-1, self.dim))).transpose(1, 2)
        k = self.k_norm(self.k_proj(kv).unflatten(-1, (-1, self.dim))).transpose(1, 2)
        v = self.v_proj(kv).unflatten(-1, (-1, self.dim)).transpose(1, 2)
        q = _rope(q, positions[:, -x.size(1) :], self.theta)
        k = _rope(k, positions, self.theta)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        return self.o_proj(y.transpose(1, 2).flatten(2))


class MLP(nn.Module):
    def __init__(self, width, intermediate):
        super().__init__()
        self.gate_proj = nn.Linear(width, intermediate, bias=False)
        self.up_proj = nn.Linear(width, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, width, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DraftLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        cfg = config["dflash_config"]
        self.input_layernorm = nn.RMSNorm(width, eps=config["rms_norm_eps"])
        self.post_attention_layernorm = nn.RMSNorm(width, eps=config["rms_norm_eps"])
        self.self_attn = Attention(config)
        self.mlp = MLP(width, config["intermediate_size"])
        self.attention_conv = GroupedConv(width, cfg["conv_kernel_size"], cfg["conv_group_size"])
        self.mlp_conv = GroupedConv(width, cfg["conv_kernel_size"], cfg["conv_group_size"])

    def forward(self, x, context, positions, mask):
        h = self.input_layernorm(x)
        before, after = self.attention_conv.kernels(h)
        h = self.self_attn(self.attention_conv.apply_kernel(h, before), context, positions, mask)
        x = x + self.attention_conv.apply_kernel(h, after)
        h = self.post_attention_layernorm(x)
        before, after = self.mlp_conv.kernels(h)
        return x + self.mlp_conv.apply_kernel(self.mlp(self.mlp_conv.apply_kernel(h, before)), after)


class Selector(nn.Module):
    def __init__(self, width, vocab, rank):
        super().__init__()
        self.hidden_projection = nn.Linear(width, rank, bias=False)
        self.predecessor_codebook = nn.Parameter(torch.empty(vocab, rank))
        self.successor_codebook = nn.Parameter(torch.empty(vocab, rank))

    def forward(self, hidden, previous, candidates):
        state = self.hidden_projection(hidden) * self.predecessor_codebook[previous]
        return (state.unsqueeze(-2) * self.successor_codebook[candidates]).float().sum(-1)


class DFlash2(nn.Module):
    def __init__(self, config):
        super().__init__()
        cfg = config["dflash_config"]
        width = config["hidden_size"]
        if config["architectures"] != ["DFlash2DraftModel"] or config["is_causal"]:
            raise ValueError("expected the non-causal DFlash-2 assistant")
        self.layer_ids = tuple(cfg["target_layer_ids"])
        self.window = config["sliding_window"]
        self.block = cfg["block_size"]
        self.mask_id = cfg["mask_token_id"]
        self.top_k = cfg["selector_top_k"]
        self.fc = nn.Linear(width * len(self.layer_ids), width, bias=False)
        self.hidden_norm = nn.RMSNorm(width, eps=config["rms_norm_eps"])
        self.layers = nn.ModuleList(DraftLayer(config) for _ in range(config["num_hidden_layers"]))
        self.norm = nn.RMSNorm(width, eps=config["rms_norm_eps"])
        self.candidate_selector = Selector(width, config["vocab_size"], cfg["selector_rank"])

    def forward(self, features, noise_embeddings, anchors):
        context = self.hidden_norm(self.fc(features.detach()))
        positions = anchors[:, None] + torch.arange(-features.size(1), self.block, device=anchors.device)
        distance = positions[:, -self.block :, None] - positions[:, None, :]
        mask = ((positions[:, None, :] >= 0) & (distance < self.window)).unsqueeze(1)
        x = noise_embeddings.detach()
        for layer in self.layers:
            x = layer(x, context, positions, mask)
        return self.norm(x[:, 1:])

    def loss(self, hidden, head, tokens, valid):
        # SGLang's BF16 assistant uses the raw shared vocabulary projection, not
        # the policy's multiplier/softcap. Train the selector only on in-support labels.
        logits = F.linear(hidden, head.detach()).float()
        labels = tokens[:, 1:]
        unary = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
        scores, ids = logits.topk(self.top_k, dim=-1)
        matches = ids == labels.unsqueeze(-1)
        hits = matches.any(-1) & valid
        conditional = scores + self.candidate_selector(hidden, tokens[:, :-1], ids)
        transition = F.cross_entropy(conditional.transpose(1, 2), matches.long().argmax(-1), reduction="none")
        total = (unary * valid + transition * hits).sum()
        return total, torch.stack(
            ((unary.detach() * valid).sum(), (transition.detach() * hits).sum(), hits.sum(), valid.sum())
        )
