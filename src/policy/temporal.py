"""Causal attention over one fused wrist observation per control tick.

PPO replays a complete episode in parallel. During collection only the
newest token is projected and each layer retains its own keys and values.
Linear attention biases (ALiBi) depend on tick distance, so longer audits
can slide the cache without changing positions or growing the context.
"""
import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention


class Block(nn.Module):
    def __init__(self, width, heads, expansion):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, expansion),
                                nn.GELU(), nn.Linear(expansion, width))

    def forward(self, x, bias, previous):
        batch, steps, width = x.shape
        qkv = self.qkv(self.norm(x)).view(batch, steps, 3, self.heads, width//self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        if previous is not None:
            old_k, old_v = previous
            k = torch.cat((old_k, k), dim=2)[:, :, -bias.size(-1):]
            v = torch.cat((old_v, v), dim=2)[:, :, -bias.size(-1):]
        length = k.size(2)
        mask = bias[:, length-steps:length, :length]
        attended = scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(attended.transpose(1, 2).reshape(batch, steps, width))
        return x + self.ff(x), (k, v)


class TemporalTransformer(nn.Module):
    def __init__(self, inputs, network, context):
        super().__init__()
        width, heads = network.hidden, network.heads
        if heads < 1 or width % heads or network.ff_width < 1:
            raise ValueError("Transformer needs positive heads dividing hidden width and positive ff_width")
        self.project = nn.Linear(inputs, width)
        self.blocks = nn.ModuleList(Block(width, heads, network.ff_width)
                                    for _ in range(network.layers))
        self.norm = nn.LayerNorm(width)
        ticks = torch.arange(context)
        distance = ticks[None, :] - ticks[:, None]
        slopes = 2. ** (-8*torch.arange(1, heads+1)/heads)
        bias = (slopes[:, None, None]*distance).masked_fill(distance > 0, -torch.inf)
        self.register_buffer("bias", bias, persistent=False)

    def forward(self, inputs, cache=None):
        steps = inputs.size(0)
        if steps > self.bias.size(-1) or (cache is not None and steps != 1):
            raise ValueError("Replay one full context or append one tick to a cache")
        x = self.project(inputs.transpose(0, 1))
        updated = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, self.bias, None if cache is None else cache[i])
            updated.append(kv)
        return self.norm(x).transpose(0, 1), updated
