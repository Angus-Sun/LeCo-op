import torch.nn as nn


class AdaLNBlock(nn.Module):
    def __init__(self, dim=128, cond_dim=32, num_heads=4):
        super().__init__()
        # no fixed scale/shift as we supply our own from the action latent below
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.ReLU(), nn.Linear(dim * 4, dim))
        # splits into scale1, shift1, scale2, shift2 in forward()
        self.modulation = nn.Linear(cond_dim, dim * 4)

    def forward(self, x, cond, causal_mask):
        scale1, shift1, scale2, shift2 = self.modulation(cond).chunk(4, dim=-1)

        h = self.norm1(x) * (1 + scale1) + shift1
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask)  
        x = x + attn_out  

        h = self.norm2(x) * (1 + scale2) + shift2
        x = x + self.mlp(h)
        return x


class Predictor(nn.Module):
    def __init__(self, frame_dim=128, action_dim=32, num_heads=4, num_layers=2):
        super().__init__()
        self.blocks = nn.ModuleList([
            AdaLNBlock(frame_dim, action_dim, num_heads) for i in range(num_layers)
        ])

    def forward(self, frame_latents, action_latents):
        T = frame_latents.shape[1]
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T).to(frame_latents.device)
        x = frame_latents
        for block in self.blocks:
            x = block(x, action_latents, causal_mask)
        return x
