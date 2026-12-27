"""The trained networks, copied from the EchoNet Part 4 and Part 5 notebooks."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def build_r3d18():
    """R3D-18 with greyscale input and one EF output."""
    model = torchvision.models.video.r3d_18(weights=None)
    old = model.stem[0]
    model.stem[0] = nn.Conv3d(1, old.out_channels, kernel_size=old.kernel_size, stride=old.stride,
                              padding=old.padding, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


class MambaBlock(nn.Module):
    # Mamba-1 mixer (Gu & Dao, 2023), same structure and initialisation as the reference implementation.
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_min=0.001, dt_max=0.1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.dt_rank = math.ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)        # -> x branch and gate z
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                groups=self.d_inner, padding=d_conv - 1)          # causal depthwise conv
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)  # -> delta, B, C
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # Initialise delta so that softplus(bias) lies in [dt_min, dt_max] (as in official Mamba)
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = dt.clamp(min=1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))           # inverse of softplus
        # S4D-real initialisation: A = -[1, 2, ..., d_state] for every channel
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

    def forward(self, x):                      # x: (B, L, d_model)
        L = x.shape[1]
        x_branch, z = self.in_proj(x).chunk(2, dim=-1)
        x_branch = self.conv1d(x_branch.transpose(1, 2))[..., :L].transpose(1, 2)   # keep causal part
        x_branch = F.silu(x_branch)
        y = self.selective_scan(x_branch)
        y = y * F.silu(z)                      # gating
        return self.out_proj(y)

    def selective_scan(self, u):               # u: (B, L, d_inner)
        with torch.autocast(device_type=u.device.type, enabled=False):   # scan in float32 for stability
            u = u.float()
            batch, L, _ = u.shape
            delta, B_t, C_t = torch.split(self.x_proj(u), [self.dt_rank, self.d_state, self.d_state], dim=-1)
            delta = F.softplus(self.dt_proj(delta))                   # (B, L, d_inner)  input-dependent step
            A = -torch.exp(self.A_log.float())                        # (d_inner, d_state)
            dA = torch.exp(delta.unsqueeze(-1) * A)                   # (B, L, d_inner, d_state)  A_bar
            dBu = delta.unsqueeze(-1) * B_t.unsqueeze(2) * u.unsqueeze(-1)   # B_bar * x_t
            h = torch.zeros(batch, self.d_inner, self.d_state, device=u.device)
            ys = []
            for t in range(L):                                        # the recurrence h_t = A_bar h_{t-1} + B_bar x_t
                h = dA[:, t] * h + dBu[:, t]
                ys.append((h * C_t[:, t].unsqueeze(1)).sum(-1))       # y_t = C_t h_t
            y = torch.stack(ys, dim=1) + u * self.D                   # + D skip
        return y


class BiMambaLayer(nn.Module):
    # Stage 3 - pre-norm residual layer with a forward and a backward selective scan over time.
    def __init__(self, d_model, d_state=16, bidirectional=True, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.forward_mamba = MambaBlock(d_model, d_state=d_state)
        self.backward_mamba = MambaBlock(d_model, d_state=d_state) if bidirectional else None
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                      # (B, T, d_model)
        h = self.norm(x)
        out = self.forward_mamba(h)
        if self.backward_mamba is not None:
            out = out + torch.flip(self.backward_mamba(torch.flip(h, dims=[1])), dims=[1])
        return x + self.dropout(out)


class AttentionPooling(nn.Module):
    # Stage 4 - learnable weights over frames (softmax), weighted sum -> one video vector.
    def __init__(self, d_model, hidden=128):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d_model, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, h):                      # (B, T, d) -> (B, d), weights (B, T)
        weights = torch.softmax(self.score(h).squeeze(-1).float(), dim=1)
        pooled = (weights.unsqueeze(-1) * h.float()).sum(dim=1)
        return pooled, weights


class SpatialAttentionPool(nn.Module):
    # Learns which positions of the 7x7 feature map matter (e.g. the left ventricle).
    # Initialised to uniform weights, i.e. it starts exactly as global average pooling.
    def __init__(self, channels):
        super().__init__()
        self.score = nn.Conv2d(channels, 1, kernel_size=1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, x):                                              # (N, C, H, W)
        w = torch.softmax(self.score(x).flatten(1).float(), dim=1)     # (N, H*W)
        return (x.flatten(2).float() * w.unsqueeze(1)).sum(-1), w      # (N, C), (N, H*W)


class CardioMambaV2(nn.Module):
    def __init__(self, d_model=256, n_layers=2, d_state=16, bidirectional=True, use_aux=True,
                 keep_temporal_resolution=True, spatial_attention=True, dropout=0.1):
        super().__init__()
        r3d = build_r3d18()
        if keep_temporal_resolution:             # layers 3-4: no down-sampling in time (weights unchanged)
            for layer in [r3d.layer3, r3d.layer4]:
                layer[0].conv1[0].stride = (1, 2, 2)
                layer[0].downsample[0].stride = (1, 2, 2)
        self.backbone = nn.Sequential(r3d.stem, r3d.layer1, r3d.layer2, r3d.layer3, r3d.layer4)
        self.spatial_pool = SpatialAttentionPool(512) if spatial_attention else None
        self.token_proj = nn.Sequential(nn.Linear(512, d_model), nn.LayerNorm(d_model))
        self.layers = nn.ModuleList([BiMambaLayer(d_model, d_state, bidirectional, dropout) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.temporal_pool = AttentionPooling(d_model)
        self.ef_head = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))
        self.aux_head = nn.Linear(d_model, 2) if use_aux else None

    def forward(self, x, return_attention=False):                     # x: (B, 1, T, H, W)
        f = self.backbone(x)                                           # (B, 512, T', 7, 7)
        B, C, T, H, W = f.shape
        f = f.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        if self.spatial_pool is not None:
            tokens, _ = self.spatial_pool(f)
        else:
            tokens = f.float().mean(dim=(2, 3))
        h = self.token_proj(tokens.reshape(B, T, C))                   # (B, T', d_model)
        for layer in self.layers:
            h = layer(h)
        h = self.final_norm(h)
        video_vec, weights = self.temporal_pool(h)                     # (B, d_model), (B, T')
        out = self.ef_head(video_vec)
        if self.aux_head is not None:
            out = torch.cat([out, self.aux_head(video_vec)], dim=1)
        if return_attention:
            return out, weights
        return out
