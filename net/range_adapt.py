'Attention-range mixing with per-task tables, optional spatial prompts and low-rank adapters.'
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

import net.model as M

RANGES = (64, 128, 256, None)  # input pixels; None = whole map
GLOBAL_INIT = 6.0
STATE = {'code': None, 'task': None, 'in_w': None, 'stride': 0.5, 'pi': None, 'u': None,
         'grids': 2}  # 2: grids at (0,0) and (h/2,w/2); 4: also (h/2,0), (0,w/2), as TLC's half-window stride
K_PROTO = 5
PROTO_TEXT = ["Gaussian noise", "Rain degradation with rain lines", "Hazy degradation with normal haze",
              "Blur degradation with motion blur", "Lowlight degradation"]
DE_TO_PROTO = [0, 0, 0, 1, 2, 3, 4]  # dataset de_id -> prototype
FULL_TASKS = set()  # prototype indices always using full-map statistics (e.g. {2}: dehaze, measured to gain nothing)


def _attn(q, k, v, temperature, heads, topk):
    _, _, h, w = q.shape
    q = F.normalize(rearrange(q, 'b (n c) h w -> b n c (h w)', n=heads), dim=-1)
    k = F.normalize(rearrange(k, 'b (n c) h w -> b n c (h w)', n=heads), dim=-1)
    v = rearrange(v, 'b (n c) h w -> b n c (h w)', n=heads)
    a = (q @ k.transpose(-2, -1)) * temperature
    if topk:
        c = a.shape[-1]
        idx = torch.topk(a, k=int(c * 9 / 10), dim=-1)[1]
        a = torch.where(torch.zeros_like(a).scatter_(-1, idx, 1.) > 0, a, torch.full_like(a, float('-inf')))
    return rearrange(a.softmax(-1) @ v, 'b n c (h w) -> b (n c) h w', h=h, w=w)


def _grid(t, kh, kw, oh, ow, temperature, heads, topk):
    """Attention inside a grid of kh x kw windows whose origin is shifted by (-oh, -ow); the map is
    replicate-padded on all sides so every pixel lies in exactly one window."""
    b, c3, h, w = t.shape
    ph, pw = (-(h + oh)) % kh, (-(w + ow)) % kw
    if oh or ow or ph or pw:
        t = F.pad(t, (ow, pw, oh, ph), mode='replicate')
    H, W = t.shape[-2:]
    t = rearrange(t, 'b c (i p) (j s) -> (b i j) c p s', p=kh, s=kw)
    o = _attn(*t.chunk(3, 1), temperature, heads, topk)
    o = rearrange(o, '(b i j) c p s -> b c (i p) (j s)', b=b, i=H // kh, j=W // kw)
    return o[..., oh:oh + h, ow:ow + w]


def _windowed(q, k, v, temperature, heads, topk, win):
    """Statistics inside win x win windows: average of two non-overlapping grids, the second shifted by
    half a window, so each pixel sees two window contexts. None if one window covers the map."""
    h, w = q.shape[-2:]
    kh, kw = min(win, h), min(win, w)
    if kh >= h and kw >= w:
        return None
    t = torch.cat([q, k, v], 1)
    oh, ow = (kh // 2 if kh < h else 0), (kw // 2 if kw < w else 0)
    if STATE['grids'] == 4:
        offs = sorted({(0, 0), (oh, 0), (0, ow), (oh, ow)})
        return sum(_grid(t, kh, kw, i, j, temperature, heads, topk) for i, j in offs) / len(offs)
    a = _grid(t, kh, kw, 0, 0, temperature, heads, topk)
    b = _grid(t, kh, kw, oh, ow, temperature, heads, topk)
    return 0.5 * (a + b)


class RangeHead(nn.Module):
    """Degradation type (B,) in 0..K-1 -> softmax weights (B, heads, R); one independent logit table per type."""

    def __init__(self, heads):
        super().__init__()
        self.heads = heads
        init = torch.zeros(K_PROTO, heads, len(RANGES))
        init[..., -1] = GLOBAL_INIT
        self.logits = nn.Parameter(init)

    def forward(self, task):
        return self.logits[task].softmax(-1)


def _range_weights(mod, h, w):
    """(B, heads, R, 1, 1) from the degradation type, or (B, heads, R, h, w) with per-pixel terms."""
    logits = mod.range_head.logits[STATE['task']][..., None, None]
    if hasattr(mod, 'range_sp') and STATE['pi'] is not None:
        pi = F.interpolate(STATE['pi'], size=(h, w), mode='bilinear', align_corners=False)
        logits = logits + mod.range_sp(pi).view(-1, mod.num_heads, len(RANGES), h, w)
    wts = logits.softmax(2)
    if FULL_TASKS:
        full = torch.tensor([int(t) in FULL_TASKS for t in STATE['task'].tolist()], device=wts.device)
        if full.any():
            onehot = torch.zeros_like(wts[:1])
            onehot[:, :, -1] = 1
            wts = torch.where(full.view(-1, 1, 1, 1, 1), onehot, wts)
    return wts


def _mixed(mod, q, k, v, topk):
    heads, (h, w) = mod.num_heads, q.shape[-2:]
    out_g = _attn(q, k, v, mod.temperature, heads, topk)
    if STATE['code'] is None:
        return out_g
    wts = _range_weights(mod, h, w)
    c = out_g.shape[1] // heads
    per = lambda r: wts[:, :, r].repeat_interleave(c, 1)
    total = out_g * per(-1)
    for r, px in enumerate(RANGES[:-1]):
        win = max(8, int(round(px * w / STATE['in_w'])))
        o = _windowed(q, k, v, mod.temperature, heads, topk, win)
        total = total + (out_g if o is None else o) * per(r)
    return total


def _mdta_forward(self, x):
    q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
    return self.project_out(_mixed(self, q, k, v, False))


def _cross_forward(self, x_q, x_kv):
    q = self.q_dwconv(self.q(x_q))
    k, v = self.kv_dwconv(self.kv(x_kv)).chunk(2, dim=1)
    return self.project_out(_mixed(self, q, k, v, True) * self.attn4)


class DegradationEstimator(nn.Module):
    """Per-pixel soft assignment pi over the K prototypes at 1/4 input resolution."""

    def __init__(self, protos, width=64):
        super().__init__()
        self.register_buffer('protos', F.normalize(protos.float(), dim=-1))  # (K, 512)
        act = nn.GELU()
        self.body = nn.Sequential(
            nn.Conv2d(3, width // 2, 3, 2, 1), act, nn.Conv2d(width // 2, width, 3, 2, 1), act,
            nn.Conv2d(width, width, 3, 1, 2, dilation=2), act, nn.Conv2d(width, width, 3, 1, 4, dilation=4), act)
        self.glob = nn.Linear(width, width)
        self.proj = nn.Conv2d(2 * width, protos.shape[1], 1)
        self.logit_scale = nn.Parameter(torch.tensor(10.0).log())

    def forward(self, x):
        f = self.body(x)
        g = self.glob(f.mean((2, 3)))[..., None, None].expand_as(f)
        r = F.normalize(self.proj(torch.cat([f, g], 1)), dim=1)
        logits = torch.einsum('bdhw,kd->bkhw', r, self.protos) * self.logit_scale.exp().clamp(max=100)
        pi = logits.softmax(1)
        return pi, torch.einsum('bkhw,kd->bdhw', pi, self.protos), logits


def matching_loss(pi, logits, proto_ids, a_soft=0.7, a_hard=0.3):
    """Weak image-level matching and soft/hard load balancing; see THIRD_PARTY_NOTICES.md."""
    pbar = pi.mean((2, 3))
    l_match = F.nll_loss(torch.log(pbar + 1e-6), proto_ids)
    k = pi.shape[1]
    hard = F.one_hot(logits.argmax(1), k).permute(0, 3, 1, 2).float()
    hard = hard + pi - pi.detach()
    u_soft, u_hard = pbar.mean(0), hard.mean((0, 2, 3))
    l_bal = a_soft * (k * (u_soft ** 2).sum() - 1) + a_hard * (k * (u_hard ** 2).sum() - 1)
    return l_match, l_bal


def _fusion_forward(self, img_featur, text_code):
    """PromptFusionBlock.forward plus the per-pixel prompt on the query."""
    b = img_featur.shape[0]
    img_feature2 = img_featur
    idx = torch.topk(self.linear_layer3(self.linear_layer1(text_code)), k=2 * self.dim)[1]
    q = self.conv_out(self.conv1x1(img_featur)[torch.arange(b, device=img_featur.device).unsqueeze(1), idx])
    if STATE['u'] is not None:
        q = q + self.prompt_proj(F.interpolate(STATE['u'], size=q.shape[-2:], mode='bilinear', align_corners=False))
    att = self.select_attn(self.norm1(q), self.norm2(img_feature2))
    return att + self.ffn(self.norm3(att)), img_feature2


def _zero_conv(cin, cout, bias=True):
    c = nn.Conv2d(cin, cout, 1, bias=bias)
    nn.init.zeros_(c.weight)
    if bias:
        nn.init.zeros_(c.bias)
    return c


class TaskLoRA(nn.Module):
    """1x1 conv + a low-rank residual owned by one degradation type: y = W x + B_t A_t x for the image's type t.
    B is zero-initialised (start = wrapped conv). An image's gradient only reaches its own type's A_t, B_t,
    so tasks cannot interfere through these parameters."""

    def __init__(self, conv, rank):
        super().__init__()
        assert conv.kernel_size == (1, 1) and conv.groups == 1
        self.base = conv
        self.A = nn.Parameter(torch.randn(K_PROTO, rank, conv.in_channels) / conv.in_channels ** 0.5)
        self.B = nn.Parameter(torch.zeros(K_PROTO, conv.out_channels, rank))

    def forward(self, x):
        y = self.base(x)
        if STATE['task'] is None:
            return y
        t = STATE['task']
        r = torch.einsum('brc,bchw->brhw', self.A[t], x)
        return y + torch.einsum('bor,brhw->bohw', self.B[t], r)


def add_task_lora(model, rank):
    """Wrap qkv / project_out of every MDTA and project_in / project_out of every FFN in the Transformer blocks."""
    dev = next(model.parameters()).device
    n = 0
    for m in model.modules():
        if isinstance(m, M.TransformerBlock):
            for parent, name in ((m.attn, 'qkv'), (m.attn, 'project_out'), (m.ffn, 'project_in'), (m.ffn, 'project_out')):
                setattr(parent, name, TaskLoRA(getattr(parent, name), rank).to(dev))
                n += 1
    return n


def attach(model, spatial=False, prompt=False, protos=None):
    """Add range heads to every MDTA / PromptFusion cross attention of a RestorationNet; patch forwards.
    spatial / prompt also add the degradation estimator (needs protos, (K, 512) CLIP text embeddings)."""
    M.Attention.forward = _mdta_forward
    M.SparseCrossAttention.forward = _cross_forward
    dev = next(model.parameters()).device
    for m in model.modules():
        if isinstance(m, (M.Attention, M.SparseCrossAttention)):
            m.range_head = RangeHead(m.num_heads).to(dev)
            if spatial:
                m.range_sp = _zero_conv(K_PROTO, m.num_heads * len(RANGES), bias=False).to(dev)  # no shared offset
    if spatial or prompt:
        model.estimator = DegradationEstimator(protos).to(dev)
    if prompt:
        M.PromptFusionBlock.forward = _fusion_forward
        for m in model.modules():
            if isinstance(m, M.PromptFusionBlock):
                m.prompt_proj = _zero_conv(protos.shape[1], m.dim).to(dev)
    return model


def set_state(model, x, code, task):
    """Set the per-forward state (task: (B,) degradation type, see DE_TO_PROTO);
    returns (pi, logits) of the estimator or (None, None)."""
    STATE['code'], STATE['task'], STATE['in_w'] = code, task, x.shape[-1]
    pi = logits = None
    if hasattr(model, 'estimator'):
        pi, u, logits = model.estimator(x)
        STATE['pi'] = pi
        STATE['u'] = u if any(hasattr(m, 'prompt_proj') for m in model.modules()) else None
    return pi, logits


def clear_state():
    STATE['code'] = STATE['task'] = STATE['pi'] = STATE['u'] = None


def run(model, x, code, task):
    """Forward with range mixing for degradation type `task` ((B,) long); `code` is Restoration's CLIP code."""
    set_state(model, x, code, task)
    try:
        return model(x, code)
    finally:
        clear_state()
