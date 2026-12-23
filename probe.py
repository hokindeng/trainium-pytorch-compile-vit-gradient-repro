"""Minimising: compiled ViT called on two inputs, output sliced, backward -> wrong gradient.

    python probe.py key=value ...
      impl=timm|mini     timm VisionTransformer or the plain-torch ViT below
      depth=12 width=192 heads=3 img=224 patch=16
      cls=1 pos=1 sdpa=1 pool=token|avg  (mini: all; timm: pool, sdpa)
      dim=64             keep the first `dim` columns of the embedding (0 = no slice)
      call=two|cat|one   two calls / one call on the concatenated batch / a single input
      loss=sum|nce|mse|sq
      ret=loss|all
      slice=index|narrow|split|mask|matmul   how the columns are selected
      start=0            first selected column (slice=index)
      same=0             1: feed the same tensor to both calls
"""
import json
import sys

import torch
import torch.nn.functional as F
import torch_neuronx  # noqa: F401

def versions():
    import importlib.metadata as md
    import platform

    found = []
    for n in ("torch", "torch-neuronx", "neuronx-cc"):
        try:
            found.append(f"{n} {md.version(n)}")
        except md.PackageNotFoundError:
            pass
    return ", ".join(found) + f", Python {platform.python_version()}"


class Block(torch.nn.Module):
    def __init__(self, w, h, sdpa):
        super().__init__()
        self.n1, self.n2 = torch.nn.LayerNorm(w), torch.nn.LayerNorm(w)
        self.qkv, self.proj = torch.nn.Linear(w, 3 * w), torch.nn.Linear(w, w)
        self.fc1, self.fc2 = torch.nn.Linear(w, 4 * w), torch.nn.Linear(4 * w, w)
        self.h, self.sdpa = h, sdpa

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(b, n, 3, self.h, c // self.h).permute(2, 0, 3, 1, 4).unbind(0)
        if self.sdpa:
            a = F.scaled_dot_product_attention(q, k, v)
        else:
            a = ((q * (c // self.h) ** -0.5) @ k.transpose(-2, -1)).softmax(-1) @ v
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, c))
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class MiniViT(torch.nn.Module):
    def __init__(self, depth, width, heads, img, patch, cls, pos, sdpa, pool):
        super().__init__()
        self.patch_embed = torch.nn.Conv2d(3, width, patch, patch)
        n = (img // patch) ** 2 + (1 if cls else 0)
        self.cls_token = torch.nn.Parameter(torch.randn(1, 1, width) * 0.02) if cls else None
        self.pos_embed = torch.nn.Parameter(torch.randn(1, n, width) * 0.02) if pos else None
        self.blocks = torch.nn.ModuleList(Block(width, heads, sdpa) for _ in range(depth))
        self.norm = torch.nn.LayerNorm(width)
        self.pool = pool

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        if self.cls_token is not None:
            x = torch.cat([self.cls_token.expand(x.size(0), -1, -1), x], dim=1)
        if self.pos_embed is not None:
            x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x[:, 0] if self.pool == "token" else x.mean(1)


def make_backbone(c):
    if c["impl"] == "timm":
        import timm
        from timm.layers import set_fused_attn

        set_fused_attn(bool(c["sdpa"]))
        return timm.models.VisionTransformer(
            img_size=c["img"], patch_size=c["patch"], embed_dim=c["width"], depth=c["depth"], num_heads=c["heads"],
            num_classes=0, global_pool=c["pool"], class_token=bool(c["cls"]),
        )
    return MiniViT(c["depth"], c["width"], c["heads"], c["img"], c["patch"], c["cls"], c["pos"], c["sdpa"], c["pool"])


class Net(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.backbone, self.c = make_backbone(c), c

    def select(self, e):
        d, how = self.c["dim"], self.c["slice"]
        if d == 0:
            return e
        if how == "index":
            return e[:, self.c["start"] : self.c["start"] + d]
        if how == "narrow":
            return e.narrow(1, 0, d)
        if how == "split":
            return torch.split(e, [d, e.size(1) - d], dim=1)[0]
        if how == "mask":
            m = torch.zeros(e.size(1), device=e.device)
            m[:d] = 1.0
            return e * m
        if how == "matmul":
            return e @ torch.eye(e.size(1), d, device=e.device)
        raise ValueError(how)

    def forward(self, x1, x2):
        c = self.c
        if c["call"] == "two":
            es = [self.backbone(x1), self.backbone(x2)]
        elif c["call"] == "cat":
            es = list(self.backbone(torch.cat([x1, x2])).chunk(2))
        else:
            es = [self.backbone(x1)]
        ps = [self.select(e) for e in es]
        if c["loss"] == "sum":
            loss = sum(p.sum() for p in ps)
        elif c["loss"] == "sq":
            loss = sum(p.pow(2).sum() for p in ps)
        elif c["loss"] == "mse":
            loss = F.mse_loss(ps[0], ps[-1].detach() + 1.0)
        else:
            a, b = F.normalize(ps[0], dim=-1), F.normalize(ps[-1], dim=-1)
            t = torch.arange(a.size(0), device=a.device)
            loss = (F.cross_entropy(a @ b.T / 0.1, t) + F.cross_entropy(b @ a.T / 0.1, t)) / 2
        out = {"loss": loss}
        if c["ret"] == "all":
            out["embedding"], out["projection"] = torch.cat(es), torch.cat(ps)
        return out


def run(dev, compiled, c):
    torch.manual_seed(0)
    net = Net(c).to(dev).train()
    if compiled:
        net.compile(backend="neuron", dynamic=False)
    g = torch.Generator().manual_seed(1)
    xs = [torch.randn(c["batch"], 3, c["img"], c["img"], generator=g).to(dev) for _ in range(2)]
    if c["same"]:
        xs[1] = xs[0].clone()
    out = net(*xs)
    out["loss"].backward()
    grads = {n: (torch.zeros_like(p) if p.grad is None else p.grad).detach().float().cpu() for n, p in net.named_parameters()}
    return {k: v.detach().float().cpu() for k, v in out.items()}, grads


if __name__ == "__main__":
    c = dict(impl="mini", depth=12, width=192, heads=3, img=224, patch=16, cls=1, pos=1, sdpa=1, pool="token",
             dim=64, call="two", loss="sum", ret="loss", slice="index", batch=4, same=0, start=0)
    for a in sys.argv[1:]:
        k, v = a.split("=")
        c[k] = v if isinstance(c[k], str) else int(v)
    print(versions(), flush=True)
    rel = lambda a, b: float((a - b).norm() / b.norm().clamp_min(1e-12))
    ref, ref_g = run("cpu", False, c)
    flat = lambda g: torch.cat([v.flatten() for v in g.values()])
    res = {"cfg": " ".join(sys.argv[1:]) or "(defaults)"}
    for tag, compiled in (("eager", False), ("compiled", True)):
        try:
            out, g = run("neuron", compiled, c)
            r = {k: rel(out[k], ref[k]) for k in ref}
            r["gradient"] = rel(flat(g), flat(ref_g))
            res[tag] = {k: float(f"{v:.2e}") for k, v in r.items()}
            res[tag + "_ok"] = all(v < 1e-3 for v in r.values())
            if not res[tag + "_ok"]:
                per = sorted(((rel(g[n], ref_g[n]), n) for n in g), reverse=True)
                res[tag + "_worst_params"] = [(n, float(f"{v:.2e}")) for v, n in per[:6]]
                res[tag + "_params_wrong"] = f"{sum(v > 1e-3 for v, _ in per)} of {len(per)}"
        except Exception as e:  # noqa: BLE001
            res[tag] = f"{type(e).__name__}: {' '.join(str(e).split())[:300]}"
    print("VMIN", json.dumps(res), flush=True)
