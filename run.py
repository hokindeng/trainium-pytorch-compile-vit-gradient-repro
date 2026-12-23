"""torch.compile(backend="neuron") returns a wrong gradient (no error) for a small ViT training step.

A plain-PyTorch ViT (no timm) encodes two inputs, the first DIM columns of each embedding are kept,
and the loss is their sum. Eager mode on the device matches CPU; the compiled model returns the right
loss but a gradient that is off by several percent.  Keeping 63 or 65 columns instead of 64 gives
the right gradient.

    python run.py [DIM=64] [DEPTH=4]

Run each DIM in its own process. More variants: probe.py.
"""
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

DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 64
DEPTH = int(sys.argv[2]) if len(sys.argv) > 2 else 4
WIDTH, HEADS, IMG, PATCH, BATCH = 192, 3, 224, 16, 4


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = torch.nn.LayerNorm(WIDTH), torch.nn.LayerNorm(WIDTH)
        self.qkv, self.proj = torch.nn.Linear(WIDTH, 3 * WIDTH), torch.nn.Linear(WIDTH, WIDTH)
        self.fc1, self.fc2 = torch.nn.Linear(WIDTH, 4 * WIDTH), torch.nn.Linear(4 * WIDTH, WIDTH)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, n, 3, HEADS, c // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, c))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class ViT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = torch.nn.Conv2d(3, WIDTH, PATCH, PATCH)
        self.cls_token = torch.nn.Parameter(torch.randn(1, 1, WIDTH) * 0.02)
        self.pos_embed = torch.nn.Parameter(torch.randn(1, (IMG // PATCH) ** 2 + 1, WIDTH) * 0.02)
        self.blocks = torch.nn.ModuleList(Block() for _ in range(DEPTH))
        self.norm = torch.nn.LayerNorm(WIDTH)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(x.size(0), -1, -1), x], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)[:, 0]


class TwoViews(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = ViT()

    def forward(self, x1, x2):
        return self.backbone(x1)[:, :DIM].sum() + self.backbone(x2)[:, :DIM].sum()


def step(device, compiled):
    torch.manual_seed(0)
    net = TwoViews().to(device)
    if compiled:
        net.compile(backend="neuron", dynamic=False)
    g = torch.Generator().manual_seed(1)
    x1, x2 = (torch.randn(BATCH, 3, IMG, IMG, generator=g).to(device) for _ in range(2))
    loss = net(x1, x2)
    loss.backward()
    return float(loss.detach().cpu()), {n: p.grad.detach().float().cpu() for n, p in net.named_parameters()}


def rel(a, b):
    flat = lambda g: torch.cat([v.flatten() for v in g.values()])
    return float((flat(a) - flat(b)).norm() / flat(b).norm())


print(versions())
print(f"DIM={DIM} DEPTH={DEPTH} width={WIDTH} heads={HEADS} tokens={(IMG // PATCH) ** 2 + 1} batch={BATCH}")
cpu_loss, cpu_grad = step("cpu", False)
eager_loss, eager_grad = step("neuron", False)
comp_loss, comp_grad = step("neuron", True)
e, c = rel(eager_grad, cpu_grad), rel(comp_grad, cpu_grad)
print(f"loss      cpu {cpu_loss:.6f}   eager {eager_loss:.6f}   compiled {comp_loss:.6f}")
print(f"gradient relative difference to CPU:   eager {e:.1e}   compiled {c:.1e}")
if c > 1e-3:
    wrong = sorted(((float((comp_grad[n] - cpu_grad[n]).norm() / cpu_grad[n].norm().clamp_min(1e-12)), n) for n in cpu_grad), reverse=True)
    print(f"parameters with a wrong gradient: {sum(v > 1e-3 for v, _ in wrong)} of {len(wrong)}; worst:")
    for v, n in wrong[:5]:
        print(f"   {n:32s} {v:.2f}")
print("RESULT:", "BUG REPRODUCED (compiled gradient differs from CPU, eager matches)" if c > 1e-3 and e < 1e-3 else "gradients match" if c < 1e-3 else "eager differs too")
