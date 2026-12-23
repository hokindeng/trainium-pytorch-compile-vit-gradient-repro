# Wrong compiled gradient: which variants trigger it

`probe.py key=value ...`, one process per row. Defaults: plain-PyTorch ViT, `depth=12 width=192 heads=3 img=224 patch=16` (197 tokens), `batch=4`, two calls of the backbone (`call=two`), keep columns `[:, :64]` (`dim=64 slice=index`), `loss=sum`. "gradient" is the relative difference to the CPU gradient of the same step; eager mode on the device is at 1e-6 or below in every row.

## 12 layers (defaults), one change per row

| arguments | compiled gradient | parameters wrong | compiled loss |
|---|---|---|---|
| `pool=avg` | **WRONG** 3e-01 | 138 of 150 | 0e+00 |
| `batch=1` | 1e-06 | 0 | 0e+00 |
| `batch=8` | **WRONG** 2e-01 | 138 of 150 | 3e-07 |
| `(defaults)` | **WRONG** 2e-01 | 138 of 150 | 0e+00 |
| `call=cat` | 7e-07 | 0 | 0e+00 |
| `depth=1` | 4e-07 | 0 | 2e-07 |
| `depth=2` | 5e-07 | 0 | 4e-07 |
| `depth=4` | **WRONG** 1e-01 | 42 of 54 | 4e-07 |
| `depth=6` | **WRONG** 1e-01 | 66 of 78 | 3e-07 |
| `dim=32` | 7e-07 | 0 | 0e+00 |
| `dim=63` | 7e-07 | 0 | 2e-07 |
| `dim=65` | 7e-07 | 0 | 4e-07 |
| `dim=80` | 7e-07 | 0 | 3e-07 |
| `dim=95` | 7e-07 | 0 | 2e-06 |
| `dim=96` | 7e-07 | 0 | 5e-07 |
| `slice=mask` | 7e-07 | 0 | 7e-08 |
| `slice=matmul` | 7e-07 | 0 | 1e-07 |
| `slice=narrow` | **WRONG** 2e-01 | 138 of 150 | 0e+00 |
| `loss=nce ret=all` | **WRONG** 6e-01 | 150 of 150 | **WRONG** 2e-02 |
| `loss=nce` | **WRONG** 2e-01 | 138 of 150 | 5e-07 |
| `cls=0 pool=avg` | 4e-07 | 0 | 0e+00 |
| `pos=0` | **WRONG** 2e-01 | 137 of 149 | 9e-08 |
| `sdpa=0` | **WRONG** 2e-01 | 138 of 150 | 1e-07 |
| `call=one` | 1e-06 | 0 | 7e-08 |
| `img=32 patch=8 depth=2` | 1e-06 | 0 | 5e-07 |
| `img=32 patch=8` | 1e-06 | 0 | 2e-07 |
| `slice=split` | 7e-07 | 0 | 0e+00 |
| `loss=sq` | **WRONG** 2e-01 | 138 of 150 | 1e-07 |
| `ret=all` | **WRONG** 2e-01 | 138 of 150 | 0e+00 |
| `width=384 heads=6 dim=128` | 8e-07 | 0 | 2e-06 |
| `width=384 heads=6` | 8e-07 | 0 | 9e-07 |
| `width=96 dim=48` | 6e-07 | 0 | 3e-07 |
| `width=96 dim=32` | 6e-07 | 0 | 2e-06 |
| `impl=timm pool=avg` | 6e-07 | 0 | 4e-07 |
| `impl=timm` | **WRONG** 3e-02 | 138 of 150 | 0e+00 |
| `impl=timm depth=1` | 3e-07 | 0 | 2e-07 |
| `impl=timm depth=2` | 3e-07 | 0 | 0e+00 |
| `impl=timm depth=4` | **WRONG** 2e-02 | 42 of 54 | 3e-07 |
| `impl=timm sdpa=0` | **WRONG** 3e-02 | 138 of 150 | 4e-07 |

## 4 layers (`depth=4`), one change per row

| arguments | compiled gradient | parameters wrong | compiled loss |
|---|---|---|---|
| `depth=3` | 5e-07 | 0 | 2e-07 |
| `depth=4` | **WRONG** 1e-01 | 42 of 54 | 4e-07 |
| `depth=4` | **WRONG** 1e-01 | 42 of 54 | 4e-07 |
| `depth=4` | **WRONG** 1e-01 | 42 of 54 | 4e-07 |
| `depth=4` | **WRONG** 1e-01 | 42 of 54 | 4e-07 |
| `depth=4 batch=2` | 7e-07 | 0 | 1e-07 |
| `depth=4 batch=3` | 6e-07 | 0 | 4e-07 |
| `depth=4 batch=8` | **WRONG** 1e-01 | 42 of 54 | 2e-07 |
| `depth=4 call=cat` | 6e-07 | 0 | 4e-07 |
| `depth=4 dim=1` | 6e-07 | 0 | 2e-07 |
| `depth=4 dim=128` | 6e-07 | 0 | 2e-07 |
| `depth=4 dim=16` | 6e-07 | 0 | 6e-07 |
| `depth=4 dim=2` | 6e-07 | 0 | 1e-06 |
| `depth=4 dim=4` | 6e-07 | 0 | 1e-07 |
| `depth=4 dim=48` | 5e-07 | 0 | 6e-07 |
| `depth=4 dim=60` | 6e-07 | 0 | 2e-07 |
| `depth=4 dim=62` | 6e-07 | 0 | 2e-07 |
| `depth=4 dim=66` | 6e-07 | 0 | 9e-08 |
| `depth=4 dim=68` | 5e-07 | 0 | 1e-07 |
| `depth=4 dim=72` | 6e-07 | 0 | 1e-07 |
| `depth=4 dim=8` | 5e-07 | 0 | 1e-06 |
| `depth=4 heads=1` | 6e-07 | 0 | 1e-07 |
| `depth=4 heads=2` | 6e-07 | 0 | 1e-07 |
| `depth=4 heads=4` | 6e-07 | 0 | 2e-07 |
| `depth=4 heads=6` | 6e-07 | 0 | 3e-07 |
| `depth=4 img=112` | 7e-07 | 0 | 2e-07 |
| `depth=4 img=208` | **WRONG** 3e-02 | 35 of 54 | 2e-06 |
| `depth=4 img=240` | 6e-07 | 0 | 3e-07 |
| `depth=4` | **WRONG** 1e-01 | 42 of 54 | 4e-07 |
| `depth=4 slice=mask` | 6e-07 | 0 | 5e-07 |
| `depth=4 loss=mse` | 1e-06 | 0 | 8e-08 |
| `depth=4 loss=nce ret=all` | **WRONG** 5e-01 | 54 of 54 | **WRONG** 3e-02 |
| `depth=4 cls=0 pool=avg` | 3e-07 | 0 | 0e+00 |
| `depth=4 sdpa=0 pos=0` | **WRONG** 1e-01 | 41 of 53 | 1e-07 |
| `depth=4 patch=32` | 1e-06 | 0 | 2e-07 |
| `depth=4` | **WRONG** 1e-01 | 42 of 54 | 4e-07 |
| `depth=4 same=1` | **WRONG** 1e-01 | 42 of 54 | 2e-07 |
| `depth=4 slice=split` | 6e-07 | 0 | 4e-07 |
| `depth=4 start=1` | 6e-07 | 0 | 3e-07 |
| `depth=4 start=128` | **WRONG** 1e-01 | 42 of 54 | 2e-07 |
| `depth=4 start=64` | **WRONG** 1e-01 | 42 of 54 | 7e-07 |
| `depth=4 width=128 heads=2` | 5e-07 | 0 | 2e-07 |
| `depth=4 width=256 heads=8` | 6e-07 | 0 | 2e-07 |
| `depth=4 width=256 heads=4` | 7e-07 | 0 | 0e+00 |
| `depth=4 width=320 heads=5` | 6e-07 | 0 | 8e-08 |
