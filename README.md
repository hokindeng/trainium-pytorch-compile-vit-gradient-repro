# torch.compile: silently wrong gradient for a small ViT on two inputs when 64 embedding columns are kept

**Area:** torch.compile · wrong result, no error · **Status:** reproduces on torch-neuronx 2.14.3.1 with neuronx-cc 2.29 (December 2026) · **Run time:** several minutes (one ViT compilation per run)

A ViT (width 192, 3 heads, 197 tokens, 4 layers) encodes two inputs of batch size 4. The first 64 columns of each embedding are kept (`backbone(x)[:, :64]`) and the loss is the sum of those. In eager mode on the device the loss and the gradient match CPU. Under `torch.compile(backend="neuron")` the loss still matches and the gradient does not, and nothing is raised:

```
DIM=64 DEPTH=4 width=192 heads=3 tokens=197 batch=4
loss      cpu 79.367554   eager 79.367531   compiled 79.367523
gradient relative difference to CPU:   eager 5.7e-07   compiled 1.1e-01
parameters with a wrong gradient: 42 of 54; worst:
   backbone.blocks.3.norm1.weight   0.49
   backbone.blocks.2.norm1.weight   0.49
RESULT: BUG REPRODUCED (compiled gradient differs from CPU, eager matches)
```

Keeping 63 or 65 columns instead gives `compiled 5.6e-07`. The result is deterministic: the same wrong values in repeated runs and on different cores. With 12 layers the difference is 2.0e-01 (138 of 150 parameters).

What changes it, one change at a time (85 runs) ([table](https://github.com/hokindeng/trainium-pytorch-compile-vit-gradient-repro/blob/main/results/variants.md)):

| still wrong | correct again |
|---|---|
| 4, 6, 12 layers | 1, 2, 3 layers |
| batch 4, 8 | batch 1, 2, 3 |
| columns `[:, 0:64]`, `[:, 64:128]`, `[:, 128:192]`, `narrow(1, 0, 64)` | any other width tried (1 to 128 except 64), `[:, 1:65]`, no slice |
| 3 heads | 1, 2, 4, 6 heads (same width 192) |
| 197 or 170 tokens | 17, 50, 226 tokens; no class token (196 tokens) |
| the same tensor passed twice | one call on the concatenated batch; a single input |
| with or without `scaled_dot_product_attention`, with or without position embedding | selecting the columns by `torch.split`, by multiplying with a 0/1 mask, or by a matmul with `eye(192, 64)` |
| loss = sum, sum of squares, InfoNCE (MSE between the two views: wrong at 12 layers, correct at 4) | widths 96, 128, 256, 320, 384 |
| timm `VisionTransformer` instead of the plain one | |

With an InfoNCE loss and the embeddings returned as outputs, the forward outputs are wrong as well (embedding off by 12 to 20%, loss by 3 to 4%), not only the gradient. That is how we found it: a contrastive method with a ViT-Tiny backbone and a loss on `embedding[:, :64]` trained on different numbers when compiled.

`NEURON_COMPILER_OPT_LEVEL=-O1` / `-O3`, `TORCH_NEURONX_INLINE_INVOKE_SUBGRAPH=1` and `TORCH_NEURONX_SLICE_SCATTER_PAD_SELECT_MAX_BYTES=0` did not change the result (we did not verify that the first one reaches the compiler). [aws-neuron/aws-neuron-sdk#1520](https://github.com/aws-neuron/aws-neuron-sdk/issues/1520) also reports a silently wrong compiled gradient on neuronx-cc 2.29; we do not know whether the cause is shared.

## Expected

The compiled gradient equals the eager gradient (difference around 1e-6), as it does for 63 or 65 columns.

## Why it matters

Nothing signals the failure: the loss is right, training runs, and the model is updated with a gradient that is 11 to 20% off. We noticed it only because one method's compiled run diverged from its eager run, and we cannot tell which other graphs are affected.

## Run

Needs a Trainium instance with the Neuron PyTorch packages (we used the DLAMI environment `aws_neuronx_venv_torch_neuronx_2_14_3_1`); uses one NeuronCore. No dataset and no library other than `torch` and `torch-neuronx`.

```bash
python run.py 64
python run.py 63
python run.py 65
python run.py 64 12
```

Every run ends with a `RESULT:` line. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (the model, the three runs (CPU, eager, compiled) and the comparison); `probe.py` (the same model with one switch per variation; it produced `results/variants.md`); [`results/variants.md`](results/variants.md) (the table referred to above).

## Output on trn2

```
$ python run.py 64
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
DIM=64 DEPTH=4 width=192 heads=3 tokens=197 batch=4
loss      cpu 79.367554   eager 79.367531   compiled 79.367523
gradient relative difference to CPU:   eager 5.7e-07   compiled 1.1e-01
parameters with a wrong gradient: 42 of 54; worst:
   backbone.blocks.3.norm1.weight   0.49
   backbone.blocks.2.norm1.weight   0.49
   backbone.blocks.2.norm1.bias     0.43
   backbone.blocks.1.norm1.bias     0.41
   backbone.blocks.3.norm1.bias     0.37
RESULT: BUG REPRODUCED (compiled gradient differs from CPU, eager matches)

$ python run.py 63
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
DIM=63 DEPTH=4 width=192 heads=3 tokens=197 batch=4
loss      cpu 88.375000   eager 88.374985   compiled 88.374985
gradient relative difference to CPU:   eager 5.6e-07   compiled 5.6e-07
RESULT: gradients match

$ python run.py 65
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
DIM=65 DEPTH=4 width=192 heads=3 tokens=197 batch=4
loss      cpu 69.900421   eager 69.900398   compiled 69.900406
gradient relative difference to CPU:   eager 5.7e-07   compiled 5.7e-07
RESULT: gradients match

$ python run.py 64 12
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
DIM=64 DEPTH=12 width=192 heads=3 tokens=197 batch=4
loss      cpu 53.271347   eager 53.271355   compiled 53.271347
gradient relative difference to CPU:   eager 7.2e-07   compiled 2.0e-01
parameters with a wrong gradient: 138 of 150; worst:
   backbone.blocks.3.norm1.weight   0.56
   backbone.blocks.8.norm1.weight   0.52
   backbone.blocks.3.norm1.bias     0.50
   backbone.blocks.1.norm1.bias     0.46
   backbone.blocks.1.norm1.weight   0.45
RESULT: BUG REPRODUCED (compiled gradient differs from CPU, eager matches)
```

Same text as a file: [`results/trn2_output.txt`](results/trn2_output.txt).

## Environment

```
torch-neuronx             : 2.14.3.1.5+b3b0a82
torch                     : 2.14.0+cpu
neuronx-cc                : 2.29.40821.0+49bd17bc
nki                       : 0.8.1+48175565016.gc1567cff
Neuron driver             : 2.32.27.0
aws-neuronx-runtime-lib   : 2.36.47.0-16ab5d80c
aws-neuronx-collectives   : 2.36.15.0-8875d385c
aws-neuronx-tools         : 2.34.58.0-e55ceef94
instance type             : trn2.48xlarge
logical NeuronCore config : 2
device usable from torch  : yes
OS                        : Linux-7.0.0-1021-aws-x86_64-with-glibc2.39
Python                    : 3.12.3
```

(`python -m torch_neuronx.collect_env`, Neuron DLAMI venv `aws_neuronx_venv_torch_neuronx_2_14_3_1`.)

## Context

Found while adding Trainium support (native PyTorch backend) to [stable-pretraining](https://github.com/galilai-group/stable-pretraining), a self-supervised learning library, by comparing every method with CPU on identical weights, inputs and random draws. Reported to the AWS Neuron team as [aws-neuron/torch-neuronx#1069](https://github.com/aws-neuron/torch-neuronx/issues/1069).

Author: Hokin Deng · License: Apache-2.0
