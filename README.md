# gpt-oss window attention with sink via FlexAttention

An implementation of gpt-oss window attention with sink via FlexAttention.

Flash Attention's support for attention sink is still [ongoing](https://github.com/Dao-AILab/flash-attention/issues/1797). 

Why not making it work by [FlexAttention](https://pytorch.org/blog/flexattention/)? 

## Installation

This repo uses `uv` to manage the deps:

```bash
uv sync

source .venv/bin/activate
```


## Quick Start

### Running Verification Tests

```bash
# Test with default GPT-OSS-120B config (seq_len=20, heads=64, window=128)
python main.py

# Test with custom configuration
python main.py --seq-len 1024 --num-heads 32 --window-size 64 --device cuda

# Test on CPU with float32
python main.py --device cpu --dtype float32 --seq-len 512 --num-heads 16

# Small test for quick verification
python main.py --seq-len 16 --num-heads 4 --head-dim 32 --window-size 8
```

## Architecture Details

### FlexAttention Implementation

The `FlexAttentionCore` uses PyTorch's FlexAttention API with:

1. **Block Mask**: Defines causal + sliding window + sink access pattern
2. **Score Modification**: Adds per-head sink logits to attention scores
3. **Virtual Sink Tokens**: Appends zero K/V vectors that only affect normalization


## Verification Results

Torch 2.7.1 + CUDA 12.8 + Nvidia RTX 5090:

```
python3 main.py --seq-len 1024
Testing core attention on cuda with bfloat16
Config: batch_size=1, seq_len=1024, num_heads=64, head_dim=64, window_size=128
Sink parameters: tensor([ 0.2256, -0.9805, -0.2031, -0.9180, -0.6875, -0.0352,  0.4727, -0.1885,
         0.0378, -0.4258, -0.5156,  0.8438,  0.6602, -0.9297, -0.2246, -0.8359,
         0.5469, -0.4414,  0.0277, -0.5859, -0.9844,  0.7500,  0.9375, -0.7617,
        -0.6055, -0.0996, -0.8984, -0.0216,  0.8672, -0.2383, -0.8984, -0.4668,
         0.2988, -0.4648, -0.6523,  0.7148, -0.4473, -0.5820, -0.8594,  0.5391,
         0.2197, -0.3105,  0.9688, -0.0618,  0.8398,  0.4258, -0.7891,  0.6289,
        -0.7812,  0.2197, -0.6484,  0.6797,  0.7422,  0.4570, -0.4922, -0.6680,
         0.4531, -0.2021, -0.4609,  0.6055, -0.1777, -0.7031, -0.9531, -0.5352],
       device='cuda:0', dtype=torch.bfloat16)
Flex sinks match: True
Input shapes: Q=torch.Size([1, 64, 1024, 64]), K=torch.Size([1, 64, 1024, 64]), V=torch.Size([1, 64, 1024, 64])
HF output shape: torch.Size([1, 64, 1024, 64])
HF output stats: mean=0.000212, std=0.160156
Flex output shape: torch.Size([1, 64, 1024, 64])
Flex output stats: mean=0.000212, std=0.160156
Max absolute difference: 1.953125e-03
Mean absolute difference: 7.450581e-09
✅ Forward pass verification PASSED

=== Testing backward pass (sink gradients) ===
HF sink gradients: tensor([-4.5000, -0.3984,  1.7812, -1.3828, -2.7500,  4.5000, -2.1562, -0.2715,
        -3.0781, -0.0496, -1.3359,  6.8750,  2.2500, -0.7305,  1.1406,  1.0703,
        -0.4746,  2.3594, -1.5859, -0.9883, -0.6641, -2.3281,  8.7500,  0.8242,
         0.1152, -3.3906,  0.1816,  2.9219, -2.7344, -4.0000,  3.2812, -1.0000,
         3.2656,  2.2969,  2.0312, -3.5312, -0.7578,  1.8906, -2.8281, -1.2266,
        -5.0000, -1.5312, -3.5312,  0.7812,  0.1094,  3.5781,  1.9688, -5.8750,
         0.0422, -1.9609, -1.5078, -0.1738, -0.9180,  1.4062, -0.6797, -1.8672,
        -4.4062,  3.2188,  2.7500, -4.9375, -2.7500, -6.0000, -2.2500,  1.7031],
       device='cuda:0', dtype=torch.bfloat16)
Flex sink gradients: tensor([-4.5000, -0.4023,  1.7812, -1.3750, -2.7500,  4.5000, -2.1562, -0.2656,
        -3.0938, -0.0486, -1.3281,  6.8750,  2.2500, -0.7266,  1.1328,  1.0703,
        -0.4883,  2.3750, -1.5938, -0.9844, -0.6719, -2.3125,  8.7500,  0.8242,
         0.1167, -3.3906,  0.1875,  2.9375, -2.7188, -4.0000,  3.2656, -1.0156,
         3.2344,  2.2969,  2.0312, -3.5469, -0.7539,  1.8906, -2.8125, -1.2031,
        -5.0312, -1.5312, -3.5312,  0.7656,  0.1064,  3.5625,  1.9688, -5.8750,
         0.0427, -1.9922, -1.5000, -0.1660, -0.9102,  1.3984, -0.6758, -1.8828,
        -4.4062,  3.2188,  2.7656, -4.9688, -2.7344, -5.9688, -2.2656,  1.6953],
       device='cuda:0', dtype=torch.bfloat16)
Max gradient difference: 3.125000e-02
Mean gradient difference: 8.483887e-03
✅ Backward pass (sink gradients) verification PASSED
```

## Citation

If you use this implementation in your research, please cite:

```bibtex
@software{gpt_oss_flex_attention,
  title={GPT-OSS FlexAttention Window + Sink Attention},
  author={Yifan Pi},
  year={2025},
  url={https://github.com/piyifan123/flex-gpt-oss-sink-attn}
}
```

## References

- [PyTorch FlexAttention](https://pytorch.org/docs/stable/generated/torch.nn.attention.flex_attention.html)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [OpenAI GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b)