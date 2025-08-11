#!/usr/bin/env python3
"""
Core Attention Only - GPT-OSS Window + Sink Attention
Focuses only on the core attention computation, matching HF's eager_attention_forward interface.
"""

import math
import argparse
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# FlexAttention (PyTorch 2.5+)
try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    HAVE_FLEX = True
except Exception as e:
    HAVE_FLEX = False
    FLEX_ERR = e


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat key/value tensors n_rep times for GQA."""
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class FlexAttentionCore(nn.Module):
    """
    Core attention using FlexAttention - matches eager_attention_forward interface.
    Takes pre-computed Q, K, V and applies window + sink attention.
    """
    
    def __init__(self, num_heads: int, window_size: Optional[int] = None):
        super().__init__()
        self.num_heads = num_heads
        self.window_size = window_size
        
        # Per-head sink parameters
        self.sinks = nn.Parameter(torch.zeros(num_heads))
    
    def forward(
        self, 
        query: torch.Tensor,  # (B, H, T, D)
        key: torch.Tensor,    # (B, H, T, D) 
        value: torch.Tensor,  # (B, H, T, D)
    ) -> torch.Tensor:
        """
        Core attention forward pass matching HF eager_attention_forward.
        
        Args:
            query: (batch_size, num_heads, seq_len, head_dim)
            key: (batch_size, num_heads, seq_len, head_dim) 
            value: (batch_size, num_heads, seq_len, head_dim)
        
        Returns:
            attn_output: (batch_size, num_heads, seq_len, head_dim)
        """
        if not HAVE_FLEX:
            raise RuntimeError(f"FlexAttention not available: {FLEX_ERR}")
        
        batch_size, num_heads, seq_len, head_dim = query.shape
        
        # Add virtual sink column (K=0, V=0) - this only affects attention weights normalization
        sink_key = torch.zeros(batch_size, num_heads, 1, head_dim, dtype=key.dtype, device=key.device)
        sink_value = torch.zeros_like(sink_key)
        
        key_with_sink = torch.cat([key, sink_key], dim=2)        # (B, H, T+1, D)
        value_with_sink = torch.cat([value, sink_value], dim=2)  # (B, H, T+1, D)
        
        # Block mask: causal + window + always allow sink
        def causal_window_sink_mask(b, h, q_idx, kv_idx):
            # Allow sink position (kv_idx == seq_len)
            is_sink = kv_idx == seq_len
            # Causal constraint
            is_causal = kv_idx <= q_idx
            # Window constraint (if specified)
            if self.window_size is not None:
                in_window = (q_idx - kv_idx) <= (self.window_size - 1)
                return is_sink | (is_causal & in_window)
            else:
                return is_sink | is_causal
        
        block_mask = create_block_mask(
            causal_window_sink_mask,
            B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len + 1,
            device=query.device
        )
        
        # Score modification: add sink logits
        def sink_score_mod(score, b, h, q_idx, kv_idx):
            return torch.where(kv_idx == seq_len, self.sinks[h], score)
        
        # Apply FlexAttention (it handles scaling internally)
        attn_output = flex_attention(
            query, 
            key_with_sink, 
            value_with_sink,
            block_mask=block_mask,
            score_mod=sink_score_mod,
            scale=1.0 / math.sqrt(head_dim)  # FlexAttention handles scaling
        )
        
        return attn_output


class HFEagerAttentionCore(nn.Module):
    """
    Core attention replicating HF's eager_attention_forward logic exactly.
    Takes pre-computed Q, K, V and applies window + sink attention.
    """
    
    def __init__(self, num_heads: int, window_size: Optional[int] = None):
        super().__init__()
        self.num_heads = num_heads
        self.window_size = window_size
        
        # Per-head sink parameters  
        self.sinks = nn.Parameter(torch.zeros(num_heads))
    
    def forward(
        self,
        query: torch.Tensor,  # (B, H, T, D)
        key: torch.Tensor,    # (B, H, T, D)
        value: torch.Tensor,  # (B, H, T, D)
    ) -> torch.Tensor:
        """
        Core attention forward pass exactly matching HF eager_attention_forward.
        
        Args:
            query: (batch_size, num_heads, seq_len, head_dim)
            key: (batch_size, num_heads, seq_len, head_dim)
            value: (batch_size, num_heads, seq_len, head_dim)
        
        Returns:
            attn_output: (batch_size, num_heads, seq_len, head_dim)
        """
        batch_size, num_heads, seq_len, head_dim = query.shape
        
        # Compute attention weights: Q @ K^T scaled
        attn_weights = torch.matmul(query, key.transpose(2, 3)) / math.sqrt(head_dim)
        
        # Apply causal mask (and window mask if specified)
        if self.window_size is not None or True:  # Always apply causal
            # Create causal mask
            causal_mask = torch.triu(
                torch.full((seq_len, seq_len), float('-inf'), device=attn_weights.device),
                diagonal=1
            )
            
            # Apply window mask if specified  
            if self.window_size is not None:
                # Mask positions beyond window
                for i in range(seq_len):
                    for j in range(seq_len):
                        if i - j >= self.window_size:
                            causal_mask[i, j] = float('-inf')
            
            attn_weights = attn_weights + causal_mask
        
        # Add sink logits (HF pattern: cat with sink column, then softmax)
        sinks = self.sinks.reshape(1, -1, 1, 1).expand(batch_size, -1, seq_len, -1)
        combined_logits = torch.cat([attn_weights, sinks], dim=-1)
        
        # Prevent overflow by subtracting max (HF does this)
        combined_logits = combined_logits - combined_logits.max(dim=-1, keepdim=True).values
        
        # Apply softmax
        attn_probs = F.softmax(combined_logits, dim=-1, dtype=torch.float32).to(query.dtype)
        
        # Drop sink probabilities and compute output (HF pattern)
        attn_weights = attn_probs[..., :-1]  # Drop sink column
        attn_output = torch.matmul(attn_weights, value)
        
        return attn_output


def test_core_attention(
    device="cpu",
    dtype=torch.float32,
    batch_size=2,
    seq_len=8,
    num_heads=4,
    head_dim=16,
    window_size=4,
    seed=42
):
    """Test that both core attention implementations match."""
    torch.manual_seed(seed)
    
    if not HAVE_FLEX:
        print(f"⚠️  FlexAttention not available: {FLEX_ERR}")
        print("Testing HF implementation only...")
    
    # Create modules
    flex_core = FlexAttentionCore(num_heads, window_size).to(device=device, dtype=dtype)
    hf_core = HFEagerAttentionCore(num_heads, window_size).to(device=device, dtype=dtype)
    
    # Initialize HF sink parameters with random non-zero values and copy to flex
    with torch.no_grad():
        # Set HF sinks to random values between -1 and 1
        hf_core.sinks.uniform_(-1.0, 1.0)
        if HAVE_FLEX:
            # Copy HF sinks to flex implementation
            flex_core.sinks.copy_(hf_core.sinks)
    
    print(f"Sink parameters: {hf_core.sinks.data}")
    if HAVE_FLEX:
        print(f"Flex sinks match: {torch.equal(flex_core.sinks, hf_core.sinks)}")
    
    # Create random Q, K, V (already projected and RoPE applied)
    query = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
    key = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
    value = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
    
    print(f"Input shapes: Q={query.shape}, K={key.shape}, V={value.shape}")
    
    # Test HF implementation
    hf_output = hf_core(query, key, value)
    print(f"HF output shape: {hf_output.shape}")
    print(f"HF output stats: mean={hf_output.mean().item():.6f}, std={hf_output.std().item():.6f}")
    
    if HAVE_FLEX:
        # Test FlexAttention implementation
        flex_output = flex_core(query, key, value)
        print(f"Flex output shape: {flex_output.shape}")
        print(f"Flex output stats: mean={flex_output.mean().item():.6f}, std={flex_output.std().item():.6f}")
        
        # Compare outputs
        diff = (flex_output - hf_output).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        
        print(f"Max absolute difference: {max_diff:.6e}")
        print(f"Mean absolute difference: {mean_diff:.6e}")
        
        # Test forward pass tolerance
        try:
            torch.testing.assert_close(flex_output, hf_output, atol=1e-1, rtol=1e-1)
            print("✅ Forward pass verification PASSED")
        except AssertionError as e:
            print(f"❌ Forward pass verification FAILED: {e}")
            return False
        
        # Test backward pass - gradient on sink parameters
        print("\n=== Testing backward pass (sink gradients) ===")
        
        # Create a loss to backpropagate through (use same random tensor for both)
        grad_output = torch.randn_like(hf_output)
        loss_hf = (hf_output * grad_output).sum()
        loss_flex = (flex_output * grad_output).sum()
        
        # Backward pass
        loss_hf.backward()
        loss_flex.backward()
        
        # Check sink parameter gradients
        hf_sink_grad = hf_core.sinks.grad
        flex_sink_grad = flex_core.sinks.grad
        
        print(f"HF sink gradients: {hf_sink_grad}")
        print(f"Flex sink gradients: {flex_sink_grad}")
        
        if hf_sink_grad is not None and flex_sink_grad is not None:
            grad_diff = (flex_sink_grad - hf_sink_grad).abs()
            max_grad_diff = grad_diff.max().item()
            mean_grad_diff = grad_diff.mean().item()
            
            print(f"Max gradient difference: {max_grad_diff:.6e}")
            print(f"Mean gradient difference: {mean_grad_diff:.6e}")
            
            try:
                torch.testing.assert_close(flex_sink_grad, hf_sink_grad, atol=1e-1, rtol=1e-1)
                print("✅ Backward pass (sink gradients) verification PASSED")
                return True
            except AssertionError as e:
                print(f"❌ Backward pass verification FAILED: {e}")
                return False
        else:
            print("❌ One or both implementations have None gradients")
            return False
    else:
        print("✅ HF core attention runs successfully")
        return True


def main():
    parser = argparse.ArgumentParser(description="Test core attention implementations")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--num-heads", type=int, default=64)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--window-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    dtype = dtype_map[args.dtype]
    
    print(f"Testing core attention on {args.device} with {args.dtype}")
    print(f"Config: batch_size={args.batch_size}, seq_len={args.seq_len}, "
          f"num_heads={args.num_heads}, head_dim={args.head_dim}, window_size={args.window_size}")
    
    success = test_core_attention(
        device=args.device,
        dtype=dtype,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        num_heads=args.num_heads,
        head_dim=args.head_dim,
        window_size=args.window_size,
        seed=args.seed
    )
    
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())