"""
Hierarchical Reasoning Model (HRM) for sequential reasoning

Based on the paper: "Hierarchical Reasoning Model" (arxiv:2506.21734v3)

The HRM consists of:
- Low-level (L) module: Fast, detailed computations (updates every timestep)
- High-level (H) module: Slow, abstract planning (updates every T timesteps)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import HRMConfig
import math


class TransformerBlock(nn.Module):
    """
    Standard transformer block with multi-head attention and MLP.
    Based on modern LLM architecture (Llama-style).
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads

        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # MLP (Gated Linear Unit style)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

        # RMSNorm (following modern LLMs)
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, context=None):
        """
        Args:
            x: (B, seq_len, d_model) - Input sequence
            context: (B, ctx_len, d_model) - Optional context for cross-attention

        Returns:
            output: (B, seq_len, d_model)
        """
        # Self-attention with residual
        normed = self.norm1(x)
        if context is not None:
            # Cross-attention if context provided
            attn_out, _ = self.attention(normed, context, context)
        else:
            # Self-attention
            attn_out, _ = self.attention(normed, normed, normed)

        x = x + self.dropout(attn_out)

        # MLP with residual
        normed = self.norm2(x)
        mlp_out = self.mlp(normed)
        x = x + mlp_out

        return x


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    More stable than LayerNorm and used in modern LLMs.
    """

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Calculate RMS
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        # Normalize and scale
        x = x / rms * self.weight
        return x


class RecurrentTransformer(nn.Module):
    """
    Recurrent transformer module (used for both L and H modules).
    """

    def __init__(self, d_model, num_layers, num_heads, d_ff, dropout=0.1):
        super().__init__()

        self.d_model = d_model
        self.num_layers = num_layers

        # Stack of transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # Output norm
        self.norm = RMSNorm(d_model)

    def forward(self, x, context=None):
        """
        Args:
            x: (B, seq_len, d_model) - Input sequence
            context: (B, ctx_len, d_model) - Optional context

        Returns:
            output: (B, seq_len, d_model)
        """
        # Pass through all transformer blocks
        for block in self.blocks:
            x = block(x, context)

        # Final normalization
        x = self.norm(x)

        return x


class HierarchicalReasoningModel(nn.Module):
    """
    Hierarchical Reasoning Model with low-level and high-level modules.

    Architecture:
    - Input network: Projects input patches to working representation
    - Low-level (L) module: Fast, detailed computations
    - High-level (H) module: Slow, abstract reasoning
    - Output network: Projects H state to output prediction
    """

    def __init__(self, config=HRMConfig()):
        super().__init__()
        self.config = config

        # Input network - projects patch embeddings to working representation
        self.input_network = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            RMSNorm(config.d_model)
        )

        # Low-level recurrent module
        self.low_level = RecurrentTransformer(
            d_model=config.d_model,
            num_layers=config.num_layers_low,
            num_heads=config.num_heads,
            d_ff=config.d_ff,
            dropout=config.dropout
        )

        # High-level recurrent module
        self.high_level = RecurrentTransformer(
            d_model=config.d_model,
            num_layers=config.num_layers_high,
            num_heads=config.num_heads,
            d_ff=config.d_ff,
            dropout=config.dropout
        )

        # Projection layers for combining states
        self.combine_for_low = nn.Linear(config.d_model * 2 + config.d_model, config.d_model)
        self.combine_for_high = nn.Linear(config.d_model * 2, config.d_model)

        # Output network
        self.output_network = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            RMSNorm(config.d_model),
            nn.Linear(config.d_model, config.d_model)
        )

        # Q-head for Adaptive Computation Time (optional)
        if config.use_act:
            self.q_head = nn.Sequential(
                nn.Linear(config.d_model, 64),
                nn.GELU(),
                nn.Linear(64, 2)  # halt, continue
            )

        # Initialize hidden states
        self._init_hidden_states()

    def _init_hidden_states(self):
        """
        Initialize hidden states from truncated normal distribution.
        """
        # These will be registered as buffers and initialized per batch
        pass

    def init_states(self, batch_size, seq_len, device):
        """
        Initialize hidden states for a batch.

        Args:
            batch_size: Batch size
            seq_len: Sequence length
            device: Device to create tensors on

        Returns:
            z_L: (B, seq_len, d_model) - Low-level state
            z_H: (B, seq_len, d_model) - High-level state
        """
        # Initialize from truncated normal (std=1, truncation=2)
        z_L = torch.randn(batch_size, seq_len, self.config.d_model, device=device)
        z_L = torch.clamp(z_L, -2, 2)

        z_H = torch.randn(batch_size, seq_len, self.config.d_model, device=device)
        z_H = torch.clamp(z_H, -2, 2)

        return z_L, z_H

    def forward_step(self, z_L, z_H, x_tilde):
        """
        Single timestep update.

        Args:
            z_L: (B, seq_len, d_model) - Current low-level state
            z_H: (B, seq_len, d_model) - Current high-level state
            x_tilde: (B, seq_len, d_model) - Input representation

        Returns:
            z_L_new: (B, seq_len, d_model) - Updated low-level state
        """
        # Combine previous L state, H state, and input
        # Element-wise addition is simple but we can use a projection for better mixing
        combined = torch.cat([z_L, z_H, x_tilde], dim=-1)
        combined = self.combine_for_low(combined)

        # Update low-level state
        z_L_new = self.low_level(combined)

        return z_L_new

    def high_level_update(self, z_H, z_L):
        """
        Update high-level state using converged low-level state.

        Args:
            z_H: (B, seq_len, d_model) - Current high-level state
            z_L: (B, seq_len, d_model) - Converged low-level state

        Returns:
            z_H_new: (B, seq_len, d_model) - Updated high-level state
        """
        # Combine previous H state and final L state
        combined = torch.cat([z_H, z_L], dim=-1)
        combined = self.combine_for_high(combined)

        # Update high-level state
        z_H_new = self.high_level(combined)

        return z_H_new

    def forward(self, x, N=None, T=None, return_intermediates=False):
        """
        Full forward pass through HRM.

        Args:
            x: (B, seq_len, d_model) - Input sequence (patch embeddings)
            N: Number of high-level cycles (default from config)
            T: Number of low-level timesteps per cycle (default from config)
            return_intermediates: Whether to return intermediate states

        Returns:
            output: (B, seq_len, d_model) - Output prediction
            intermediates: Optional dict of intermediate states
        """
        N = N or self.config.N
        T = T or self.config.T

        B, seq_len, _ = x.shape
        device = x.device

        # Project input to working representation
        x_tilde = self.input_network(x)

        # Initialize states
        z_L, z_H = self.init_states(B, seq_len, device)

        intermediates = [] if return_intermediates else None

        # Main loop: N cycles of T timesteps each
        for n in range(N):
            # Low-level loop (T steps with fixed H)
            z_H_fixed = z_H.detach()  # Fix H during this cycle

            for t in range(T):
                z_L = self.forward_step(z_L, z_H_fixed, x_tilde)

                if return_intermediates:
                    intermediates.append({
                        'cycle': n,
                        'timestep': t,
                        'z_L': z_L.detach(),
                        'z_H': z_H.detach()
                    })

            # High-level update (once per cycle)
            z_H = self.high_level_update(z_H, z_L)

        # Generate output from final H state
        output = self.output_network(z_H)

        if return_intermediates:
            return output, {'states': intermediates, 'final_z_H': z_H, 'final_z_L': z_L}
        else:
            return output

    def forward_with_act(self, x, M_max=None):
        """
        Forward pass with Adaptive Computation Time.

        Args:
            x: (B, seq_len, d_model) - Input sequence
            M_max: Maximum number of segments

        Returns:
            output: (B, seq_len, d_model) - Output prediction
            num_segments: Number of segments used
        """
        if not self.config.use_act:
            raise ValueError("ACT not enabled in config")

        M_max = M_max or self.config.M_max

        # This is a simplified version - full ACT with Q-learning
        # would require training the Q-head
        # For now, just run for a fixed number of segments

        output = self.forward(x)
        return output, M_max
