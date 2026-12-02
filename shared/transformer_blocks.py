"""
Shared Transformer Components

Reusable transformer blocks for all subtasks.
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequence positions."""
    def __init__(self, dim, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, dim)
    
    def forward(self, seq_len):
        """Returns positional encoding for given sequence length."""
        return self.pe[:, :seq_len, :]


class LearnedPositionalEncoding(nn.Module):
    """Learned positional encoding."""
    def __init__(self, dim, max_len=512):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, dim))
    
    def forward(self, seq_len):
        return self.pos_embedding[:, :seq_len, :]


class TransformerBlock(nn.Module):
    """Standard pre-norm transformer block."""
    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x, key_padding_mask=None):
        # Pre-norm self-attention
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, key_padding_mask=key_padding_mask)
        x = x + attn_out
        # Pre-norm FFN
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    """Stack of transformer blocks."""
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(dim, heads, dim_head, mlp_dim, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
    
    def forward(self, x, key_padding_mask=None):
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask)
        return self.norm(x)


class TransformerDecoder(nn.Module):
    """Transformer decoder with cross-attention to encoder outputs."""
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleDict({
                'self_attn_norm': nn.LayerNorm(dim),
                'self_attn': nn.MultiheadAttention(
                    embed_dim=dim, num_heads=heads, dropout=dropout, batch_first=True
                ),
                'cross_attn_norm': nn.LayerNorm(dim),
                'cross_attn': nn.MultiheadAttention(
                    embed_dim=dim, num_heads=heads, dropout=dropout, batch_first=True
                ),
                'ffn_norm': nn.LayerNorm(dim),
                'ffn': nn.Sequential(
                    nn.Linear(dim, mlp_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(mlp_dim, dim),
                    nn.Dropout(dropout)
                )
            }))
        self.norm = nn.LayerNorm(dim)
    
    def forward(self, x, encoder_output, memory_key_padding_mask=None):
        for layer in self.layers:
            # Self-attention
            x_norm = layer['self_attn_norm'](x)
            sa_out, _ = layer['self_attn'](x_norm, x_norm, x_norm)
            x = x + sa_out
            # Cross-attention to encoder
            x_norm = layer['cross_attn_norm'](x)
            ca_out, _ = layer['cross_attn'](
                x_norm, encoder_output, encoder_output,
                key_padding_mask=memory_key_padding_mask
            )
            x = x + ca_out
            # FFN
            x = x + layer['ffn'](layer['ffn_norm'](x))
        return self.norm(x)
