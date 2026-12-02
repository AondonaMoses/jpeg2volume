"""
Slice Encoder with Attention-Based Pooling

"""

import torch
import torch.nn as nn
from einops import rearrange


class AttentionPooling(nn.Module):
    """
    Attention-based pooling to collapse a set of tokens into a single vector.
    Uses a learnable query that attends to all input tokens.
    """
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim))
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        """
        Args:
            x: (B, N, D) - N tokens of dimension D
        Returns:
            (B, D) - single pooled vector per sample
        """
        b = x.shape[0]
        query = self.query.expand(b, -1, -1)  # (B, 1, D)
        pooled, _ = self.attn(query, x, x)     # (B, 1, D)
        pooled = self.norm(pooled.squeeze(1))   # (B, D)
        return pooled


class SliceEncoder(nn.Module):
    """
    Encodes a single 2D JPEG slice into one embedding vector.
    """
    def __init__(self, image_height, image_width, patch_height, patch_width,
                 embed_dim=256, encoder_depth=2, encoder_heads=4, dropout=0.1):
        super().__init__()
        
        self.patch_h = patch_height
        self.patch_w = patch_width
        self.h_patches = image_height // patch_height
        self.w_patches = image_width // patch_width
        self.num_patches = self.h_patches * self.w_patches
        self.patch_dim = patch_height * patch_width  # single channel
        self.embed_dim = embed_dim
        
        # Patch projection
        self.patch_embed = nn.Linear(self.patch_dim, embed_dim)
        
        # Spatial positional embeddings (within a single slice)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, self.num_patches, embed_dim)
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # Mini transformer to contextualise patches within a slice
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=encoder_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=encoder_depth)
        
        # Attention pooling: many patch tokens -> one slice token
        self.pool = AttentionPooling(embed_dim)
    
    def forward(self, x):
        """
        Args:
            x: (B, 1, H, W) - single grayscale slice
        Returns:
            (B, embed_dim) - one embedding per slice
        """
        b = x.shape[0]
        
        # Patchify: (B, 1, H, W) -> (B, num_patches, patch_dim)
        x = rearrange(x, 'b 1 (hp ph) (wp pw) -> b (hp wp) (ph pw)',
                       ph=self.patch_h, pw=self.patch_w)
        
        # Project patches
        x = self.patch_embed(x)  # (B, num_patches, embed_dim)
        
        # Add spatial positional embeddings
        x = x + self.pos_embedding
        x = self.dropout(x)
        
        # Transformer encoder for within-slice context
        x = self.encoder(x)  # (B, num_patches, embed_dim)
        
        # Attention pooling -> single token
        x = self.pool(x)  # (B, embed_dim)
        
        return x
    
    def encode_sequence(self, jpeg_sequence):
        """
        Encode an entire sequence of JPEG slices into a sequence of tokens.
        
        Args:
            jpeg_sequence: (B, T, 1, H, W) - T ordered JPEG slices
        Returns:
            (B, T, embed_dim) - one token per slice
        """
        b, t, c, h, w = jpeg_sequence.shape
        
        # Reshape to process all slices at once
        x = rearrange(jpeg_sequence, 'b t c h w -> (b t) c h w')
        
        # Encode each slice
        tokens = self.forward(x)  # (B*T, embed_dim)
        
        # Reshape back
        tokens = rearrange(tokens, '(b t) d -> b t d', b=b, t=t)
        
        return tokens
