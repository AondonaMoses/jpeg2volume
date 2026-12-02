"""
Subtask A: Slice Reordering Model

Given a set of SHUFFLED JPEG slices, predict the correct spatial ordering.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from shared.slice_encoder import SliceEncoder
from shared.transformer_blocks import TransformerEncoder, LearnedPositionalEncoding


class SliceReorderingModel(nn.Module):
    def __init__(self, image_height, image_width, patch_height, patch_width,
                 embed_dim=256, encoder_depth=2, encoder_heads=4,
                 reorder_depth=4, reorder_heads=8, max_slices=256,
                 dropout=0.1):
        """
        Args:
            image_height, image_width:  Spatial dims of each slice
            patch_height, patch_width:  Patch dims for slice encoder
            embed_dim:                  Token embedding dimension
            encoder_depth:              Depth of within-slice encoder
            encoder_heads:              Heads for within-slice encoder
            reorder_depth:              Depth of cross-slice reordering transformer
            reorder_heads:              Heads for reordering transformer
            max_slices:                 Maximum number of slices (for position classes)
            dropout:                    Dropout rate
        """
        super().__init__()
        
        self.embed_dim = embed_dim
        self.max_slices = max_slices
        
        # Slice encoder: JPEG slice -> single token
        self.slice_encoder = SliceEncoder(
            image_height=image_height,
            image_width=image_width,
            patch_height=patch_height,
            patch_width=patch_width,
            embed_dim=embed_dim,
            encoder_depth=encoder_depth,
            encoder_heads=encoder_heads,
            dropout=dropout
        )
        
        # Cross-slice transformer
        self.reorder_transformer = TransformerEncoder(
            dim=embed_dim,
            depth=reorder_depth,
            heads=reorder_heads,
            dim_head=embed_dim // reorder_heads,
            mlp_dim=embed_dim * 4,
            dropout=dropout
        )
        
        # Position prediction head
        # Predicts which position (0 to max_slices-1) each slice belongs to
        self.position_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, max_slices)
        )
    
    def forward(self, input_slices, padding_mask=None, num_slices=None):
        """
        Args:
            input_slices:  (B, T, 1, H, W) - shuffled JPEG slices
            padding_mask:  (B, T) - True for padded positions
            num_slices:    (B,) - actual number of slices per sample
        Returns:
            position_logits: (B, T, max_slices) - logits for position prediction
        """
        b, t, c, h, w = input_slices.shape
        
        # Encode each slice into a single token
        slice_tokens = self.slice_encoder.encode_sequence(input_slices)  # (B, T, D)
        
        # Process through reordering transformer (no positional encoding!)
        # The model sees tokens without position info and must infer order
        reorder_out = self.reorder_transformer(
            slice_tokens,
            key_padding_mask=padding_mask
        )  # (B, T, D)
        
        # Predict position for each slice
        position_logits = self.position_head(reorder_out)  # (B, T, max_slices)
        
        # Mask logits to only valid positions if num_slices provided
        if num_slices is not None:
            for i in range(b):
                n = num_slices[i].item()
                position_logits[i, :, n:] = float('-inf')
        
        return position_logits
    
    def predict_order(self, input_slices, padding_mask=None, num_slices=None):
        """
        Inference: predict the reordered sequence.
        
        Returns:
            reordered_slices: (B, T, 1, H, W)
            predicted_positions: (B, T) - predicted position for each input slice
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(input_slices, padding_mask, num_slices)
            
            # Use Hungarian matching or greedy assignment for 1-to-1 mapping
            predicted_positions = self._greedy_assign(logits, padding_mask, num_slices)
            
            # Reorder slices based on predictions
            b, t, c, h, w = input_slices.shape
            reordered = torch.zeros_like(input_slices)
            for i in range(b):
                n = num_slices[i].item() if num_slices is not None else t
                for j in range(n):
                    pos = predicted_positions[i, j].item()
                    if 0 <= pos < n:
                        reordered[i, pos] = input_slices[i, j]
            
            return reordered, predicted_positions
    
    def _greedy_assign(self, logits, padding_mask=None, num_slices=None):
        """
        Greedy 1-to-1 assignment: each slice gets a unique position.
        """
        b, t, max_pos = logits.shape
        predicted = torch.full((b, t), -1, dtype=torch.long, device=logits.device)
        
        for i in range(b):
            n = num_slices[i].item() if num_slices is not None else t
            probs = logits[i, :n, :n].softmax(dim=-1)  # (n, n)
            
            used_positions = set()
            used_slices = set()
            
            # Get all (slice, position) pairs sorted by probability
            flat_probs = probs.reshape(-1)
            sorted_indices = flat_probs.argsort(descending=True)
            
            for flat_idx in sorted_indices:
                s = flat_idx.item() // n
                p = flat_idx.item() % n
                if s not in used_slices and p not in used_positions:
                    predicted[i, s] = p
                    used_slices.add(s)
                    used_positions.add(p)
                if len(used_slices) == n:
                    break
        
        return predicted


class ReorderingLoss(nn.Module):
    """
    Loss function for slice reordering.
    
    Combines:
      1. Cross-entropy loss for position classification
      2. pairwise ranking loss (slice i before slice j)
    """
    def __init__(self, use_ranking_loss=True, ranking_weight=0.5):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=-1)
        self.use_ranking_loss = use_ranking_loss
        self.ranking_weight = ranking_weight
    
    def forward(self, position_logits, gt_positions, padding_mask=None):
        """
        Args:
            position_logits: (B, T, max_slices)
            gt_positions:    (B, T) - ground truth position indices
            padding_mask:    (B, T) - True for padded positions
        """
        b, t, num_classes = position_logits.shape
        
        # Flatten for cross-entropy
        logits_flat = position_logits.reshape(-1, num_classes)
        targets_flat = gt_positions.reshape(-1)
        
        # Mask padded positions
        if padding_mask is not None:
            valid = ~padding_mask.reshape(-1)
            logits_flat = logits_flat[valid]
            targets_flat = targets_flat[valid]
        
        ce = self.ce_loss(logits_flat, targets_flat)
        
        if not self.use_ranking_loss:
            return ce
        
        # Pairwise ranking loss: correct relative ordering
        ranking_loss = torch.tensor(0.0, device=position_logits.device)
        count = 0
        
        for i in range(b):
            n = (~padding_mask[i]).sum().item() if padding_mask is not None else t
            positions = gt_positions[i, :n]
            pred_pos = position_logits[i, :n].argmax(dim=-1).float()
            
            # For each pair, predicted positions should maintain same relative order
            for a in range(min(n, 8)):  # sample pairs to avoid O(n^2)
                for c in range(a + 1, min(n, 8)):
                    if positions[a] < positions[c]:
                        ranking_loss += F.relu(pred_pos[c] - pred_pos[a] + 1.0).mean()
                        count += 1
        
        if count > 0:
            ranking_loss = ranking_loss / count
        
        return ce + self.ranking_weight * ranking_loss
