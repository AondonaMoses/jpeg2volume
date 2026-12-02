"""
Combined Reordering + Missing Slice Prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from shared.slice_encoder import SliceEncoder
from shared.transformer_blocks import (
    TransformerEncoder, TransformerDecoder, LearnedPositionalEncoding
)
from preprocessing.missing_slices.model import SliceDecoder


class CombinedModel(nn.Module):
    def __init__(self, image_height, image_width, patch_height, patch_width,
                 embed_dim=256, slice_encoder_depth=2, slice_encoder_heads=4,
                 reorder_depth=4, reorder_heads=8,
                 decoder_depth=4, decoder_heads=8,
                 max_slices=256, dropout=0.1):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.max_slices = max_slices
        self.image_height = image_height
        self.image_width = image_width
        
        # ---- Shared Slice Encoder ----
        self.slice_encoder = SliceEncoder(
            image_height=image_height,
            image_width=image_width,
            patch_height=patch_height,
            patch_width=patch_width,
            embed_dim=embed_dim,
            encoder_depth=slice_encoder_depth,
            encoder_heads=slice_encoder_heads,
            dropout=dropout
        )
        
        # ---- Phase 1: Reordering ----
        # No positional encoding - must infer from content
        self.reorder_transformer = TransformerEncoder(
            dim=embed_dim,
            depth=reorder_depth,
            heads=reorder_heads,
            dim_head=embed_dim // reorder_heads,
            mlp_dim=embed_dim * 4,
            dropout=dropout
        )
        
        # Position prediction head
        self.position_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, max_slices)
        )
        
        # Missing position detection head
        # Predicts total number of slices (regression) to know if slices are missing
        self.total_slices_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1)  # predict total count
        )
        
        # ---- Phase 2: Missing Slice Reconstruction ----
        self.pos_encoding = LearnedPositionalEncoding(embed_dim, max_slices)
        self.mask_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        
        # Re-encode with positional info after reordering
        self.reconstruction_encoder = TransformerEncoder(
            dim=embed_dim,
            depth=reorder_depth // 2,
            heads=reorder_heads,
            dim_head=embed_dim // reorder_heads,
            mlp_dim=embed_dim * 4,
            dropout=dropout
        )
        
        self.reconstruction_decoder = TransformerDecoder(
            dim=embed_dim,
            depth=decoder_depth,
            heads=decoder_heads,
            dim_head=embed_dim // decoder_heads,
            mlp_dim=embed_dim * 4,
            dropout=dropout
        )
        
        self.slice_decoder = SliceDecoder(
            embed_dim=embed_dim,
            image_height=image_height,
            image_width=image_width
        )
    
    def forward(self, input_slices, gt_positions=None, present_mask=None,
                num_slices=None, padding_mask=None):
        """
        Full forward pass for training.
        
        Args:
            input_slices:  (B, T_in, 1, H, W) - shuffled, incomplete slices
            gt_positions:  (B, T_in) - true position of each input slice
            present_mask:  (B, T_full) - 1=present, 0=missing
            num_slices:    (B,) - total number of slices (including missing)
            padding_mask:  (B, T_in) - True=padded
        Returns:
            position_logits:      (B, T_in, max_slices)
            predicted_total:      (B,) - predicted total slice count
            predicted_slices:     list of (T_miss, 1, H, W) tensors
            missing_positions:    list of position tensors
        """
        b = input_slices.shape[0]
        device = input_slices.device
        
        # ======== Encode + Reorder ========
        
        # Encode slices into tokens
        slice_tokens = self.slice_encoder.encode_sequence(input_slices)  # (B, T_in, D)
        
        # Reordering transformer (no positional encoding)
        reorder_out = self.reorder_transformer(
            slice_tokens, key_padding_mask=padding_mask
        )  # (B, T_in, D)
        
        # Predict position for each token
        position_logits = self.position_head(reorder_out)  # (B, T_in, max_slices)
        
        # Mask invalid positions
        if num_slices is not None:
            for i in range(b):
                n = num_slices[i].item()
                position_logits[i, :, n:] = float('-inf')
        
        # Predict total number of slices (to detect missing ones)
        # Global pool over valid tokens
        pooled = torch.zeros(b, self.embed_dim, device=device)
        for i in range(b):
            if padding_mask is not None:
                valid = ~padding_mask[i]
                pooled[i] = reorder_out[i, valid].mean(dim=0)
            else:
                pooled[i] = reorder_out[i].mean(dim=0)
        predicted_total = self.total_slices_head(pooled).squeeze(-1)  # (B,)
        
        # ======== Missing Slice Reconstruction ========
        # Use GT positions during training for teacher forcing
        
        if gt_positions is None or present_mask is None:
            return position_logits, predicted_total, [], []
        
        max_n = num_slices.max().item()
        full_pos_enc = self.pos_encoding(max_n)  # (1, max_n, D)
        
        # Add positional encoding using GT positions (teacher forcing)
        positioned_tokens = slice_tokens.clone()
        for i in range(b):
            valid = gt_positions[i] >= 0
            positions = gt_positions[i, valid]
            positioned_tokens[i, valid] = positioned_tokens[i, valid] + full_pos_enc[0, positions]
        
        # Re-encode with positional information
        reenc_out = self.reconstruction_encoder(
            positioned_tokens, key_padding_mask=padding_mask
        )
        
        # Reconstruct missing slices
        all_predicted = []
        all_missing_pos = []
        
        for i in range(b):
            n = num_slices[i].item()
            mask = present_mask[i, :n]
            missing_pos = torch.where(mask == 0)[0]
            num_missing = len(missing_pos)
            
            if num_missing == 0:
                all_predicted.append(
                    torch.zeros(0, 1, self.image_height, self.image_width, device=device)
                )
                all_missing_pos.append(missing_pos)
                continue
            
            # Mask tokens with positional encoding
            mask_tokens = self.mask_token.expand(1, num_missing, -1).clone()
            mask_tokens = mask_tokens + full_pos_enc[0, missing_pos].unsqueeze(0)
            
            # Cross-attend to encoder output
            enc_i = reenc_out[i:i+1]
            pad_i = padding_mask[i:i+1] if padding_mask is not None else None
            
            decoded = self.reconstruction_decoder(
                mask_tokens, enc_i, memory_key_padding_mask=pad_i
            )
            
            predicted_imgs = self.slice_decoder(decoded).squeeze(0)
            all_predicted.append(predicted_imgs)
            all_missing_pos.append(missing_pos)
        
        return position_logits, predicted_total, all_predicted, all_missing_pos
    
    def predict(self, input_slices, estimated_total=None, padding_mask=None):
        """
        Full inference pipeline.
        
        Args:
            input_slices:    (B, T_in, 1, H, W) - shuffled, incomplete
            estimated_total: (B,) - if known, total slices; otherwise predicted
            padding_mask:    (B, T_in)
        Returns:
            full_sequence: (B, T_out, 1, H, W) - reordered + gap-filled sequence
        """
        self.eval()
        b = input_slices.shape[0]
        device = input_slices.device
        
        with torch.no_grad():
            # Encode
            slice_tokens = self.slice_encoder.encode_sequence(input_slices)
            
            # Phase 1: Reorder
            reorder_out = self.reorder_transformer(slice_tokens, key_padding_mask=padding_mask)
            
            # Predict total slices
            pooled = torch.zeros(b, self.embed_dim, device=device)
            for i in range(b):
                if padding_mask is not None:
                    valid = ~padding_mask[i]
                    pooled[i] = reorder_out[i, valid].mean(dim=0)
                else:
                    pooled[i] = reorder_out[i].mean(dim=0)
            
            if estimated_total is None:
                estimated_total = self.total_slices_head(pooled).squeeze(-1).round().long()
            
            # Predict positions
            position_logits = self.position_head(reorder_out)
            for i in range(b):
                n = estimated_total[i].item()
                position_logits[i, :, n:] = float('-inf')
            
            # Greedy assign positions
            predicted_positions = self._greedy_assign(position_logits, padding_mask, estimated_total)
            
            # Phase 2: Reconstruct missing slices
            max_n = estimated_total.max().item()
            full_pos_enc = self.pos_encoding(max_n)
            
            # Add predicted positional encoding
            positioned_tokens = slice_tokens.clone()
            for i in range(b):
                n_in = (~padding_mask[i]).sum().item() if padding_mask is not None else input_slices.shape[1]
                for j in range(n_in):
                    pos = predicted_positions[i, j].item()
                    if 0 <= pos < max_n:
                        positioned_tokens[i, j] = positioned_tokens[i, j] + full_pos_enc[0, pos]
            
            reenc_out = self.reconstruction_encoder(positioned_tokens, key_padding_mask=padding_mask)
            
            # Build full sequence
            full_sequence = torch.zeros(b, max_n, 1, self.image_height, self.image_width,
                                         device=device)
            
            for i in range(b):
                n = estimated_total[i].item()
                n_in = (~padding_mask[i]).sum().item() if padding_mask is not None else input_slices.shape[1]
                
                # Place visible slices
                used_positions = set()
                for j in range(n_in):
                    pos = predicted_positions[i, j].item()
                    if 0 <= pos < n:
                        full_sequence[i, pos] = input_slices[i, j]
                        used_positions.add(pos)
                
                # Find missing positions
                missing_pos = torch.tensor(
                    [p for p in range(n) if p not in used_positions],
                    device=device, dtype=torch.long
                )
                
                if len(missing_pos) > 0:
                    mask_tokens = self.mask_token.expand(1, len(missing_pos), -1).clone()
                    mask_tokens = mask_tokens + full_pos_enc[0, missing_pos].unsqueeze(0)
                    
                    enc_i = reenc_out[i:i+1]
                    pad_i = padding_mask[i:i+1] if padding_mask is not None else None
                    
                    decoded = self.reconstruction_decoder(
                        mask_tokens, enc_i, memory_key_padding_mask=pad_i
                    )
                    predicted_imgs = self.slice_decoder(decoded).squeeze(0)
                    full_sequence[i, missing_pos] = predicted_imgs
            
            return full_sequence, predicted_positions, estimated_total
    
    def _greedy_assign(self, logits, padding_mask=None, num_slices=None):
        """Greedy 1-to-1 position assignment."""
        b, t, max_pos = logits.shape
        predicted = torch.full((b, t), -1, dtype=torch.long, device=logits.device)
        
        for i in range(b):
            n_in = (~padding_mask[i]).sum().item() if padding_mask is not None else t
            n_total = num_slices[i].item() if num_slices is not None else max_pos
            n = min(n_in, n_total)
            
            probs = logits[i, :n_in, :n_total].softmax(dim=-1)
            
            used_positions = set()
            used_slices = set()
            
            flat_probs = probs.reshape(-1)
            sorted_indices = flat_probs.argsort(descending=True)
            
            for flat_idx in sorted_indices:
                s = flat_idx.item() // n_total
                p = flat_idx.item() % n_total
                if s not in used_slices and p not in used_positions:
                    predicted[i, s] = p
                    used_slices.add(s)
                    used_positions.add(p)
                if len(used_slices) == n_in:
                    break
        
        return predicted


class CombinedLoss(nn.Module):
    """
    Combined loss for joint reordering + missing slice prediction.
    
    Components:
      1. Position classification loss (CE)
      2. Total slice count regression loss (MSE)
      3. Missing slice reconstruction loss (MSE + L1)
    """
    def __init__(self, position_weight=1.0, count_weight=0.1,
                 recon_mse_weight=1.0, recon_l1_weight=0.5):
        super().__init__()
        self.position_weight = position_weight
        self.count_weight = count_weight
        self.recon_mse_weight = recon_mse_weight
        self.recon_l1_weight = recon_l1_weight
        
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=-1)
    
    def forward(self, position_logits, gt_positions, predicted_total, gt_total,
                predicted_slices_list, gt_missing_slices, missing_positions_gt,
                padding_mask=None):
        """Compute combined loss."""
        b, t, num_classes = position_logits.shape
        device = position_logits.device
        
        # 1. Position loss
        logits_flat = position_logits.reshape(-1, num_classes)
        targets_flat = gt_positions.reshape(-1)
        if padding_mask is not None:
            valid = ~padding_mask.reshape(-1)
            logits_flat = logits_flat[valid]
            targets_flat = targets_flat[valid]
        position_loss = self.ce_loss(logits_flat, targets_flat)
        
        # 2. Count loss
        count_loss = F.mse_loss(predicted_total.float(), gt_total.float())
        
        # 3. Reconstruction loss
        recon_loss = torch.tensor(0.0, device=device)
        count = 0
        for i, pred in enumerate(predicted_slices_list):
            if pred.shape[0] == 0:
                continue
            gt_valid = missing_positions_gt[i]
            gt_valid = gt_valid[gt_valid >= 0]
            gt_slices = gt_missing_slices[i, :len(gt_valid)]
            n = min(pred.shape[0], gt_slices.shape[0])
            if n == 0:
                continue
            p, g = pred[:n], gt_slices[:n]
            recon_loss += self.recon_mse_weight * F.mse_loss(p, g)
            recon_loss += self.recon_l1_weight * F.l1_loss(p, g)
            count += 1
        if count > 0:
            recon_loss = recon_loss / count
        
        total = (self.position_weight * position_loss +
                 self.count_weight * count_loss +
                 recon_loss)
        
        return total, {
            'position_loss': position_loss.item(),
            'count_loss': count_loss.item(),
            'reconstruction_loss': recon_loss.item(),
            'total_loss': total.item()
        }
