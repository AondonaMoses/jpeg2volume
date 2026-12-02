"""
Subtask B: Missing Slice Prediction Model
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


class SliceDecoder(nn.Module):
    """
    Decode a token embedding back into a 2D slice image.
    
    Token (embed_dim,) -> Unflatten to small feature map -> ConvTranspose upsampling -> (1, H, W)
    """
    def __init__(self, embed_dim, image_height, image_width, base_channels=64):
        super().__init__()
        
        self.image_height = image_height
        self.image_width = image_width
        
        # Start from a small spatial size and upsample
        self.init_h = image_height // 8
        self.init_w = image_width // 8
        self.init_channels = base_channels * 4
        
        self.token_to_feature = nn.Sequential(
            nn.Linear(embed_dim, self.init_channels * self.init_h * self.init_w),
            nn.GELU()
        )
        
        self.decoder = nn.Sequential(
            # (base_channels*4, H/8, W/8) -> (base_channels*2, H/4, W/4)
            nn.ConvTranspose2d(self.init_channels, base_channels * 2, 4, 2, 1),
            nn.BatchNorm2d(base_channels * 2),
            nn.GELU(),
            # (base_channels*2, H/4, W/4) -> (base_channels, H/2, W/2)
            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, 2, 1),
            nn.BatchNorm2d(base_channels),
            nn.GELU(),
            # (base_channels, H/2, W/2) -> (1, H, W)
            nn.ConvTranspose2d(base_channels, 1, 4, 2, 1),
            nn.Sigmoid()  # Output in [0, 1]
        )
    
    def forward(self, tokens):
        """
        Args:
            tokens: (B, D) or (B, N, D)
        Returns:
            slices: (B, 1, H, W) or (B, N, 1, H, W)
        """
        has_seq = tokens.dim() == 3
        if has_seq:
            b, n, d = tokens.shape
            tokens = tokens.reshape(b * n, d)
        
        x = self.token_to_feature(tokens)
        x = x.view(-1, self.init_channels, self.init_h, self.init_w)
        x = self.decoder(x)
        
        # Ensure exact output size
        if x.shape[-2] != self.image_height or x.shape[-1] != self.image_width:
            x = F.interpolate(x, size=(self.image_height, self.image_width),
                              mode='bilinear', align_corners=False)
        
        if has_seq:
            x = x.view(b, n, 1, self.image_height, self.image_width)
        
        return x


class MissingSlicePredictionModel(nn.Module):
    def __init__(self, image_height, image_width, patch_height, patch_width,
                 embed_dim=256, slice_encoder_depth=2, slice_encoder_heads=4,
                 encoder_depth=4, encoder_heads=8,
                 decoder_depth=4, decoder_heads=8,
                 max_slices=256, dropout=0.1):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.max_slices = max_slices
        self.image_height = image_height
        self.image_width = image_width
        
        # Slice encoder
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
        
        # Positional encoding (slices are ordered, so we can use positions)
        self.pos_encoding = LearnedPositionalEncoding(embed_dim, max_slices)
        
        # Learnable [MASK] token
        self.mask_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        
        # Encoder: processes visible tokens
        self.encoder = TransformerEncoder(
            dim=embed_dim,
            depth=encoder_depth,
            heads=encoder_heads,
            dim_head=embed_dim // encoder_heads,
            mlp_dim=embed_dim * 4,
            dropout=dropout
        )
        
        # Decoder: processes mask tokens with cross-attention to encoder
        self.decoder = TransformerDecoder(
            dim=embed_dim,
            depth=decoder_depth,
            heads=decoder_heads,
            dim_head=embed_dim // decoder_heads,
            mlp_dim=embed_dim * 4,
            dropout=dropout
        )
        
        # Slice decoder: token -> image
        self.slice_decoder = SliceDecoder(
            embed_dim=embed_dim,
            image_height=image_height,
            image_width=image_width
        )
    
    def forward(self, input_slices, gt_positions, present_mask, 
                num_slices, padding_mask=None):
        """
        Args:
            input_slices:   (B, T_in, 1, H, W) - visible ordered slices
            gt_positions:   (B, T_in) - position index of each visible slice
            present_mask:   (B, T_full) - 1 for present, 0 for missing
            num_slices:     (B,) - total number of slices
            padding_mask:   (B, T_in) - True for padded positions
        Returns:
            predicted_slices: (B, T_miss, 1, H, W) - reconstructed missing slices
            missing_positions: list of tensors with missing position indices
        """
        b = input_slices.shape[0]
        device = input_slices.device
        
        # 1. Encode visible slices into tokens
        visible_tokens = self.slice_encoder.encode_sequence(input_slices)  # (B, T_in, D)
        
        # 2. Add positional encoding based on known positions
        max_n = num_slices.max().item()
        full_pos_enc = self.pos_encoding(max_n)  # (1, max_n, D)
        
        # Add position-specific encoding to each visible token
        for i in range(b):
            positions = gt_positions[i]
            valid = positions >= 0
            visible_tokens[i, valid] = visible_tokens[i, valid] + full_pos_enc[0, positions[valid]]
        
        # 3. Encode visible tokens
        encoder_out = self.encoder(visible_tokens, key_padding_mask=padding_mask)  # (B, T_in, D)
        
        # 4. Build decoder input: mask tokens at missing positions
        # Find missing positions for each sample
        all_predicted = []
        all_missing_pos = []
        
        for i in range(b):
            n = num_slices[i].item()
            mask = present_mask[i, :n]
            missing_pos = torch.where(mask == 0)[0]  # positions that are missing
            num_missing = len(missing_pos)
            
            if num_missing == 0:
                all_predicted.append(torch.zeros(0, 1, self.image_height, self.image_width,
                                                  device=device))
                all_missing_pos.append(missing_pos)
                continue
            
            # Create mask tokens with positional encoding
            mask_tokens = self.mask_token.expand(1, num_missing, -1).clone()
            mask_tokens = mask_tokens + full_pos_enc[0, missing_pos].unsqueeze(0)
            
            # Decoder: mask tokens attend to encoder output
            enc_out_i = encoder_out[i:i+1]
            pad_mask_i = padding_mask[i:i+1] if padding_mask is not None else None
            
            decoded = self.decoder(
                mask_tokens,
                enc_out_i,
                memory_key_padding_mask=pad_mask_i
            )  # (1, num_missing, D)
            
            # Decode tokens to images
            predicted_imgs = self.slice_decoder(decoded)  # (1, num_missing, 1, H, W)
            all_predicted.append(predicted_imgs.squeeze(0))
            all_missing_pos.append(missing_pos)
        
        return all_predicted, all_missing_pos
    
    def reconstruct_full_sequence(self, input_slices, gt_positions, present_mask, num_slices,
                                   padding_mask=None):
        """
        Inference: reconstruct the full ordered sequence with missing slices filled in.
        
        Returns:
            full_sequence: (B, T_full, 1, H, W) - complete reconstructed sequence
        """
        self.eval()
        b = input_slices.shape[0]
        device = input_slices.device
        max_n = num_slices.max().item()
        
        with torch.no_grad():
            predicted_slices, missing_positions = self.forward(
                input_slices, gt_positions, present_mask, num_slices, padding_mask
            )
            
            # Assemble full sequence
            full_sequence = torch.zeros(b, max_n, 1, self.image_height, self.image_width,
                                        device=device)
            
            for i in range(b):
                n = num_slices[i].item()
                # Place visible slices
                valid = gt_positions[i] >= 0
                positions = gt_positions[i, valid]
                full_sequence[i, positions] = input_slices[i, valid]
                
                # Place predicted missing slices
                if len(missing_positions[i]) > 0:
                    full_sequence[i, missing_positions[i]] = predicted_slices[i]
        
        return full_sequence


class MissingSliceLoss(nn.Module):
    """
    Loss for missing slice prediction.
    
    Combines:
      1. MSE loss on reconstructed slices
      2. L1 loss for sharpness
      3. SSIM-based loss (optional)
    """
    def __init__(self, mse_weight=1.0, l1_weight=0.5):
        super().__init__()
        self.mse_weight = mse_weight
        self.l1_weight = l1_weight
    
    def forward(self, predicted_slices_list, gt_missing_slices, missing_positions_pred,
                missing_positions_gt):
        """
        Args:
            predicted_slices_list: list of (T_miss_i, 1, H, W) tensors
            gt_missing_slices:     (B, T_miss_max, 1, H, W)
            missing_positions_pred: list of position tensors from model
            missing_positions_gt:   (B, T_miss_max) from dataset
        """
        total_mse = 0.0
        total_l1 = 0.0
        count = 0
        
        for i, pred in enumerate(predicted_slices_list):
            if pred.shape[0] == 0:
                continue
            
            # Match predicted slices to GT by position
            n_miss = pred.shape[0]
            gt_valid = missing_positions_gt[i]
            gt_valid = gt_valid[gt_valid >= 0]
            gt_slices = gt_missing_slices[i, :len(gt_valid)]
            
            # Ensure shapes match
            n = min(pred.shape[0], gt_slices.shape[0])
            if n == 0:
                continue
            
            p = pred[:n]
            g = gt_slices[:n]
            
            total_mse += F.mse_loss(p, g)
            total_l1 += F.l1_loss(p, g)
            count += 1
        
        if count == 0:
            device = predicted_slices_list[0].device if len(predicted_slices_list) > 0 \
                else torch.device('cpu')
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        loss = (self.mse_weight * total_mse + self.l1_weight * total_l1) / count
        return loss
