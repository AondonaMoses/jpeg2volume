import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)
        dots = torch.einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
        attn = dots.softmax(dim=-1)
        out = torch.einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, dim_head, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ProgressiveDecoder(nn.Module):
    """
    Convolutional decoder that progressively upsamples patch tokens
    back to full-resolution 3D volume with spatial awareness.
    """
    def __init__(self, embed_dim, image_size, patch_size, num_frames, h_patches, w_patches):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.h_patches = h_patches
        self.w_patches = w_patches

        d_out, h_out, w_out = image_size
        p_d, p_h, p_w = patch_size

        self.token_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, p_h * p_w)
        )

        self.refine = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(32, 1, kernel_size=3, padding=1)
        )

    def forward(self, x, t):
        """
        Args:
            x: (B, T*hp*wp, embed_dim) transformer output tokens
            t: number of temporal frames
        Returns:
            (B, 1, D, H, W) reconstructed volume
        """
        b = x.shape[0]
        p_h, p_w = self.patch_size[1], self.patch_size[2]

        x = self.token_proj(x)

        x = rearrange(x, 'b (t hp wp) (ph pw) -> b t (hp ph) (wp pw)',
                       t=t, hp=self.h_patches, wp=self.w_patches, ph=p_h, pw=p_w)

        x = rearrange(x, 'b t h w -> b 1 t h w')

        x = self.refine(x)

        if x.shape[2:] != tuple(self.image_size):
            x = F.interpolate(x, size=self.image_size, mode='trilinear', align_corners=False)

        return x


class ViViT(nn.Module):
    def __init__(self, image_size, patch_size, num_frames, depth=4, heads=8,
                 dim_head=64, dropout=0., emb_dropout=0.):
        super().__init__()

        h_patches = image_size[1] // patch_size[1]
        w_patches = image_size[2] // patch_size[2]
        num_patches = h_patches * w_patches
        patch_dim = patch_size[1] * patch_size[2]

        embed_dim = 256
        mlp_dim = embed_dim * 4

        self.patch_size = patch_size
        self.num_frames = num_frames
        self.image_size = image_size
        self.h_patches = h_patches
        self.w_patches = w_patches

        self.patch_embed = nn.Linear(patch_dim, embed_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames * num_patches, embed_dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = nn.Sequential(*[
            TransformerBlock(embed_dim, heads, dim_head, mlp_dim, dropout)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        self.decoder = ProgressiveDecoder(
            embed_dim=embed_dim,
            image_size=image_size,
            patch_size=patch_size,
            num_frames=num_frames,
            h_patches=h_patches,
            w_patches=w_patches
        )

    def forward(self, x):
        b, t, c, h, w = x.shape
        p1, p2 = self.patch_size[1], self.patch_size[2]

        x = rearrange(x, 'b t c (h p1) (w p2) -> b (t h w) (p1 p2 c)',
                       p1=p1, p2=p2)

        x = self.patch_embed(x)
        x = x + self.pos_embedding
        x = self.dropout(x)

        x = self.transformer(x)
        x = self.norm(x)

        x = self.decoder(x, t)

        return x


class ReconstructionLoss(nn.Module):
    """
    Combined loss for sharper 3D volume reconstruction.
    L_total = mse_weight * MSE + l1_weight * L1 + ssim_weight * (1 - SSIM)
    """
    def __init__(self, mse_weight=1.0, l1_weight=0.5, ssim_weight=0.5):
        super().__init__()
        self.mse_weight = mse_weight
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight

    def _ssim_3d(self, pred, target, window_size=7):
        """Compute SSIM over 3D volume using slice-wise 2D SSIM."""
        b, c, d, h, w = pred.shape
        pred_slices = rearrange(pred, 'b c d h w -> (b d) c h w')
        target_slices = rearrange(target, 'b c d h w -> (b d) c h w')

        mu_pred = F.avg_pool2d(pred_slices, window_size, stride=1,
                               padding=window_size // 2)
        mu_target = F.avg_pool2d(target_slices, window_size, stride=1,
                                 padding=window_size // 2)

        mu_pred_sq = mu_pred ** 2
        mu_target_sq = mu_target ** 2
        mu_cross = mu_pred * mu_target

        sigma_pred = F.avg_pool2d(pred_slices ** 2, window_size, stride=1,
                                  padding=window_size // 2) - mu_pred_sq
        sigma_target = F.avg_pool2d(target_slices ** 2, window_size, stride=1,
                                    padding=window_size // 2) - mu_target_sq
        sigma_cross = F.avg_pool2d(pred_slices * target_slices, window_size, stride=1,
                                   padding=window_size // 2) - mu_cross

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_map = ((2 * mu_cross + C1) * (2 * sigma_cross + C2)) / \
                   ((mu_pred_sq + mu_target_sq + C1) * (sigma_pred + sigma_target + C2))

        return ssim_map.mean()

    def forward(self, pred, target):
        mse = F.mse_loss(pred, target)
        l1 = F.l1_loss(pred, target)
        ssim_val = self._ssim_3d(pred, target)
        ssim_loss = 1.0 - ssim_val

        total = self.mse_weight * mse + self.l1_weight * l1 + self.ssim_weight * ssim_loss

        return total, {
            'mse': mse.item(),
            'l1': l1.item(),
            'ssim': ssim_val.item(),
            'total': total.item()
        }
