"""
Stage 3: 3D Volume Refinement Network (ESRGAN-style)
"""

import torch
import os
import torch.nn as nn
import torch.nn.functional as F


class DenseLayer3D(nn.Module):
    def __init__(self, in_channels, growth_rate=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, growth_rate, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        out = self.conv(x)
        return torch.cat([x, out], dim=1)


class ResidualDenseBlock3D(nn.Module):
    def __init__(self, channels=64, growth_rate=32):
        super().__init__()
        self.layer1 = DenseLayer3D(channels, growth_rate)
        self.layer2 = DenseLayer3D(channels + growth_rate, growth_rate)
        self.layer3 = DenseLayer3D(channels + 2 * growth_rate, growth_rate)
        self.layer4 = DenseLayer3D(channels + 3 * growth_rate, growth_rate)
        self.layer5 = nn.Conv3d(channels + 4 * growth_rate, channels, kernel_size=3, padding=1)
        self.beta = 0.2

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.layer5(out)
        return x + self.beta * out


class RRDB3D(nn.Module):
    def __init__(self, channels=64, growth_rate=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock3D(channels, growth_rate)
        self.rdb2 = ResidualDenseBlock3D(channels, growth_rate)
        self.rdb3 = ResidualDenseBlock3D(channels, growth_rate)
        self.beta = 0.2

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return x + self.beta * out


class RefinementGenerator(nn.Module):
    def __init__(self, in_channels=1, channels=64, num_rrdb=4, growth_rate=32):
        super().__init__()
        self.conv_first = nn.Conv3d(in_channels, channels, kernel_size=3, padding=1)
        self.trunk = nn.Sequential(
            *[RRDB3D(channels, growth_rate) for _ in range(num_rrdb)]
        )
        self.trunk_conv = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.conv_last = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(channels, in_channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        feat = self.conv_first(x)
        trunk = self.trunk_conv(self.trunk(feat))
        feat = feat + trunk
        out = self.conv_last(feat)
        return out + x


class PatchDiscriminator3D(nn.Module):
    def __init__(self, in_channels=1):
        super().__init__()

        def disc_block(in_c, out_c, stride=2, norm=True):
            layers = [nn.Conv3d(in_c, out_c, kernel_size=4, stride=stride, padding=1)]
            if norm:
                layers.append(nn.InstanceNorm3d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.model = nn.Sequential(
            disc_block(in_channels, 32, norm=False),
            disc_block(32, 64),
            disc_block(64, 128),
            disc_block(128, 256, stride=1),
            nn.Conv3d(256, 1, kernel_size=4, padding=1)
        )

    def forward(self, x):
        return self.model(x)


class PerceptualLoss3D(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        from torchvision.models import vgg16
        import os
        cache_path = os.path.expanduser(
            os.environ.get(
                "VGG16_WEIGHTS",
                "~/.cache/torch/hub/checkpoints/vgg16-397923af.pth",
            )
        )
        vgg = vgg16(weights=None)
        vgg.load_state_dict(torch.load(cache_path, map_location="cpu"))
        vgg = vgg.features.eval()

        self.blocks = nn.ModuleList([
            vgg[:4],
            vgg[4:9],
            vgg[9:16],
        ])
        for p in self.parameters():
            p.requires_grad = False

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _extract_features(self, x_2d):
        x_3ch = x_2d.repeat(1, 3, 1, 1)
        x_3ch = (x_3ch - self.mean) / self.std
        features = []
        for block in self.blocks:
            x_3ch = block(x_3ch)
            features.append(x_3ch)
        return features

    def forward(self, pred, target):
        b, c, d, h, w = pred.shape
        max_slices = int(os.environ.get("PERC_SLICES", "16"))
        if d > max_slices:
            idx = torch.randperm(d, device=pred.device)[:max_slices]
            idx, _ = torch.sort(idx)
            pred = pred[:, :, idx]
            target = target[:, :, idx]
            d = max_slices
        pred_2d = pred.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
        target_2d = target.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
        pred_feats = self._extract_features(pred_2d)
        with torch.no_grad():
            target_feats = self._extract_features(target_2d)
        loss = 0.0
        for pf, tf in zip(pred_feats, target_feats):
            loss += F.l1_loss(pf, tf)
        return loss / len(pred_feats)


class RefinementLoss(nn.Module):
    def __init__(self, l1_weight=1.0, perc_weight=0.1, adv_weight=0.005, device='cuda'):
        super().__init__()
        self.l1_weight = l1_weight
        self.perc_weight = perc_weight
        self.adv_weight = adv_weight
        self.perceptual = PerceptualLoss3D(device)

    def generator_loss(self, pred, target, disc_fake):
        l1 = F.l1_loss(pred, target)
        perc = self.perceptual(pred, target)
        adv = F.binary_cross_entropy_with_logits(
            disc_fake, torch.ones_like(disc_fake)
        )
        total = (self.l1_weight * l1 +
                 self.perc_weight * perc +
                 self.adv_weight * adv)
        return total, {
            'l1': l1.item(),
            'perceptual': perc.item(),
            'adversarial': adv.item(),
            'total': total.item()
        }

    def discriminator_loss(self, disc_real, disc_fake):
        real_loss = F.binary_cross_entropy_with_logits(
            disc_real, torch.ones_like(disc_real)
        )
        fake_loss = F.binary_cross_entropy_with_logits(
            disc_fake, torch.zeros_like(disc_fake)
        )
        return (real_loss + fake_loss) / 2
