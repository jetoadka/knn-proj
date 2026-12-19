import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class VGGLoss(nn.Module):
    def __init__(self, crop_size=None, num_crops=4, layer_weights=(1.0, 1.0, 3.0, 5.0, 5.0)):
        super().__init__()
        # Load pre-trained VGG-16 network
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        # Slice the network into blocks to capture texture/style at different depth levels
        self.slices = nn.ModuleList([
            nn.Sequential(*[vgg[x] for x in range(0, 4)]),    # relu1_2
            nn.Sequential(*[vgg[x] for x in range(4, 9)]),    # relu2_2
            nn.Sequential(*[vgg[x] for x in range(9, 16)]),   # relu3_3
            nn.Sequential(*[vgg[x] for x in range(16, 23)]),  # relu4_3
            nn.Sequential(*[vgg[x] for x in range(23, 30)]),  # relu5_3
        ])
        for param in self.parameters():
            param.requires_grad = False

        self.crop_size = crop_size
        self.num_crops = num_crops
        self.layer_weights = layer_weights

        # ImageNet normalization (input from generator [-1,1])
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _normalize(self, x):
        x = (x + 1.0) * 0.5  # [-1, 1] -> [0, 1]
        return (x - self.mean) / self.std

    def _random_crops(self, x, crop_size):
        _, _, H, W = x.shape
        if H <= crop_size or W <= crop_size:
            return x
        crops = []
        for _ in range(self.num_crops):
            top = torch.randint(0, H - crop_size + 1, (1,), device=x.device).item()
            left = torch.randint(0, W - crop_size + 1, (1,), device=x.device).item()
            crops.append(x[:, :, top:top + crop_size, left:left + crop_size])
        return torch.cat(crops, dim=0)

    @staticmethod
    def _calc_mean_std(feat, eps=1e-5):
        B, C = feat.shape[:2]
        feat_flat = feat.view(B, C, -1)
        mean = feat_flat.mean(dim=2)
        std = (feat_flat.var(dim=2, unbiased=False) + eps).sqrt()
        return mean, std

    def forward(self, fake, target):
        # Whole image: global statistics only
        if self.crop_size is None:
            fake_crops, target_crops = self._normalize(fake), self._normalize(target)
        else:
            crop_size = min(self.crop_size, fake.shape[2], fake.shape[3], target.shape[2], target.shape[3])
            fake_crops = self._normalize(self._random_crops(fake, crop_size))
            target_crops = self._normalize(self._random_crops(target, crop_size))

        # AdaIN style loss (mean + std) with weights for deeper layers
        total_loss = 0.0
        x, y = fake_crops, target_crops
        for slice_net, w in zip(self.slices, self.layer_weights):
            x = slice_net(x)
            with torch.no_grad():
                y = slice_net(y)
            mean_x, std_x = self._calc_mean_std(x)
            mean_y, std_y = self._calc_mean_std(y)
            total_loss = total_loss + w * (F.mse_loss(mean_x, mean_y) + F.mse_loss(std_x, std_y))

        # Normalization 
        return total_loss / sum(self.layer_weights)