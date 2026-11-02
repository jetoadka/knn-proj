import torch
import torch.nn as nn
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1

class IDLoss(nn.Module):
    def __init__(self, device):
        super(IDLoss, self).__init__()
        print("Initializing Identity Loss model...")
        
        self.net = InceptionResnetV1(pretrained='vggface2').eval().to(device)
        
        for param in self.net.parameters():
            param.requires_grad = False

    def forward(self, real_img, fake_img):
        real_img = F.interpolate(real_img, size=(160, 160), mode='bilinear', align_corners=False)
        fake_img = F.interpolate(fake_img, size=(160, 160), mode='bilinear', align_corners=False)

        real_feat = self.net(real_img)
        fake_feat = self.net(fake_img)

        similarity = F.cosine_similarity(real_feat, fake_feat, dim=1)
        
        loss = 1.0 - similarity.mean()
        return loss