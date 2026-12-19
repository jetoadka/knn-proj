"""
FAN fine-tuned for historical/newspaper faces + LandmarkLoss for CUT.

Principle (self-distillation):
  teacher = original FAN (frozen), sees the CLEAN face (real_A) -> heatmaps = pseudo-annotations
  student = copy of FAN, sees one of:
              - the clean face (so it does not forget modern photos)
              - a synthetically degraded face (halftone / noise / contrast / paper)
              - fake_B produced by the generator (ground truth = keypoints of real_A)
  loss    = MSE(student(input), teacher(clean)), weighted by the teacher's confidence

Optional domain B (real newspaper faces, no annotations):
  pseudo-labels come from --pl_ckpt (round 2+) or from the original FAN (round 1),
  and only keypoints with high confidence contribute to the loss.

Usage:
  # Round 1
  python landmark_finetune.py train --a_dir data/trainA --fake_dir data/fakeB_dump \
         --out fan_r1.pth --epochs 10 --p_clean 0.3

  # Round 2: add real newspaper faces, pseudo-labelled by the round-1 student
  python landmark_finetune.py train --a_dir data/trainA --fake_dir data/fakeB_dump2 \
         --b_dir data/trainB --pl_ckpt fan_r1.pth --init_ckpt fan_r1.pth \
         --out fan_r2.pth --epochs 10

  # Evaluate against the original FAN
  python landmark_finetune.py eval --a_dir data/valA --fake_dir data/valFake --ckpt fan_r2.pth

fake_dir is optional; files must share the same name (stem) as those in a_dir.
Generate them with your test script (real_A + a random reference from domain B).
"""
import argparse
import copy
import math
import os
import random

import face_alignment
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

SIZE = 256  # FAN input resolution
PAD = 32    # reflect padding for 112x112 crops


def prep_fan_tensor(x, pad=PAD):
    """x: (B, 3, H, W) in [0, 1] -> reflect-padded and resized to (B, 3, 256, 256)."""
    _, _, H, W = x.shape
    p = min(int(round(pad * min(H, W) / 112.0)), min(H, W) - 1)
    if p > 0:
        x = F.pad(x, (p, p, p, p), mode='reflect')
    return F.interpolate(x, size=(SIZE, SIZE), mode='bilinear', align_corners=False)

def soft_argmax(h, beta=50.0):
    """Heatmaps (B,K,H,W) -> normalized coordinates (B,K,2) in [0,1]."""
    B, K, H, W = h.shape
    p = F.softmax(h.view(B, K, -1) * beta, dim=-1).view(B, K, H, W)
    xs = torch.linspace(0, 1, W, device=h.device)
    ys = torch.linspace(0, 1, H, device=h.device)
    return torch.stack([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1)


# ----------------------------------------------------------------- FAN loader
def load_fan(device, ckpt=None):
    """Load the pretrained FAN; optionally override with fine-tuned weights."""
    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,
                                      device=str(device), flip_input=False)
    net = getattr(fa.face_alignment_net, '_orig_mod', fa.face_alignment_net).to(device)
    if ckpt:
        net.load_state_dict(torch.load(ckpt, map_location=device))
    return net


def freeze_bn(net):
    """Train mode for weights, but keep BatchNorm statistics fixed (small batches)."""
    net.train()
    for m in net.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def freeze(net):
    """Freeze all parameters and switch to eval mode."""
    net.eval()
    for p in net.parameters():
        p.requires_grad = False
    return net


def infinite(loader):
    """Endless iterator over a DataLoader (reshuffles every pass, no caching)."""
    while True:
        for batch in loader:
            yield batch


# ------------------------------------------------------------- augmentation
def halftone(gray, freq, angle):
    """Halftone screen. gray: B,1,H,W in [0,1]; freq in cycles/px; angle in radians."""
    B, _, H, W = gray.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=gray.device),
                            torch.arange(W, device=gray.device), indexing='ij')
    xs, ys = xs.float(), ys.float()
    u = xs * math.cos(angle) + ys * math.sin(angle)
    v = -xs * math.sin(angle) + ys * math.cos(angle)
    screen = (torch.cos(2 * math.pi * freq * u) + torch.cos(2 * math.pi * freq * v)) / 4 + 0.5
    return torch.sigmoid((gray - screen[None, None]) * 12.0)


@torch.no_grad()
def augment_news(x):
    """Make a clean batch look like newspaper print. x: B,3,H,W in [0,1].
    No geometric transforms, so the heatmaps stay aligned with the clean image."""
    B = x.size(0)
    dev = x.device
    out = []
    for i in range(B):
        xi = x[i:i + 1]
        g = xi.mean(1, keepdim=True)  # grayscale
        # random contrast / brightness / gamma
        g = ((g - 0.5) * random.uniform(0.5, 1.8) + 0.5 + random.uniform(-0.15, 0.15)).clamp(0, 1)
        g = g ** random.uniform(0.6, 1.6)
        mode = random.random()
        if mode < 0.5:      # halftone (printed photographs)
            g = halftone(g, freq=random.uniform(0.12, 0.3), angle=random.uniform(0, math.pi / 2))
        elif mode < 0.7:    # hard threshold (woodcut / line-art look)
            g = torch.sigmoid((g - random.uniform(0.35, 0.65)) * 20.0)
        # slight blur (printing / scanning)
        k = random.choice([1, 3, 3, 5])
        if k > 1:
            g = TF.gaussian_blur(g, [k, k], [random.uniform(0.5, 1.5)] * 2)
        # paper and ink colors
        paper = torch.tensor([random.uniform(0.75, 0.9), random.uniform(0.7, 0.85),
                              random.uniform(0.5, 0.7)], device=dev).view(1, 3, 1, 1)
        ink = torch.tensor([random.uniform(0.05, 0.2)] * 3, device=dev).view(1, 3, 1, 1)
        if random.random() < 0.3:  # sometimes purely grayscale paper
            paper = paper.mean(1, keepdim=True).expand(1, 3, 1, 1)
        y = ink + (paper - ink) * g
        # pixel noise
        y = y + torch.randn_like(y) * random.uniform(0.0, 0.08)
        # low-frequency blotchy ink variation
        blot = torch.randn(1, 1, y.size(2) // 16 + 1, y.size(3) // 16 + 1, device=dev)
        blot = blot.repeat_interleave(16, 2).repeat_interleave(16, 3)[:, :, :y.size(2), :y.size(3)]
        y = y * (1 + 0.1 * blot)
        out.append(y.clamp(0, 1))
    return torch.cat(out, 0)


# ------------------------------------------------------------------ dataset
class FaceDS(Dataset):
    """Returns (clean, input, is_fake). If a matching fake_B exists, it is used as the
    input with probability p_fake; the clean image is always the label source."""

    def __init__(self, a_dir, fake_dir=None, p_fake=0.5):
        exts = ('.png', '.jpg', '.jpeg')
        self.paths = sorted(os.path.join(a_dir, f) for f in os.listdir(a_dir) if f.lower().endswith(exts))
        self.fake_dir, self.p_fake = fake_dir, p_fake

    def __len__(self):
        return len(self.paths)

    def _load(self, p):
        im = Image.open(p).convert('RGB')
        if im.size != (112, 112):
            im = im.resize((112, 112), Image.BICUBIC)
        return TF.to_tensor(im)

    def __getitem__(self, i):
        p = self.paths[i]
        clean = self._load(p)
        inp, is_fake = clean, False
        if self.fake_dir:
            stem = os.path.splitext(os.path.basename(p))[0]
            for ext in ('.png', '.jpg', '.jpeg'):
                fp = os.path.join(self.fake_dir, stem + ext)
                if os.path.exists(fp) and random.random() < self.p_fake:
                    inp, is_fake = self._load(fp), True
                    break
        return clean, inp, torch.tensor(is_fake)


# ------------------------------------------------------------------- loss
def heatmap_distill_loss(student_out, teacher_out, thr=0.3):
    """MSE between heatmaps over all hourglass stacks.
    Only keypoints the teacher is confident about (peak > thr) are used.
    student_out / teacher_out: lists of (B,68,64,64) tensors."""
    conf = teacher_out[-1].amax(dim=(2, 3))  # B,68
    w = (conf > thr).float()
    loss = 0.0
    for s, t in zip(student_out, teacher_out):
        per_kp = ((s - t) ** 2).mean(dim=(2, 3))  # B,68
        loss = loss + (per_kp * w).sum() / w.sum().clamp(min=1)
    return loss / len(student_out)


# ------------------------------------------------------------------ train
def train(args):
    dev = torch.device('cuda')

    # teacher: original FAN, always frozen
    teacher = freeze(load_fan(dev))

    # pseudo-label source for domain B: previous-round student, or the teacher in round 1
    pl_net = freeze(load_fan(dev, args.pl_ckpt)) if args.pl_ckpt else teacher

    # student: starts from the original FAN, or from a previous round
    student = load_fan(dev, args.init_ckpt) if args.init_ckpt else copy.deepcopy(teacher)
    for p in student.parameters():
        p.requires_grad = True
    freeze_bn(student)

    dl = DataLoader(FaceDS(args.a_dir, args.fake_dir), batch_size=args.bs, shuffle=True,
                    num_workers=4, drop_last=True)

    # optional loader of real newspaper faces (no annotations)
    b_iter = None
    if args.b_dir:
        b_loader = DataLoader(FaceDS(args.b_dir), batch_size=args.bs, shuffle=True,
                              num_workers=4, drop_last=True)
        b_iter = infinite(b_loader)

    opt = torch.optim.Adam(student.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * len(dl))

    for ep in range(args.epochs):
        for it, (clean, inp, is_fake) in enumerate(dl):
            clean, inp, is_fake = clean.to(dev), inp.to(dev), is_fake.to(dev)
            with torch.no_grad():
                t_out = teacher(prep_fan_tensor(clean))
                aug = augment_news(inp)
                keep = (is_fake | (torch.rand(inp.size(0), device=dev) < args.p_clean)).view(-1, 1, 1, 1)
                light = (inp + torch.randn_like(inp) * 0.02).clamp(0, 1)
                inp = prep_fan_tensor(torch.where(keep, light, aug))

            loss = heatmap_distill_loss(student(inp), t_out, thr=args.thr_a)

            if b_iter is not None:
                b = next(b_iter)[0].to(dev)
                with torch.no_grad():
                    t_b = pl_net(prep_fan_tensor(b))
                b_in = prep_fan_tensor((b + torch.randn_like(b) * 0.02).clamp(0, 1))
                loss = loss + args.w_b * heatmap_distill_loss(student(b_in), t_b, thr=args.thr_b)

            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if it % 50 == 0:
                print(f'ep {ep} it {it}/{len(dl)} loss {loss.item():.5f}')
        torch.save(student.state_dict(), args.out)  # checkpoint every epoch
    print('saved', args.out)


# ------------------------------------------------------------------- eval
def peak_xy(h):
    """Heatmap peak positions. h: B,68,64,64 -> B,68,2 (in heatmap pixels)."""
    B, K, H, W = h.shape
    idx = h.view(B, K, -1).argmax(-1)
    return torch.stack([idx % W, idx // W], -1).float()


@torch.no_grad()
def evaluate(args):
    """Keypoint error (heatmap px, 64x64) against the teacher's keypoints on the clean face.
    Compares the original FAN and the fine-tuned FAN on clean, augmented and fake_B inputs."""
    dev = torch.device('cuda')
    orig = freeze(load_fan(dev))
    tuned = freeze(load_fan(dev, args.ckpt))
    dl = DataLoader(FaceDS(args.a_dir, args.fake_dir, p_fake=1.0), batch_size=8, num_workers=2)
    res = {'tuned_clean': [], 'orig_aug': [], 'tuned_aug': [], 'orig_fake': [], 'tuned_fake': []}

    def err(net, x, tp, w):
        e = (peak_xy(net(x)[-1]) - tp).norm(dim=-1)
        return ((e * w).sum() / w.sum().clamp(min=1)).item()

    for clean, inp, is_fake in dl:
        clean, inp, is_fake = clean.to(dev), inp.to(dev), is_fake.to(dev)
        clean_fan = prep_fan_tensor(clean)
        t = orig(clean_fan)[-1]
        w = (t.amax(dim=(2, 3)) > 0.3).float()  # only confident keypoints
        tp = peak_xy(t)

        res['tuned_clean'].append(err(tuned, clean_fan, tp, w))

        aug_fan = prep_fan_tensor(augment_news(clean))
        res['orig_aug'].append(err(orig, aug_fan, tp, w))
        res['tuned_aug'].append(err(tuned, aug_fan, tp, w))

        if is_fake.any():
            inp_fan = prep_fan_tensor(inp)
            res['orig_fake'].append(err(orig, inp_fan, tp, w))
            res['tuned_fake'].append(err(tuned, inp_fan, tp, w))

    for k, v in res.items():
        if v:
            print(f'{k:12s} {sum(v) / len(v):.3f} px')


# ------------------------------------------------- loss for cut_model.py
class LandmarkLoss(nn.Module):
    """Usage in CUTModel:
        self.criterionLM = LandmarkLoss(self.device, ckpt='fan_r2.pth')
        self.loss_G_LM = self.criterionLM(self.real_A, self.fake_B) * lambda_LM
    Both inputs are in the GAN range [-1, 1]."""

    def __init__(self, device, ckpt=None, conf_thr=0.3, hm_w=1500.0, coord_w=5.0):
        super().__init__()
        self.net = freeze(load_fan(device, ckpt))
        self.thr, self.hm_w, self.coord_w = conf_thr, hm_w, coord_w

    @staticmethod
    def _prep(x):
        return prep_fan_tensor((x + 1) / 2.0)

    def forward(self, real_A, fake_B):
        with torch.no_grad():
            h_real = self.net(self._prep(real_A))[-1]
        h_fake = self.net(self._prep(fake_B))[-1]
        w = (h_real.amax(dim=(2, 3)) > self.thr).float()
        den = w.sum().clamp(min=1)
        hm = (((h_fake - h_real) ** 2).mean(dim=(2, 3)) * w).sum() / den
        c_real, c_fake = soft_argmax(h_real), soft_argmax(h_fake)
        coord = ((c_fake - c_real).abs().sum(-1) * w).sum() / den
        self.last_hm = (self.hm_w * hm).detach()        # for logging
        self.last_coord = (self.coord_w * coord).detach()
        return self.hm_w * hm + self.coord_w * coord


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'eval'])
    ap.add_argument('--a_dir', required=True, help='clean modern faces (domain A)')
    ap.add_argument('--fake_dir', default=None, help='generated fake_B with the same file stems as a_dir')
    ap.add_argument('--b_dir', default=None, help='real newspaper faces (domain B), no labels needed')
    ap.add_argument('--pl_ckpt', default=None, help='detector used to pseudo-label domain B (round 2+)')
    ap.add_argument('--init_ckpt', default=None, help='start the student from this checkpoint')
    ap.add_argument('--out', default='fan_news.pth')
    ap.add_argument('--ckpt', default='fan_news.pth', help='fine-tuned weights for eval')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--p_clean', type=float, default=0.3, help='probability of feeding the clean image')
    ap.add_argument('--w_b', type=float, default=0.5, help='weight of the domain-B pseudo-label loss')
    ap.add_argument('--thr_a', type=float, default=0.3, help='confidence threshold for domain A')
    ap.add_argument('--thr_b', type=float, default=0.5, help='confidence threshold for domain B')
    a = ap.parse_args()
    train(a) if a.mode == 'train' else evaluate(a)