"""
Head-pose regressor (ResNet-18, 6D rotation) distilled from 6DRepNet.

Method:
- Teacher: frozen 6DRepNet on clean trainA -> 3x3 rotation matrix pseudo-label.
- Student: ResNet-18 on clean or synthetically degraded faces; geodesic angle loss.
- Flips: applied before teacher (no sign flipping); mirror matrix auto-detected for filtering.
- Round 2: real newspapers (trainB) pseudo-labeled by r1 student, filtered by mirror consistency.

Requires: pip install sixdrepnet, landmark_finetune.py in the same folder.

Usage:
    # 0) Check teacher mirror error in deg (try --teacher_pad 16 if high)
    python pose_finetune.py check   --a_dir data/trainA --b_dir data/trainB

    # 1) Round 1 (synthetic degradation on trainA)
    python pose_finetune.py train   --a_dir data/trainA --out pose_r1.pth --epochs 20

    # 2) Round 2 (+ real newspapers from trainB)
    python pose_finetune.py train   --a_dir data/trainA --b_dir data/trainB \
        --pl_ckpt pose_r1.pth --init_ckpt pose_r1.pth --out pose_r2.pth --lr 1e-4 --epochs 10

    # 3) Eval (*_fake rows = round-trip pose shift real_A -> fake_B)
    python pose_finetune.py eval    --a_dir data/valA --b_dir data/valB --fake_dir data/valFake --ckpt pose_r2.pth

    # 4) Export yaw/pitch/roll CSV for pose binning & pairing
    python pose_finetune.py predict --a_dir data/trainB --ckpt pose_r2.pth --csv poses_B.csv
"""
import argparse
import csv
import math
import os
from collections import defaultdict

import torch
from torch import nn
import torch.nn.functional as F
import torchvision.models as tvm
from torch.utils.data import DataLoader

from landmark_finetune import FaceDS, augment_news, infinite

IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


# ------------------------------------------------------------ rotation utils
def rot6d_to_matrix(x):
    """Continuous 6D representation (B,6) -> rotation matrix (B,3,3), Zhou et al. 2019."""
    a1, a2 = x[:, 0:3], x[:, 3:6]
    b1 = F.normalize(a1, dim=1)
    b2 = F.normalize(a2 - (b1 * a2).sum(1, keepdim=True) * b1, dim=1)
    b3 = torch.cross(b1, b2, dim=1)
    return torch.stack([b1, b2, b3], dim=2)  # columns


def geodesic_deg(R1, R2):
    """Angle in degrees between two batches of rotation matrices -> (B,)."""
    m = R1 @ R2.transpose(1, 2)
    cos = (m.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2
    return torch.rad2deg(torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6)))


def matrix_to_euler_deg(R):
    """(pitch, yaw, roll) in degrees, same convention as 6DRepNet. Returns (B,3)."""
    sy = torch.sqrt(R[:, 0, 0] ** 2 + R[:, 1, 0] ** 2)
    sing = sy < 1e-6
    x = torch.where(~sing, torch.atan2(R[:, 2, 1], R[:, 2, 2]), torch.atan2(-R[:, 1, 2], R[:, 1, 1]))
    y = torch.atan2(-R[:, 2, 0], sy)
    z = torch.where(~sing, torch.atan2(R[:, 1, 0], R[:, 0, 0]), torch.zeros_like(sy))
    return torch.rad2deg(torch.stack([x, y, z], 1))


# Horizontal mirroring conjugates the rotation with a reflection
MIRRORS = [torch.diag(torch.tensor(d, dtype=torch.float32)) for d in ([-1, 1, 1], [1, -1, 1], [1, 1, -1])]


# --------------------------------------------------------------------- models
class Teacher(nn.Module):
    """6DRepNet. Input: B,3,H,W in [0,1]. Output: rotation matrices (B,3,3).
    If the sixdrepnet API differs in your version, adapt only this class."""

    def __init__(self, device, pad=0):
        super().__init__()
        try:
            from sixdrepnet import SixDRepNet
        except ImportError as e:
            raise SystemExit('Teacher needs: pip install sixdrepnet') from e
        self.net = SixDRepNet(gpu_id=device.index or 0).model.to(device).eval()
        for p in self.net.parameters():
            p.requires_grad = False
        self.pad = pad  # edge padding (px at the input scale) to give the teacher some context
        self.register_buffer('mean', torch.tensor(IMNET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(IMNET_STD).view(1, 3, 1, 1))
        self.to(device)

    @torch.no_grad()
    def forward(self, x):
        if self.pad > 0:
            x = F.pad(x, (self.pad,) * 4, mode='replicate')
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        return self.net((x - self.mean) / self.std)


class PoseNet(nn.Module):
    """ResNet-18 regressing a 6D rotation representation. Input: B,3,112,112 in [0,1]."""

    def __init__(self):
        super().__init__()
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(512, 6)
        nn.init.normal_(m.fc.weight, std=1e-3)
        with torch.no_grad():
            m.fc.bias.copy_(torch.tensor([1., 0., 0., 0., 1., 0.]))  # start near the identity rotation
        self.m = m
        self.register_buffer('mean', torch.tensor(IMNET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(IMNET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, size=(128, 128), mode='bilinear', align_corners=False)
        return rot6d_to_matrix(self.m((x - self.mean) / self.std))


def load_student(ckpt, dev):
    net = PoseNet().to(dev)
    if ckpt:
        net.load_state_dict(torch.load(ckpt, map_location=dev))
    return net


# ------------------------------------------------------------- mirror helpers
@torch.no_grad()
def detect_mirror(net, dl, dev):
    """Find the reflection M for which R(flip(x)) ~= M R(x) M on a real batch."""
    x = next(iter(dl))[0].to(dev)
    R, Rf = net(x), net(x.flip(3))
    assert R.dim() == 3 and R.shape[1:] == (3, 3), 'model must output rotation matrices'
    errs = []
    for M in MIRRORS:
        M = M.to(dev)
        errs.append(geodesic_deg(Rf, M @ R @ M).mean().item())
    k = min(range(3), key=lambda i: errs[i])
    print('mirror candidates (deg):', [round(e, 1) for e in errs], '-> using', k)
    return MIRRORS[k].to(dev)


@torch.no_grad()
def mirror_errors(net, loader, M, dev):
    """Per-sample disagreement (deg) between pose(flip(x)) and the mirrored pose(x)."""
    out = []
    for batch in loader:
        x = batch[0].to(dev)
        out.append(geodesic_deg(net(x.flip(3)), M @ net(x) @ M))
    return torch.cat(out)


def stats(name, e):
    print(f'{name:16s} mean {e.mean():.1f}  median {e.median():.1f}  p90 {e.quantile(0.9):.1f} deg')


def loader(d, fake_dir=None, p_fake=0.5, bs=32, shuffle=False):
    return DataLoader(FaceDS(d, fake_dir, p_fake), batch_size=bs, shuffle=shuffle, num_workers=4)


# ------------------------------------------------------------------- modes
def check(args):
    """Is the teacher stable on your crops and on newspapers? (mirror error, lower is better)"""
    dev = torch.device('cuda')
    teacher = Teacher(dev, args.teacher_pad)
    M = None
    for name, d in (('A (clean)', args.a_dir), ('B (newspaper)', args.b_dir)):
        if not d:
            continue
        dl = loader(d)
        M = M if M is not None else detect_mirror(teacher, dl, dev)
        stats(name, mirror_errors(teacher, dl, M, dev))


def train(args):
    dev = torch.device('cuda')
    teacher = Teacher(dev, args.teacher_pad)
    student = load_student(args.init_ckpt, dev)
    student.train()
    pl_net = load_student(args.pl_ckpt, dev).eval() if args.pl_ckpt else teacher  # pseudo-labeller for B

    dl = loader(args.a_dir, bs=args.bs, shuffle=True)
    dl.drop_last = False
    b_iter, M = None, None
    if args.b_dir:
        b_iter = infinite(DataLoader(FaceDS(args.b_dir), batch_size=args.bs, shuffle=True,
                                    num_workers=4, drop_last=True))
        M = detect_mirror(teacher, dl, dev)

    opt = torch.optim.Adam(student.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * len(dl))
    rad = math.pi / 180.0

    for ep in range(args.epochs):
        for it, (clean, _, _) in enumerate(dl):
            clean = clean.to(dev)
            # random horizontal flip before the teacher -> label stays correct for free
            flip = (torch.rand(clean.size(0), device=dev) < 0.5).view(-1, 1, 1, 1)
            clean = torch.where(flip, clean.flip(3), clean)
            with torch.no_grad():
                R_t = teacher(clean)  # pseudo-label from the clean face
                aug = augment_news(clean)
                keep = (torch.rand(clean.size(0), device=dev) < args.p_clean).view(-1, 1, 1, 1)
                inp = torch.where(keep, (clean + torch.randn_like(clean) * 0.02).clamp(0, 1), aug)

            loss = geodesic_deg(student(inp), R_t).mean() * rad

            # round 2: real newspaper faces, only mirror-consistent pseudo-labels
            if b_iter is not None:
                b = next(b_iter)[0].to(dev)
                with torch.no_grad():
                    R_b = pl_net(b)
                    cons = geodesic_deg(pl_net(b.flip(3)), M @ R_b @ M)
                    sel = cons < args.tau
                    b_in = (b + torch.randn_like(b) * 0.02).clamp(0, 1)
                if sel.any():
                    loss = loss + args.w_b * geodesic_deg(student(b_in[sel]), R_b[sel]).mean() * rad

            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if it % 50 == 0:
                print(f'ep {ep} it {it}/{len(dl)} loss {loss.item():.4f} rad')
        torch.save(student.state_dict(), args.out)  # checkpoint every epoch
    print('saved', args.out)


@torch.no_grad()
def evaluate(args):
    """Errors in degrees vs. the teacher on the clean face. *_fake rows measure how much the pose
    changed between real_A and fake_B (generator drift + model error); compare teacher vs student."""
    dev = torch.device('cuda')
    teacher = Teacher(dev, args.teacher_pad)
    student = load_student(args.ckpt, dev).eval()
    dl = loader(args.a_dir, args.fake_dir, p_fake=1.0)
    res = defaultdict(list)
    for clean, inp, is_fake in dl:
        clean, inp, is_fake = clean.to(dev), inp.to(dev), is_fake.to(dev)
        R_t = teacher(clean)
        aug = augment_news(clean)
        res['student_clean'].append(geodesic_deg(student(clean), R_t))
        res['teacher_aug'].append(geodesic_deg(teacher(aug), R_t))
        res['student_aug'].append(geodesic_deg(student(aug), R_t))
        if is_fake.any():
            res['teacher_fake'].append(geodesic_deg(teacher(inp[is_fake]), R_t[is_fake]))
            res['student_fake'].append(geodesic_deg(student(inp[is_fake]), R_t[is_fake]))
    for k, v in res.items():
        stats(k, torch.cat(v))
    if args.b_dir:
        dlb = loader(args.b_dir)
        M = detect_mirror(teacher, dl, dev)
        stats('B mirror teacher', mirror_errors(teacher, dlb, M, dev))
        stats('B mirror student', mirror_errors(student, dlb, M, dev))


@torch.no_grad()
def predict(args):
    """Write pitch/yaw/roll (deg) and mirror error per image to CSV, in dataset order."""
    dev = torch.device('cuda')
    student = load_student(args.ckpt, dev).eval()
    ds = FaceDS(args.a_dir)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
    M = detect_mirror(student, dl, dev)
    i = 0
    with open(args.csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['file', 'pitch', 'yaw', 'roll', 'mirror_err'])
        for batch in dl:
            x = batch[0].to(dev)
            R = student(x)
            eul = matrix_to_euler_deg(R).cpu()
            me = geodesic_deg(student(x.flip(3)), M @ R @ M).cpu()
            for j in range(x.size(0)):
                w.writerow([os.path.basename(ds.paths[i + j])] + [f'{v:.2f}' for v in eul[j].tolist()]
                            + [f'{me[j].item():.2f}'])
            i += x.size(0)
    print('wrote', args.csv)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['check', 'train', 'eval', 'predict'])
    ap.add_argument('--a_dir', required=True, help='clean modern faces (domain A), or any folder for predict')
    ap.add_argument('--b_dir', default=None, help='real newspaper faces (domain B)')
    ap.add_argument('--fake_dir', default=None, help='generated fake_B with the same stems as a_dir (eval only)')
    ap.add_argument('--out', default='pose_r1.pth')
    ap.add_argument('--ckpt', default='pose_r1.pth', help='student weights for eval/predict')
    ap.add_argument('--init_ckpt', default=None, help='start the student from this checkpoint')
    ap.add_argument('--pl_ckpt', default=None, help='pseudo-labeller for domain B (round 2); default: teacher')
    ap.add_argument('--csv', default='poses.csv')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--p_clean', type=float, default=0.3, help='probability of feeding the clean image')
    ap.add_argument('--w_b', type=float, default=0.5, help='weight of the domain-B pseudo-label loss')
    ap.add_argument('--tau', type=float, default=10.0, help='max mirror disagreement (deg) for B pseudo-labels')
    ap.add_argument('--teacher_pad', type=int, default=0, help='edge padding (px) for the teacher input')
    a = ap.parse_args()
    {'check': check, 'train': train, 'eval': evaluate, 'predict': predict}[a.mode](a)