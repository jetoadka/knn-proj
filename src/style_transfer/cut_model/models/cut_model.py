from html import parser
import os

import torch
from .base_model import BaseModel
from . import networks
from .patchnce import PatchNCELoss
from util import util
import itertools
from .vgg_loss import VGGLoss
from .id_loss import IDLoss
from .landmark_finetune import LandmarkLoss

import torch.nn.functional as F
from .style_discovery import (
    StyleEmbeddingDiscriminator, 
    _non_overlapping_patches, 
    spherical_kmeans, 
    symmetric_contrastive_loss,
)


class CUTModel(BaseModel):
    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        parser.add_argument('--CUT_mode', type=str, default="CUT", choices='(CUT, cut, FastCUT, fastcut)')
        parser.add_argument('--lambda_GAN', type=float, default=1.0, help='weight for GAN loss：GAN(G(X))')
        parser.add_argument('--lambda_NCE', type=float, default=1.0, help='weight for NCE loss: NCE(G(X), X)')
        parser.add_argument('--nce_idt', type=util.str2bool, nargs='?', const=True, default=False, help='use NCE loss for identity mapping: NCE(G(Y), Y))')
        parser.add_argument('--nce_layers', type=str, default='0,1,2,3', help='compute NCE loss on which layers')
        parser.add_argument('--nce_includes_all_negatives_from_minibatch',
                            type=util.str2bool, nargs='?', const=True, default=False,
                            help='(used for single image translation) If True, include the negatives from the other samples of the minibatch when computing the contrastive loss.')
        parser.add_argument('--netF', type=str, default='mlp_sample', choices=['sample', 'reshape', 'mlp_sample'], help='how to downsample the feature map')
        parser.add_argument('--netF_nc', type=int, default=256)
        parser.add_argument('--nce_T', type=float, default=0.07, help='temperature for NCE loss')
        parser.add_argument('--num_patches', type=int, default=256, help='number of patches per layer')
        parser.add_argument('--flip_equivariance',
                            type=util.str2bool, nargs='?', const=True, default=False,
                            help="Enforce flip-equivariance as additional regularization. It's used by FastCUT, but not CUT")
        
        parser.add_argument('--nz', type=int, default=256, help='size of the latent style vector')

        parser.add_argument('--lambda_VGG', type=float, default=0.5, help='weight for VGG loss')
        parser.add_argument('--lambda_color', type=float, default=3.0, help='weight for color mean/cov loss')
        parser.add_argument('--lambda_ID', type=float, default=1.0, help='weight for ArcFace identity loss')
        parser.add_argument('--lambda_style_rec', type=float, default=0.5, help='weight for style reconstruction loss')
        parser.add_argument('--d_lr_mult', type=float, default=0.25, help='discriminator lr multiplier relative to --lr')

        parser.add_argument('--lambda_LM', type=float, default=0.0, help='weight of the landmark loss (0 = off)')
        parser.add_argument('--lm_ckpt', type=str, default=None, help='fine-tuned FAN weights, e.g. fan_r2.pth')
        parser.add_argument('--lm_coord_w', type=float, default=5.0, help='weight of the soft-argmax coordinate term')
        parser.add_argument('--lm_hm_w', type=float, default=1500.0, help='weight of the heatmap term')
        parser.add_argument('--lm_warmup_iters', type=int, default=0, help='linearly ramp the landmark loss over this many steps')

        parser.add_argument('--lambda_E_con', type=float, default=0.5, help='weight for style encoder consistency loss')

        parser.set_defaults(pool_size=0)  # no image pooling

        opt, _ = parser.parse_known_args()

        if opt.CUT_mode.lower() == "cut":
            parser.set_defaults(nce_idt=True, lambda_NCE=1.0)
        elif opt.CUT_mode.lower() == "fastcut":
            parser.set_defaults(
                nce_idt=False, lambda_NCE=10.0, flip_equivariance=True,
                n_epochs=150, n_epochs_decay=50
            )
        else:
            raise ValueError(opt.CUT_mode)

        return parser

    def __init__(self, opt):
        BaseModel.__init__(self, opt)

        self.loss_names = ['G_GAN', 'D_real', 'D_fake', 'D_mismatch', 'G', 'NCE', 'G_VGG', 'G_color', 'G_ID', 'G_style_rec', 'G_LM', 'G_LM_hm', 'G_LM_coord', 'E_con', 'style_pos', 'style_neg']
        self.visual_names = ['real_A', 'fake_B', 'real_B']
        self.nce_layers = [int(i) for i in self.opt.nce_layers.split(',')]

        if opt.nce_idt and self.isTrain:
            self.loss_names += ['NCE_Y']
            self.visual_names += ['idt_B']

        # ADD: Style Encoder 'E' to the list of models
        if self.isTrain:
            self.model_names = ['G', 'F', 'D', 'E']
        else:  # during test time, load G and E
            self.model_names = ['G', 'E']

        # 1. Standard Generator (no longer requires doubled channels)
        self.netG = networks.define_G(opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.normG, not opt.no_dropout, opt.init_type, opt.init_gain, opt.no_antialias, opt.no_antialias_up, self.gpu_ids, opt)
        
        # 2. ADD: Style Encoder initialization
        self.netE = networks.init_net(networks.E_adaIN(opt.input_nc, output_nc=opt.nz), 'kaiming', opt.init_gain, self.gpu_ids)
        
        self.netF = networks.define_F(opt.input_nc, opt.netF, opt.normG, not opt.no_dropout, opt.init_type, opt.init_gain, opt.no_antialias, self.gpu_ids, opt)

        # ========================================================
        # STYLE DISCOVERY: Initialize the Style Embedding Discriminator

        # self.netStyle = StyleEmbeddingDiscriminator(in_channels=3).to(self.device)
        # ========================================================

        if self.isTrain:
            self.netD = networks.define_D(opt.output_nc * 2, opt.ndf, opt.netD, opt.n_layers_D, opt.normD, opt.init_type, opt.init_gain, opt.no_antialias, self.gpu_ids, opt)

            self.criterionVGG = VGGLoss(crop_size=None).to(self.device)
            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device)
            self.criterionNCE = []
            self.criterionID = IDLoss(self.device)
            if opt.lambda_LM > 0:
                assert opt.lm_ckpt, '--lm_ckpt is required when --lambda_LM > 0'
                self.criterionLM = LandmarkLoss(self.device, ckpt=opt.lm_ckpt, coord_w=opt.lm_coord_w, hm_w=opt.lm_hm_w)
            else:
                self.criterionLM = None

            for nce_layer in self.nce_layers:
                self.criterionNCE.append(PatchNCELoss(opt).to(self.device))

            self.criterionIdt = torch.nn.L1Loss().to(self.device)
            
            # ADD: Optimizer training both the Generator and the Style Encoder
            self.optimizer_G = torch.optim.Adam(itertools.chain(self.netG.parameters(), self.netE.parameters()), lr=opt.lr, betas=(opt.beta1, opt.beta2)) 
            self.optimizer_D = torch.optim.Adam(
                self.netD.parameters(), lr=opt.lr * opt.d_lr_mult, betas=(opt.beta1, opt.beta2)
            )            
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)

            # ========================================================
            # STYLE DISCOVERY: Optimizer for the Style Embedding Discriminator

            # self.optimizer_style = torch.optim.Adam(self.netStyle.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            # self.optimizers.append(self.optimizer_style)

            #self.loss_names.extend(['Style_SelfSup', 'G_StyleMatch'])
            # ========================================================

    def data_dependent_initialize(self, data):
        self.set_input(data)

        self.forward()                     
        if self.opt.isTrain:
            self.compute_D_loss().backward()                  
            self.compute_G_loss().backward()                   
            if self.opt.lambda_NCE > 0.0:
                self.optimizer_F = torch.optim.Adam(self.netF.parameters(), lr=self.opt.lr, betas=(self.opt.beta1, self.opt.beta2))
                self.optimizers.append(self.optimizer_F)

    def optimize_parameters(self):
        # Generate fake_B
        self.forward()
        self._it = getattr(self, '_it', 0) + 1

        # ========================================================
        # STYLE DISCOVERY: Train Style Discriminator

        # self.set_requires_grad([self.netStyle], True)
        # self.netStyle.train()
        # self.optimizer_style.zero_grad()
        # combined_real = torch.cat((self.real_A, self.real_B), dim=0)
        # first_patches, second_patches = _non_overlapping_patches(combined_real, patch_size=32)
        # first_embeddings = self.netStyle(first_patches)
        # second_embeddings = self.netStyle(second_patches)
        # image_embeddings = F.normalize(first_embeddings.detach() + second_embeddings.detach(), dim=1)
        # labels, centroids = spherical_kmeans(image_embeddings, num_clusters=8, iterations=5)
        # self.loss_Style_SelfSup = symmetric_contrastive_loss(first_embeddings, second_embeddings, temperature=0.1)
        # self.loss_Style_SelfSup.backward()
        # self.optimizer_style.step()
        # ========================================================

        # --------------------------------------------------------
        # 1. Update D - Discriminator
        # --------------------------------------------------------
        self.set_requires_grad(self.netD, True)
        self.optimizer_D.zero_grad()
        self.loss_D = self.compute_D_loss()
        self.loss_D.backward()
        self.optimizer_D.step()

        # --------------------------------------------------------
        # 2. Update G, E, F - Generator
        # --------------------------------------------------------
        self.set_requires_grad(self.netD, False)

        # self.netStyle.eval() # STYLE DISCOVERY
        
        self.optimizer_G.zero_grad()
        if self.opt.netF == 'mlp_sample':
            self.optimizer_F.zero_grad()
            
        self.loss_G = self.compute_G_loss()
        
        # ========================================================
        # STYLE DISCOVERY: Compute Style Matching Loss

        # with torch.no_grad():
        #     reference_style = self.netStyle(self.real_B)
        # generated_style = self.netStyle(self.fake_B)
        # self.loss_G_StyleMatch = (1.0 - F.cosine_similarity(generated_style, reference_style, dim=1)).mean() * 5.0
        # self.loss_G = self.loss_G + self.loss_G_StyleMatch
        # ========================================================

        self.loss_G.backward()
        
        torch.nn.utils.clip_grad_norm_(itertools.chain(self.netG.parameters(), self.netE.parameters()), max_norm=10.0)
        
        self.optimizer_G.step()
        if self.opt.netF == 'mlp_sample':
            self.optimizer_F.step()

    def set_input(self, input):
        AtoB = self.opt.direction == 'AtoB'
        self.real_A = input['A' if AtoB else 'B'].to(self.device)
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        self.image_paths = input['A_paths' if AtoB else 'B_paths']

    def forward(self):
        # Extract style code from real_B using the Style Encoder
        # self.style_code = self.netE(self.real_B)

        if self.isTrain:
            self.patch_size = min(self.real_B.shape[2], self.real_B.shape[3]) // 2
            self.real_B_p1, self.real_B_p2 = _non_overlapping_patches(self.real_B, patch_size=self.patch_size)
            n = self.real_B_p1.size(0)
            z = F.normalize(self.netE(torch.cat([self.real_B_p1, self.real_B_p2], dim=0)), dim=1)
            self.style_p1, self.style_code = z[:n], z[n:]   # both keep gradients
        else:
            self.style_code = F.normalize(self.netE(self.real_B), dim=1)
        
        if self.opt.nce_idt:
            combined_input = torch.cat([self.real_A, self.real_B], dim=0)
            combined_style = torch.cat([self.style_code, self.style_code], dim=0)
            combined_out = self.netG(combined_input, style=combined_style)
            
            self.fake_B, self.idt_B = combined_out.chunk(2, dim=0)
        else:
            self.fake_B = self.netG(self.real_A, style=self.style_code)

    def compute_D_loss(self):
        # patch from fake_B + reference p2 -> False
        fake_patch, _ = _non_overlapping_patches(self.fake_B.detach(), patch_size=self.patch_size)
        fake_pair = torch.cat((fake_patch, self.real_B_p2), dim=1)
        pred_fake = self.netD(fake_pair)
        self.loss_D_fake = self.criterionGAN(pred_fake, False).mean()

        # 2 different patches from the same image -> True
        real_pair = torch.cat((self.real_B_p1, self.real_B_p2), dim=1)
        self.pred_real = self.netD(real_pair)
        self.loss_D_real = self.criterionGAN(self.pred_real, True).mean()

        # patch from another in batch + reference p2 -> False
        if self.real_B_p1.size(0) > 1:
            p1_mismatched = torch.roll(self.real_B_p1, shifts=1, dims=0)
            mismatch_pair = torch.cat((p1_mismatched, self.real_B_p2), dim=1)
            pred_mismatch = self.netD(mismatch_pair)
            self.loss_D_mismatch = self.criterionGAN(pred_mismatch, False).mean()
            # prefer Fake and Mismatch, False and True have the same weight (50/50)
            self.loss_D = (self.loss_D_real + 0.5 * (self.loss_D_fake + self.loss_D_mismatch)) * 0.5
        else:
            self.loss_D_mismatch = torch.tensor(0.0, device=self.device)
            self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5

        return self.loss_D

    def compute_G_loss(self):
        # fake = self.fake_B
        if self.opt.lambda_GAN > 0.0:
            fake_patch, _ = _non_overlapping_patches(self.fake_B, patch_size=self.patch_size)
            fake_pair = torch.cat((fake_patch, self.real_B_p2), dim=1)
            pred_fake = self.netD(fake_pair)
            self.loss_G_GAN = self.criterionGAN(pred_fake, True).mean() * self.opt.lambda_GAN
        else:
            self.loss_G_GAN = 0.0

        if self.opt.lambda_NCE > 0.0:
            self.loss_NCE = self.calculate_NCE_loss(self.real_A, self.fake_B)
        else:
            self.loss_NCE, self.loss_NCE_bd = 0.0, 0.0

        if self.opt.nce_idt and self.opt.lambda_NCE > 0.0:
            self.loss_NCE_Y = self.calculate_NCE_loss(self.real_B, self.idt_B)
            loss_NCE_both = (self.loss_NCE + self.loss_NCE_Y) * 0.5
        else:
            loss_NCE_both = self.loss_NCE

        # VGG loss for perceptual similarity
        if self.opt.lambda_VGG > 0.0:
            self.loss_G_VGG = self.criterionVGG(self.fake_B, self.real_B) * self.opt.lambda_VGG
        else:
            self.loss_G_VGG = 0.0

        # Train E: two patches of the same reference must give the same style code (InfoNCE, both directions)
        if self.opt.lambda_E_con > 0 and self.style_p1.size(0) > 1:
            logits = self.style_p1 @ self.style_code.t() / 0.1
            labels = torch.arange(logits.size(0), device=logits.device)
            self.loss_E_con = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) * self.opt.lambda_E_con
            with torch.no_grad():
                sim = logits * 0.1
                n = sim.size(0)
                self.loss_style_pos = sim.diag().mean()                                   # same image
                self.loss_style_neg = (sim.sum() - sim.diag().sum()) / (n * (n - 1))      # different images
        else:
            self.loss_E_con = self.loss_style_pos = self.loss_style_neg = 0.0

        # Style reconstruction against a different patch of the same reference (no content copying)
        if self.opt.lambda_style_rec > 0.0:
            fake_patch, _ = _non_overlapping_patches(self.fake_B, patch_size=self.patch_size)
            self.set_requires_grad(self.netE, False)
            style_fake = F.normalize(self.netE(fake_patch), dim=1)
            self.set_requires_grad(self.netE, True)
            if style_fake.size(0) > 1:
                style_pos = self.style_p1.detach()
                logits = style_fake @ style_pos.t() / 0.1
                labels = torch.arange(style_fake.size(0), device=logits.device)
                self.loss_G_style_rec = F.cross_entropy(logits, labels) * self.opt.lambda_style_rec
            else:
                self.loss_G_style_rec = torch.tensor(0.0, device=self.device)
        else:
            self.loss_G_style_rec = 0.0

        # ========================================================
        # PCA / Covariance Color Loss: color distribution matching between real and generated images

        if self.opt.lambda_color > 0.0:
            B, C, H, W = self.fake_B.shape
            # 2D images are reshaped to a 2D tensor (B, C, H*W) for easier computation of mean and covariance
            fake_pixels = self.fake_B.view(B, C, -1)
            real_pixels = self.real_B.view(B, C, -1)

            # Compute the mean color for each image in the batch
            mean_fake = fake_pixels.mean(dim=2, keepdim=True)
            mean_real = real_pixels.mean(dim=2, keepdim=True)
            loss_color_mean = torch.nn.functional.mse_loss(mean_fake, mean_real)

            # Covariance matrix is computed as (X - mean) * (X - mean)^T / (H*W)
            fake_centered = fake_pixels - mean_fake
            real_centered = real_pixels - mean_real

            cov_fake = torch.bmm(fake_centered, fake_centered.transpose(1, 2)) / (H * W)
            cov_real = torch.bmm(real_centered, real_centered.transpose(1, 2)) / (H * W)
            loss_color_cov = torch.nn.functional.mse_loss(cov_fake, cov_real)

            # Combine the mean and covariance losses with a weight for the final color loss
            self.loss_G_color = (loss_color_mean + loss_color_cov) * self.opt.lambda_color
        else:
            self.loss_G_color = 0.0

        # ================================================================

        # ID Loss (ArcFace) for intention preservation
        if self.opt.lambda_ID > 0.0:
            self.loss_G_ID = self.criterionID(self.real_A, self.fake_B) * self.opt.lambda_ID
        else:
            self.loss_G_ID = 0.0

        # Landmark loss: keep facial structure (eyes, nose, mouth, pose) of real_A
        if self.criterionLM is not None:
            lm_scale = min(1.0, getattr(self, '_it', 0) / self.opt.lm_warmup_iters) if self.opt.lm_warmup_iters > 0 else 1.0
            s = self.opt.lambda_LM * lm_scale
            self.loss_G_LM = self.criterionLM(self.real_A, self.fake_B) * s
            self.loss_G_LM_hm = self.criterionLM.last_hm * s
            self.loss_G_LM_coord = self.criterionLM.last_coord * s
        else:
            self.loss_G_LM = self.loss_G_LM_hm = self.loss_G_LM_coord = 0.0

        self.loss_G = self.loss_G_GAN + loss_NCE_both + self.loss_G_VGG + self.loss_G_color + self.loss_G_ID + self.loss_G_style_rec + self.loss_G_LM + self.loss_E_con
        return self.loss_G


    def calculate_NCE_loss(self, src, tgt):
        n_layers = len(self.nce_layers)
        
        # src and tgt are concatenated along the batch dimension to process them together
        combined_input = torch.cat([tgt, src], dim=0)
        combined_feats = self.netG(combined_input, nce_layers=self.nce_layers, encode_only=True)
    
        feat_q = [f[:tgt.size(0)] for f in combined_feats]
        feat_k = [f[tgt.size(0):] for f in combined_feats]

        if self.opt.flip_equivariance and hasattr(self, 'flipped_for_equivariance') and self.flipped_for_equivariance:
            feat_q = [torch.flip(fq, [3]) for fq in feat_q]

        feat_k_pool, sample_ids = self.netF(feat_k, self.opt.num_patches, None)
        feat_q_pool, _ = self.netF(feat_q, self.opt.num_patches, sample_ids)

        total_nce_loss = 0.0
        for f_q, f_k, crit, nce_layer in zip(feat_q_pool, feat_k_pool, self.criterionNCE, self.nce_layers):
            loss = crit(f_q, f_k) * self.opt.lambda_NCE
            total_nce_loss += loss.mean()

        return total_nce_loss / n_layers