"""HiFi-GAN losses: LSGAN adversarial + L1 feature matching + L1 mel reconstruction."""

import torch
import torch.nn.functional as F


def feature_matching_loss(fmap_r, fmap_g):
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss = loss + torch.mean(torch.abs(rl - gl))
    return loss


def discriminator_loss(real_outputs, generated_outputs):
    loss = 0
    for dr, dg in zip(real_outputs, generated_outputs):
        loss = loss + torch.mean((1 - dr) ** 2) + torch.mean(dg**2)
    return loss


def generator_loss(generated_outputs):
    loss = 0
    for dg in generated_outputs:
        loss = loss + torch.mean((1 - dg) ** 2)
    return loss


def mel_loss(mel_real, mel_fake):
    return F.l1_loss(mel_real, mel_fake)
