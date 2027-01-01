"""TS-CAN: Temporal Shift Convolutional Attention Network.

Liu, Fromm, Patel, McDuff, "Multi-Task Temporal Shift Attention Networks for On-Device Contactless
Vitals Measurement", NeurIPS 2020. Ported from rPPG-Toolbox neural_methods/model/TS_CAN.py (itself a
PyTorch port of the authors' Keras code). Same layers, same order, same parameter names, so the
toolbox's own checkpoints load into this class and a test checks that both give identical outputs.

What the network does, for every video frame:
  * Motion branch (channels 0-2, normalised frame differences): where the colour is changing right now.
    The blood pulse is a tiny colour change, so it lives here, mixed with movement and lighting changes.
  * Appearance branch (channels 3-5, the normalised frame itself): what the face looks like. It does not
    see the pulse; it learns WHERE to look (skin) and produces two attention masks.
  * Each mask multiplies the motion features: skin regions are kept, hair/background/eyes are turned down.
  * Temporal Shift Module (TSM) in the motion branch: inside each group of 10 consecutive frames, a third
    of the feature channels is shifted one frame back and a third one frame forward, so a 2-D network
    sees neighbouring frames at no extra cost.
  * Head: one number per frame = predicted first difference of the pulse (same as the DiffNormalized label).

Shapes for 36x36 input, N = batch_windows x 180 frames (N must be a multiple of frame_depth):
  input                         (N, 6, 36, 36) -> motion (N, 3, 36, 36), appearance (N, 3, 36, 36)
  block 1 conv3x3 pad1, conv3x3 (N, 32, 36, 36) -> (N, 32, 34, 34)       both branches, tanh
  mask 1  conv1x1 -> sigmoid -> L1 norm on appearance           (N, 1, 34, 34)
  motion * mask 1, avg-pool 2x2, dropout 0.25                   (N, 32, 17, 17)  (appearance: pool + dropout)
  block 2 conv3x3 pad1, conv3x3 (N, 64, 17, 17) -> (N, 64, 15, 15)
  mask 2                                                        (N, 1, 15, 15)
  motion * mask 2, avg-pool 2x2, dropout 0.25                   (N, 64, 7, 7) -> flatten 3136
  dense 128 tanh, dropout 0.5, dense 1                          (N, 1)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AttentionMask(nn.Module):
    """Soft-attention L1 normalisation (paper eq. 2): mask * H * W / (2 * sum(mask)).

    After the sigmoid every value is in (0, 1). Dividing by the sum and multiplying by H*W/2 fixes the
    mask's mean at 0.5, so the mask only redistributes weight between pixels: it cannot scale the
    whole feature map up or down, and it cannot collapse to all-zero.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xsum = x.sum(dim=(2, 3), keepdim=True)
        return x / xsum * x.shape[2] * x.shape[3] * 0.5


# keep the toolbox's class name available as well
Attention_mask = AttentionMask


class TSM(nn.Module):
    """Temporal Shift Module (Lin et al., ICCV 2019) as used by TS-CAN.

    Input (N, C, H, W) with N = groups x n_segment consecutive frames. Within each group of n_segment
    frames: channels [0, C/3) take the value of the NEXT frame (shift left in time), channels [C/3, 2C/3)
    take the value of the PREVIOUS frame (shift right), the rest are unchanged. Frames that fall off the
    group edge are filled with zeros. No parameters.
    """

    def __init__(self, n_segment: int = 10, fold_div: int = 3):
        super().__init__()
        self.n_segment = n_segment
        self.fold_div = fold_div

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nt, c, h, w = x.size()
        if nt % self.n_segment:
            raise ValueError(f"{nt} frames is not a multiple of frame_depth {self.n_segment}")
        x = x.view(nt // self.n_segment, self.n_segment, c, h, w)
        fold = c // self.fold_div
        out = torch.zeros_like(x)
        out[:, :-1, :fold] = x[:, 1:, :fold]                     # shift left
        out[:, 1:, fold:2 * fold] = x[:, :-1, fold:2 * fold]     # shift right
        out[:, :, 2 * fold:] = x[:, :, 2 * fold:]                # not shifted
        return out.view(nt, c, h, w)


def dense_input_size(img_size: int, nb_filters2: int = 64, kernel_size: int = 3, pool: int = 2) -> int:
    """Flattened size before the first dense layer (toolbox table: 36->3136, 72->16384, 96->30976, 128->57600)."""
    s = (img_size - (kernel_size - 1)) // pool          # conv pad1 keeps size; conv no-pad -(k-1); pool
    s = (s - (kernel_size - 1)) // pool
    return nb_filters2 * s * s


class TSCAN(nn.Module):
    """Parameter names follow the toolbox (including its 'apperance' spelling) so checkpoints are compatible.

    TS-CAN+ (Part B) will subclass this and override attention(), which is the only place the
    appearance branch acts on the motion branch.
    """

    def __init__(self, in_channels: int = 3, nb_filters1: int = 32, nb_filters2: int = 64, kernel_size: int = 3,
                 dropout_rate1: float = 0.25, dropout_rate2: float = 0.5, pool_size=(2, 2), nb_dense: int = 128,
                 frame_depth: int = 10, img_size: int = 36):
        super().__init__()
        if isinstance(pool_size, int):
            pool_size = (pool_size, pool_size)
        self.in_channels, self.frame_depth, self.img_size = in_channels, frame_depth, img_size
        k, f1, f2 = kernel_size, nb_filters1, nb_filters2
        # temporal shift before each motion convolution
        self.TSM_1 = TSM(n_segment=frame_depth)
        self.TSM_2 = TSM(n_segment=frame_depth)
        self.TSM_3 = TSM(n_segment=frame_depth)
        self.TSM_4 = TSM(n_segment=frame_depth)
        # motion branch
        self.motion_conv1 = nn.Conv2d(in_channels, f1, kernel_size=k, padding=(1, 1), bias=True)
        self.motion_conv2 = nn.Conv2d(f1, f1, kernel_size=k, bias=True)
        self.motion_conv3 = nn.Conv2d(f1, f2, kernel_size=k, padding=(1, 1), bias=True)
        self.motion_conv4 = nn.Conv2d(f2, f2, kernel_size=k, bias=True)
        # appearance branch
        self.apperance_conv1 = nn.Conv2d(in_channels, f1, kernel_size=k, padding=(1, 1), bias=True)
        self.apperance_conv2 = nn.Conv2d(f1, f1, kernel_size=k, bias=True)
        self.apperance_conv3 = nn.Conv2d(f1, f2, kernel_size=k, padding=(1, 1), bias=True)
        self.apperance_conv4 = nn.Conv2d(f2, f2, kernel_size=k, bias=True)
        # attention masks (1x1 conv -> 1 channel)
        self.apperance_att_conv1 = nn.Conv2d(f1, 1, kernel_size=1, padding=(0, 0), bias=True)
        self.attn_mask_1 = AttentionMask()
        self.apperance_att_conv2 = nn.Conv2d(f2, 1, kernel_size=1, padding=(0, 0), bias=True)
        self.attn_mask_2 = AttentionMask()
        # pooling and dropout
        self.avg_pooling_1 = nn.AvgPool2d(pool_size)
        self.avg_pooling_2 = nn.AvgPool2d(pool_size)
        self.avg_pooling_3 = nn.AvgPool2d(pool_size)
        self.dropout_1 = nn.Dropout(dropout_rate1)
        self.dropout_2 = nn.Dropout(dropout_rate1)
        self.dropout_3 = nn.Dropout(dropout_rate1)
        self.dropout_4 = nn.Dropout(dropout_rate2)
        # head
        self.final_dense_1 = nn.Linear(dense_input_size(img_size, f2, k, pool_size[0]), nb_dense, bias=True)
        self.final_dense_2 = nn.Linear(nb_dense, 1, bias=True)

    def attention(self, level: int, appearance: torch.Tensor) -> torch.Tensor:
        """Mask from appearance features. level 1: (N, 32, 34, 34) -> (N, 1, 34, 34); level 2: 64x15x15 -> 1x15x15."""
        if level == 1:
            return self.attn_mask_1(torch.sigmoid(self.apperance_att_conv1(appearance)))
        return self.attn_mask_2(torch.sigmoid(self.apperance_att_conv2(appearance)))

    def forward(self, inputs: torch.Tensor, return_masks: bool = False):
        diff_input = inputs[:, :self.in_channels]
        raw_input = inputs[:, self.in_channels:]

        d1 = torch.tanh(self.motion_conv1(self.TSM_1(diff_input)))
        d2 = torch.tanh(self.motion_conv2(self.TSM_2(d1)))
        r1 = torch.tanh(self.apperance_conv1(raw_input))
        r2 = torch.tanh(self.apperance_conv2(r1))

        g1 = self.attention(1, r2)
        gated1 = d2 * g1
        d4 = self.dropout_1(self.avg_pooling_1(gated1))
        r4 = self.dropout_2(self.avg_pooling_2(r2))

        d5 = torch.tanh(self.motion_conv3(self.TSM_3(d4)))
        d6 = torch.tanh(self.motion_conv4(self.TSM_4(d5)))
        r5 = torch.tanh(self.apperance_conv3(r4))
        r6 = torch.tanh(self.apperance_conv4(r5))

        g2 = self.attention(2, r6)
        gated2 = d6 * g2
        d8 = self.dropout_3(self.avg_pooling_3(gated2))
        d10 = torch.tanh(self.final_dense_1(d8.flatten(1)))
        out = self.final_dense_2(self.dropout_4(d10))
        if return_masks:
            return out, (g1, g2)
        return out
