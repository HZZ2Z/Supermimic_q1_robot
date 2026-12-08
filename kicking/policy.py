"""A sparse history feature map and exact export into the course VisionPolicy."""

import numpy as np
import torch
from torch import nn

INDEX = np.r_[0:6, 9:11, 13:25, 35:47, 57:69]
GAIN = np.array(
    [4, 4, 1, 0.4, 0.4, 0.4, 0.14, 0.24] + [2.5] * 12 + [0.8] * 12 + [2.5] * 12, np.float32
)
SCALE = np.array([0.48, 0.34, 0.36, 0.50, 0.44, 0.60] * 2, np.float32)
# Lagged posture/commands give velocity cues; the ball sensor repeats alternate frames.
LAG = np.r_[0:6, 13:25, 57:69]
LGAIN = np.array([4, 4, 1, 0.4, 0.4, 0.4] + [2.5] * 24, np.float32)
VISION = np.array([0.65, 1.5, 1], np.float32)
WIDTH = len(INDEX) + len(LAG) + 3


def mlp(n, hidden, out):
    layers = []
    for h in hidden:
        layers.extend((nn.Linear(n, h), nn.ELU()))
        n = h
    return nn.Sequential(*layers, nn.Linear(n, out))


def actor():
    net = mlp(WIDTH, (128, 128, 64), 12)
    nn.init.orthogonal_(net[-1].weight, 0.03)
    nn.init.zeros_(net[-1].bias)
    return net


def features(latest, lagged, ball):
    memory = torch.cat(
        (lagged[:, LAG] * torch.from_numpy(LGAIN), ball * torch.from_numpy(VISION)), 1
    )
    return torch.cat(
        (latest[:, INDEX] * torch.from_numpy(GAIN), nn.functional.elu(nn.functional.elu(memory))), 1
    )


@torch.no_grad()
def export(net, cfg, path, iteration, label):
    from q1_soccer.models import VisionPolicy

    target = VisionPolicy(cfg)
    for p in target.parameters():
        p.zero_()
    enc = target.encoder
    for i, (j, gain) in enumerate(zip(LAG, LGAIN)):
        enc[0].weight[i, 4 * 79 + j] = float(gain)
    for j, gain in enumerate(VISION):
        for t in range(16):
            enc[0].weight[len(LAG) + j, t * 79 + 6 + j] = float(gain / 16)
    for layer in (enc[2], enc[4]):
        layer.weight.diagonal().fill_(1.0)
    dec = target.decoder
    dec[0].weight[:128, INDEX] = net[0].weight[:, : len(INDEX)] * torch.from_numpy(GAIN)
    dec[0].weight[:128, 79 : 79 + len(LAG) + 3] = net[0].weight[:, len(INDEX) :]
    dec[0].bias[:128] = net[0].bias
    for i in (2, 4, 6):
        w, b = net[i].weight, net[i].bias
        if i == 6:
            w, b = w * torch.from_numpy(SCALE[:, None]), b * torch.from_numpy(SCALE)
        dec[i].weight[: len(b), : w.shape[1]] = w
        dec[i].bias[: len(b)] = b
    # Check the algebraic embedding before serializing. No trial data enter this test.
    h = torch.randn(16, 50, 79, generator=torch.Generator().manual_seed(87))
    ref = net(features(h[:, 0], h[:, 4], h[:, :16, 6:9].mean(1))) * torch.from_numpy(SCALE)
    torch.testing.assert_close(target(h)[:, :12], ref, atol=2e-6, rtol=2e-5)
    torch.save(
        dict(
            format="primebot_supermimic_soccer_v1",
            actor=target.state_dict(),
            iteration=iteration,
            training=label,
        ),
        path,
    )
