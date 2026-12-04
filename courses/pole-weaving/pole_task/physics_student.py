"""A scratch imitation actor using only course history and future reference goals."""
import torch
from torch import nn
from torch.nn import functional as F

from supermimic.robot import normalize_quat, quat_apply, quat_inverse, quat_mul


def horizontal_velocity(history, reference_velocity):
    """Ego-motion from two stationary poles, expressed in the current body frame."""
    frames = history[:, [-3, -1]]
    up = F.normalize(-frames[..., 47:50], dim=-1)
    xy = frames[..., 72:78].reshape(*frames.shape[:2], 3, 2)
    direction = xy[..., 1, :] - xy[..., 0, :]
    up_z = up[..., 2:3].clamp_min(0.3)
    # Pole bases lie in a common horizontal plane. Their difference needs no root height.
    dz = -(up[..., :2] * direction).sum(-1, keepdim=True) / up_z
    axis = F.normalize(torch.cat((direction, dz), dim=-1), dim=-1)
    lateral = torch.linalg.cross(up, axis)
    first = xy[..., 0, :]
    # A nominal pelvis height completes the missing coordinate of a single pole.
    z = (-0.43 - (up[..., :2] * first).sum(-1, keepdim=True)) / up_z
    pole = torch.cat((first, z), dim=-1)
    offsets = torch.stack(((pole*axis).sum(-1), (pole*lateral).sum(-1)), dim=-1)
    elapsed = (history[:, -2:] != history[:, -3:-1]).any(-1).sum(-1, keepdim=True)
    speed = (offsets[:, 0] - offsets[:, 1]) / (0.02 * elapsed.clamp_min(1))
    velocity = speed[:, :1]*axis[:, 1] + speed[:, 1:]*lateral[:, 1]
    return torch.where(elapsed > 0, velocity.clamp(-3, 3), reference_velocity)


def overlapping_goal_velocity(previous, goal):
    """Mean pelvis velocity in the current body frame, from two views of the same reference pose."""
    old = previous.reshape(-1, 10, 57)[:, 1]
    new = goal.reshape(-1, 10, 57)[:, 0]
    relative = quat_mul(normalize_quat(new[:, 3:7]), quat_inverse(normalize_quat(old[:, 3:7])))
    return ((quat_apply(relative, old[:, :3]) - new[:, :3]) / 0.02).clamp(-4, 4)


class TrackingResidualActor(nn.Module):
    """Motion-based upper-body commands and learned bounded leg corrections."""

    def __init__(self, *, goal_velocity=False):
        super().__init__()
        self.goal_velocity = goal_velocity
        self.previous_goal = None
        self.register_buffer("action_bound", torch.ones(()))
        self.network = nn.Sequential(
            nn.Linear(3*57 + 2*22 + 3*3, 384), nn.SiLU(),
            nn.Linear(384, 384), nn.SiLU(), nn.Linear(384, 256), nn.SiLU(),
            nn.Linear(256, 12),
        )
        nn.init.normal_(self.network[-1].weight, std=0.001)
        nn.init.zeros_(self.network[-1].bias)

    def enable_standardization(self):
        width = self.network[0].in_features
        self.register_buffer("feature_center", torch.zeros(width))
        self.register_buffer("feature_scale", torch.ones(width))

    def reset(self, seed=None):
        self.previous_goal = None

    def features(self, history, goal, velocity=None):
        g = goal.reshape(-1, 10, 57)
        current = history[:, -1]
        target = g[:, 0]
        preview = g[:, [0, 4, 9]].clone()
        preview[..., :3] *= 20
        preview[..., 4:7] *= 8
        desired_velocity = 3 * target[:, 29:32]
        if velocity is None:
            velocity = horizontal_velocity(history, desired_velocity)
        velocity_error = desired_velocity - velocity
        features = torch.cat((
            preview.flatten(1), 4 * (target[:, 7:29] - current[:, :22]),
            (10 * target[:, 35:57] - current[:, 22:44]) / 3,
            current[:, 44:47] / 3, current[:, 47:50], 2 * velocity_error,
        ), dim=1)
        return features

    def forward(self, history, goal, velocity=None):
        if self.goal_velocity and velocity is None:
            if len(goal) != 1:
                raise ValueError("Batched training needs one precomputed velocity per decision")
            velocity = (goal[:, 29:32] * 3 if self.previous_goal is None
                        else overlapping_goal_velocity(self.previous_goal, goal))
            self.previous_goal = goal.detach().clone()
        features = self.features(history, goal, velocity)
        if hasattr(self, "feature_center"):
            features = (features-self.feature_center)/self.feature_scale
        base = (2 * goal[:, 7:29]).clamp(-1, 1)
        legs = (torch.atanh(0.75 * base[:, :12]) + self.network(features)).tanh()
        return torch.cat((legs, base[:, 12:]), dim=1)
