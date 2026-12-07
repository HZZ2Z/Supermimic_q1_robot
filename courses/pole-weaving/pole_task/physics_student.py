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


def torso_roll_from_up(up, waist_roll, waist_yaw):
    """ZYX torso roll after the Q1's roll then yaw waist joints."""
    x, y, z = up.unbind(-1)
    cy, sy = waist_yaw.cos(), waist_yaw.sin()
    cr, sr = waist_roll.cos(), waist_roll.sin()
    return torch.atan2(cy*(cr*y + sr*z) - sy*x, cr*z - sr*y)


def observed_torso_roll(frame):
    return torso_roll_from_up(-frame[:, 47:50], frame[:, 12], frame[:, 13])


def target_torso_roll(up, goal):
    target_up = quat_apply(quat_inverse(normalize_quat(goal[:, 3:7])), up)
    return torso_roll_from_up(target_up, goal[:, 19], goal[:, 20])


def angle_delta(target, actual):
    delta = target - actual
    return torch.atan2(delta.sin(), delta.cos())


def torso_roll_feedback(history, goal):
    current = history[:, -1]
    return angle_delta(target_torso_roll(-current[:, 47:50], goal), observed_torso_roll(current))


def torso_rate_feedback(history, goal):
    current = history[:, -1]
    up = -current[:, 47:50]
    actual = angle_delta(observed_torso_roll(current), observed_torso_roll(history[:, -2]))
    reference = angle_delta(target_torso_roll(up, goal[:, 57:114]), target_torso_roll(up, goal))
    return (reference - actual) / .02


def hip_preview_features(history, goal, legs):
    # All channels are available at decision time, including the course reference preview.
    frames = goal.reshape(-1, 10, 57)[:, (0, 3, 7)]
    current = history[:, -1]
    return torch.cat((legs, current[:, :12], current[:, 22:34], current[:, 44:50],
                      history[:, (-4, -2, -1), 50:62].flatten(1), current[:, 72:78],
                      frames[:, :, :19].flatten(1), frames[:, :, 29:47].flatten(1)), dim=1)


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

    def enable_contralateral_feedback(self, gain, mode="position"):
        if mode not in ("position", "phase"):
            raise ValueError(f"Unsupported arm coordination mode {mode!r}")
        self.contralateral_mode = mode
        self.register_buffer("contralateral_gain", torch.tensor(float(gain)))

    def enable_hip_preview(self, gain, recovery_radius=None, balance_horizon=None):
        if balance_horizon is not None:
            self.register_buffer("hip_preview_horizon", torch.tensor(float(balance_horizon)))
        if recovery_radius is not None:
            if recovery_radius <= 0:
                raise ValueError("Recovery radius must be positive")
            self.register_buffer("hip_preview_radius", torch.tensor(float(recovery_radius)))
        width = 12+12+12+6+36+6+3*19+3*18
        self.register_buffer("hip_preview_gain", torch.tensor(float(gain)))
        self.register_buffer("hip_preview_center", torch.zeros(width))
        self.register_buffer("hip_preview_scale", torch.ones(width))
        self.hip_preview_net = nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 64),
                                             nn.SiLU(), nn.Linear(64, 2))

    def enable_hip_roll_smoothing(self, mix, left_lead=None):
        if not 0 <= mix < 1:
            raise ValueError("Hip roll smoothing must be in [0, 1)")
        self.register_buffer("hip_roll_mix", torch.tensor(float(mix)))
        if left_lead is not None:
            self.register_buffer("hip_roll_left_lead", torch.tensor(float(left_lead)))

    def enable_pelvis_counterroll(self, gain):
        if not hasattr(self, "torso_gain"):
            raise ValueError("Pelvis counter-roll needs the calibrated waist controller")
        self.register_buffer("pelvis_counterroll_gain", torch.tensor(float(gain)))

    def enable_torso_feedback(self, gain, hip=0., ankle=0., damping=0., capture_radius=0.):
        self.register_buffer("torso_gain", torch.tensor(float(gain)))
        if capture_radius:
            self.register_buffer("feedback_radius", torch.tensor(float(capture_radius)))
        if damping:
            self.register_buffer("torso_rate_gain", torch.tensor(float(damping)))
        self.register_buffer("support_roll_gains", torch.tensor([0., hip, 0., 0., 0., ankle] * 2))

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
        if hasattr(self, "hip_preview_gain"):
            x = hip_preview_features(history, goal, legs)
            target = self.hip_preview_net(((x-self.hip_preview_center)/self.hip_preview_scale).clamp(-6, 6))
            ix = [1, 7]
            correction = (target - legs[:, ix]).clamp(-.35, .35)
            legs = legs.clone()
            gain = self.hip_preview_gain
            if hasattr(self, "hip_preview_horizon"):
                # Positive hip-roll torque acts in the opposite direction on the pelvis.
                # Keep stabilizing hip targets when smoothing would reinforce the lean.
                lean = -torso_roll_feedback(history,goal) - self.hip_preview_horizon*torso_rate_feedback(history,goal)
                agreement = (correction / .05).tanh() * lean[:, None]
                gain = gain * (.5 + .5*(agreement / .07).tanh())
            if hasattr(self, "hip_preview_radius"):
                up = -history[:, -1, 47:50]
                error = goal[:, :3] - .06*goal[:, 29:32]
                horizontal = error - (error*up).sum(-1,keepdim=True)*up
                gain = gain / (1 + (horizontal.square().sum(-1,keepdim=True) / self.hip_preview_radius.square()).square())
            legs[:, ix] = (legs[:, ix] + gain * correction).clamp(-1, 1)
        if hasattr(self, "hip_roll_mix"):
            # The latest public observation contains the action actually applied.
            previous = history[:, -1, 50:62]
            active = previous.abs().sum(-1, keepdim=True) > 0
            mix = active * self.hip_roll_mix
            if hasattr(self, "hip_roll_left_lead"):
                # Only soften commands as the left leg advances to accept weight.
                lead = history[:, -1, 6:7] - history[:, -1, 0:1]
                mix = mix * ((lead - self.hip_roll_left_lead) / .20).clamp(0, 1)
            legs = legs.clone()
            legs[:, [1, 7]] = torch.lerp(legs[:, [1, 7]], previous[:, [1, 7]], mix)
        if hasattr(self, "contralateral_gain"):
            # Order each hip measurement to match the opposite shoulder.
            # The public goal starts one control step ahead of the observation.
            hip = history[:, -1, [6, 0]] + .02 * history[:, -1, [28, 22]]
            error = hip - goal[:, [13, 7]]
            if self.contralateral_mode == "phase":
                # Estimate a time offset only where hip motion identifies gait phase.
                # Apply the offset along the shoulder's own reference trajectory.
                hip_rate = 10 * goal[:, [41, 35]]
                arm_rate = 10 * goal[:, [49, 53]]
                seconds = self.contralateral_gain * error * hip_rate / (hip_rate.square() + 1.)
                correction = (seconds.clamp(-.06, .06) * arm_rate).clamp(-.10, .10)
            else:
                # Common hip flexion from crouching cancels in the position variant.
                alternating = (error - error.flip(-1)) * .5
                correction = (self.contralateral_gain * alternating).clamp(-.10, .10)
            base[:, [14, 18]] = (base[:, [14, 18]] + 2 * correction).clamp(-1, 1)
        if hasattr(self, "torso_gain"):
            # Q1 commands are joint offsets divided by the 0.5 rad action scale.
            current = history[:, -1]
            up = -current[:, 47:50]
            target_up = quat_apply(quat_inverse(normalize_quat(goal[:, 3:7])), up)
            delta = torch.atan2(up[:, 1], up[:, 2]) - torch.atan2(target_up[:, 1], target_up[:, 2])
            rate = current[:, 44] - 3*goal[:, 32]
            support = 2 * (torch.atan2(delta.sin(), delta.cos()) + .04*rate)
            blend = 1.
            if hasattr(self, "feedback_radius"):
                # Estimate current horizontal tracking error from the first 20 ms reference.
                error = goal[:, :3] - .06*goal[:, 29:32]
                horizontal = error - (error * up).sum(-1, keepdim=True) * up
                distance_squared = horizontal.square().sum(-1)
                blend = 1 / (1 + (distance_squared / self.feedback_radius.square()).square())
            support = support * blend
            legs = (legs + support[:, None] * self.support_roll_gains).clamp(-1, 1)
            feedback = self.torso_gain * torso_roll_feedback(history, goal)
            if hasattr(self, "pelvis_counterroll_gain"):
                # The first public goal leads the current pose by one control step.
                # Back-extrapolate reference roll one frame to align the comparison.
                next_up = quat_apply(quat_inverse(normalize_quat(goal[:, 60:64])), up)
                roll1 = torch.atan2(target_up[:, 1], target_up[:, 2])
                roll2 = torch.atan2(next_up[:, 1], next_up[:, 2])
                reference = roll1 - angle_delta(roll2, roll1)
                measured = torch.atan2(up[:, 1], up[:, 2])
                feedback = feedback + self.pelvis_counterroll_gain * angle_delta(reference, measured)
            if hasattr(self, "torso_rate_gain"):
                feedback = feedback + self.torso_rate_gain * torso_rate_feedback(history, goal)
            waist = (base[:, 12] + 2*feedback*blend).clamp(-0.5236, 0.5236)
            return torch.cat((legs, waist[:, None], base[:, 13:]), dim=1)
        return torch.cat((legs, base[:, 12:]), dim=1)
