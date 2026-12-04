"""From-scratch A/B actor replay and fixed-start probes."""

import numpy as np
import torch

from supermimic.replay import ReplayBatch

from .source_environment import SourcePoleEnvironment
from .source_profile import SOURCE_HISTORY_FRAMES
from .source_runtime import configured_reward_tuning, run_source_episode

PROBE_STARTS = (0, 4, 13, 84, 250, 418, 586)


class StartupPolicySampler:
    """Index true decisions in make_source_replay's single chronological batch."""

    def __init__(self, replay, episodes, mix_starts):
        self.replay = replay
        self.mix_starts = mix_starts
        row_offset = 0
        rows, lower, early = [], [], []
        self.windows_by_case = {}
        for episode in episodes:
            segment_start = 0
            eligible = 0
            for step, boundary in enumerate(episode.boundaries):
                full_history = step - segment_start >= SOURCE_HISTORY_FRAMES - 1
                # Padding represents a real reset only, never a perturbation later in a clip.
                startup = step < SOURCE_HISTORY_FRAMES and segment_start == 0
                if full_history or (mix_starts and startup):
                    rows.append(row_offset + step)
                    lower.append(row_offset + segment_start)
                    early.append(startup)
                    eligible += 1
                if boundary:
                    segment_start = step + 1
            case = episode.case.case_id
            self.windows_by_case[case] = self.windows_by_case.get(case, 0) + eligible
            row_offset += episode.steps
        if row_offset != replay.count or replay.num_envs != 1 or replay.cursor != row_offset % replay.capacity:
            raise ValueError("Startup replay requires complete episodes in collection order")
        device = replay.device
        self.rows = torch.tensor(rows, device=device, dtype=torch.long)
        self.lower = torch.tensor(lower, device=device, dtype=torch.long)
        self.early = torch.tensor(early, device=device, dtype=torch.bool)
        self.early_ids = self.early.nonzero().flatten()
        self.later_ids = (~self.early).nonzero().flatten()
        self.offsets = torch.arange(1 - SOURCE_HISTORY_FRAMES, 1, device=device)

    def sample(self, size):
        device = self.replay.device
        if self.mix_starts:
            if size % 4 or not len(self.early_ids) or not len(self.later_ids):
                raise ValueError("B needs both startup and later decisions for its 1:3 actor batch")
            n = size // 4
            picks = torch.cat((
                self.early_ids[torch.randint(len(self.early_ids), (n,), device=device)],
                self.later_ids[torch.randint(len(self.later_ids), (size - n,), device=device)],
            ))
        else:
            picks = torch.randint(len(self.rows), (size,), device=device)
        row = self.rows[picks]
        history = torch.maximum(row[:, None] + self.offsets, self.lower[picks, None])
        r = self.replay
        batch = ReplayBatch(r.states[row, 0][:, None], r.next_states[row, 0][:, None],
                            r.actions[row, 0][:, None], r.context[row, 0], r.terminated[row, 0][:, None],
                            r.observations[history, 0], r.clips[row, 0], r.frames[row, 0])
        return batch, int(self.early[picks].sum().item())


def probe_starts(actor, robot, motions, case, clip, scene, device, seed, config):
    environment = SourcePoleEnvironment(case, scene, robot, seed=seed)
    reports = []
    for start in PROBE_STARTS:
        ep = run_source_episode(actor, robot, motions, case, clip, scene, device=device,
                                seed=seed, start_frame=start, environment=environment,
                                reward_tuning=configured_reward_tuning(config))
        states = ep.states
        target = case.qpos[start + 1:start + ep.steps + 1]
        height = states[1:, 2] - target[:, 2]
        # Require a whole control step with neither foot above the contact threshold.
        contact = np.asarray(environment._foot_contact_samples)[:, :, 0]
        unloaded = np.flatnonzero(~contact.reshape(ep.steps, environment.decimation, 2).any(axis=(1, 2)))
        row = dict(start_frame=start, steps=ep.steps, fall=ep.result["fall"],
                   pole_collision=ep.result["pole_collision"], root_xy_rmse_m=ep.result["root_xy_rmse_m"],
                   displacement_m=float(np.linalg.norm(states[-1, :2] - states[0, :2])),
                   final_height_error_m=float(height[-1]), max_abs_height_error_m=float(np.max(np.abs(height))),
                   first_unloaded_step=int(unloaded[0]) + 1 if unloaded.size else None)
        if start == 0:
            ref_distance = float(np.linalg.norm(case.qpos[64, :2] - case.qpos[0, :2]))
            distance = float(np.linalg.norm(states[64, :2] - states[0, :2])) if ep.steps >= 64 else None
            row.update(displacement_64_m=distance, reference_64_m=ref_distance,
                       passed_first_64=bool(distance is not None and distance >= 0.5 * ref_distance
                                            and not any(t["pole_collision"] for t in ep.transitions[:64])))
        reports.append(row)
    median = float(np.median([row["steps"] for row in reports]))
    return {"cases": reports, "median_steps": median, "passed": median >= 50 and reports[0]["passed_first_64"]}
