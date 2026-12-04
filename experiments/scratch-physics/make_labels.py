"""Make action labels from training motions and a receding-horizon MuJoCo solve.

Each command is executed in the normal source environment. The solver is used
only for making examples; a deployed actor sees only history and goal.
"""
import argparse
import json
import shutil
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
from mujoco import rollout
import numpy as np
import torch

from pole_task import ROOT, COURSE_ROOT
from pole_task.data import PoleMotions, write_vendor_motion
from pole_task.inference import load_pole_actor
from pole_task.source import source_robot_xml
from pole_task.source_environment import SourcePoleEnvironment
from pole_task.source_profile import SourcePoleRobot
from pole_task.source_runtime import run_source_episode
from pole_task.source_training import atomic_json, digest, load_training_cases

LEG_DOF = 12


def prediction_model(env, directory):
    """Native position servos approximate the task's PD loop for batched trial rollouts."""
    tree = ET.parse(env.scene_path)
    for side in ("left", "right"):
        body = tree.find(f".//body[@name='{side}_ankle_roll_link']")
        for index, geom in enumerate(body.findall("geom[@type='sphere']")):
            name = f"label_{side}_{index}"
            geom.set("name", name)
            ET.SubElement(tree.find("sensor"), "framepos", objtype="geom", objname=name)
    path = directory / f"prediction-{env.case.case_id}.xml"
    tree.write(path)
    model = mujoco.MjModel.from_xml_path(str(path))
    model.opt.timestep = env.model.opt.timestep
    gear = env.actuator_gear
    model.actuator_ctrllimited[:] = 0
    model.actuator_forcelimited[:] = 1
    model.actuator_forcerange[:, 0] = np.maximum(env.ctrl_limits[:, 0], -env.torque_peaks / gear)
    model.actuator_forcerange[:, 1] = np.minimum(env.ctrl_limits[:, 1], env.torque_peaks / gear)
    model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
    model.actuator_gainprm[:, 0] = env.kp_effective / gear
    model.actuator_biasprm[:, 1] = -env.kp_effective / gear**2
    model.actuator_biasprm[:, 2] = -env.kd_effective / gear**2
    if env.delay_steps or model.nu != 22 or model.nsensordata != env.model.nsensordata + 24:
        raise ValueError("Prediction model requires the nominal Q1 control and eight sole points")
    return model


class PhysicsLabels:
    """Three corrective knots for the twelve leg joints over a short horizon."""

    action_bound = 1.0

    def __init__(self, env, directory, workers, threads, stance_weight=0., student=None, student_fraction=0., long_preview=False, recover_rollin=False, fraction_weight=0.):
        self.env = env
        self.model = prediction_model(env, directory)
        self.workers = workers
        self.stance_weight = stance_weight
        self.fraction_weight = fraction_weight
        self.student = student
        self.student_fraction = student_fraction
        self.recover_rollin = recover_rollin
        self.horizon = 30 if long_preview else 22
        self.knots = 4 if long_preview else 3
        self.parameters = self.knots * LEG_DOF
        self.xy_position_weight = 22 if long_preview else 15
        self.xy_velocity_weight = 2.5 if long_preview else 1.3
        self.buffers = [mujoco.MjData(self.model) for _ in range(threads)]
        self.reference = np.asarray(env.case.qpos, dtype=np.float64)
        self.velocity = np.zeros((len(self.reference), self.model.nv))
        self.feet = np.zeros((len(self.reference), 24))
        data = self.buffers[0]
        for i, q in enumerate(self.reference):
            lo, hi = max(0, i - 1), min(i + 1, len(self.reference) - 1)
            mujoco.mj_differentiatePos(self.model, self.velocity[i], (hi-lo)*0.02,
                                      self.reference[lo], self.reference[hi])
            data.qpos[:] = q
            mujoco.mj_forward(self.model, data)
            self.feet[i] = data.sensordata[-24:]
        t = np.linspace(0, 1, self.horizon)
        self.basis = np.stack([np.interp(t, np.linspace(0, 1, self.knots), row)
                               for row in np.eye(self.knots)], axis=1)
        self.start_episode()

    def start_episode(self):
        if self.student is not None and hasattr(self.student, "reset"):
            self.student.reset()
        self.params = np.zeros(self.parameters)
        self.examples = []
        self.rollin_fractions = []
        self.commands = None

    def solve(self, frame):
        env = self.env
        ix = np.minimum(np.arange(frame + 1, frame + 1 + self.horizon), len(self.reference) - 1)
        q = self.reference[ix]
        v = self.velocity[ix]
        nominal = ((q[:, 7:29] - env.zero) / env.action_scale).clip(-1, 1)
        spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        initial = np.empty(mujoco.mj_stateSize(env.model, spec))
        mujoco.mj_getState(env.model, env.data, initial, spec)
        warmstart = env.data.qacc_warmstart.copy()

        def actions(params):
            offset = np.einsum("hk,bkj->bhj", self.basis, params.reshape(-1, self.knots, LEG_DOF))
            result = np.broadcast_to(nominal, (len(offset), *nominal.shape)).copy()
            result[:, :, :LEG_DOF] += offset
            return result.clip(-1, 1)

        def errors(params):
            control = np.repeat(env.zero + env.action_scale * actions(params), env.decimation, axis=1)
            states, sensors = self.workers.rollout(self.model, self.buffers, initial[None], control,
                                                   initial_warmstart=warmstart[None])
            x = states[:, env.decimation-1::env.decimation, 1:]
            feet = sensors[:, env.decimation-1::env.decimation, -24:]
            quat, target = x[..., 3:7], q[:, 3:7]
            rotation = 2 * (target[..., :1] * quat[..., 1:] - quat[..., :1] * target[..., 1:]
                            - np.cross(target[..., 1:], quat[..., 1:]))
            rotation *= np.sign((quat * target).sum(-1, keepdims=True))
            residuals = np.concatenate((
                (x[..., :3] - q[:, :3]) * [self.xy_position_weight, self.xy_position_weight, 32], rotation * 6,
                (x[..., 7:29] - q[:, 7:29]) * np.repeat([1.4, .9, .3], [12, 2, 8]),
                (x[..., 29:32] - v[:, :3]) * [self.xy_velocity_weight, self.xy_velocity_weight, 2.5],
                (x[..., 32:35] - v[:, 3:6]) * .45,
                (feet - self.feet[ix]) * np.tile([6, 9, 15], 8),
            ), axis=-1)
            if self.stance_weight or self.fraction_weight:
                # Match near-ground sole motion over a control step, including landing transitions.
                centers = sensors[:, :, -24:].reshape(len(params), self.horizon, env.decimation, 8, 3)
                planar_velocity = (centers[:, :, -1, :, :2] - centers[:, :, 0, :, :2]) / (
                    (env.decimation - 1) * self.model.opt.timestep)
                near_ground = ((.014 - centers[..., 2].mean(axis=2)) / .012).clip(0, 1)
                slip = self.stance_weight * near_ground[..., None] * planar_velocity
                residuals = np.concatenate((residuals, slip.reshape(len(params), self.horizon, -1)), axis=-1)
                if self.fraction_weight:
                    speed_scale = np.sqrt((planar_velocity**2).sum(-1, keepdims=True) + .05**2)
                    fraction = self.fraction_weight * near_ground[..., None] * planar_velocity / speed_scale
                    residuals = np.concatenate((residuals, fraction.reshape(len(params), self.horizon, -1)), axis=-1)
            return np.column_stack((residuals.reshape(len(params), -1)/np.sqrt(self.horizon), .18*params))

        knots = self.params.reshape(self.knots, LEG_DOF)
        knots[:-1] = .8 * knots[:-1] + .2 * knots[1:]
        params = self.params
        eye = np.eye(self.parameters)
        for _ in range(3):
            eps = .085
            residual = errors(np.vstack((params, params + eps*eye, params - eps*eye)))
            jacobian = ((residual[1:1+self.parameters] - residual[1+self.parameters:]) / (2*eps)).T
            direction = np.linalg.solve(jacobian.T @ jacobian + .65*eye, -jacobian.T @ residual[0])
            direction *= min(1., .8 / max(1e-7, abs(direction).max()))
            trials = (params + np.array([1., .5, .25, 0.])[:, None]*direction).clip(-2, 2)
            params = trials[np.square(errors(trials)).sum(axis=1).argmin()]
        self.params = params
        return actions(params[None])[0]

    def __call__(self, history, goal):
        phase = 0 if self.student is not None else len(self.examples) % 2
        if phase == 0:
            self.commands = self.solve(self.env.frame)
        action = self.commands[phase].astype("float32")
        self.examples.append((history[0].numpy().copy(), goal[0].numpy().copy(), action))
        command = history.new_tensor(action)[None]
        if self.student is not None:
            fraction = self.student_fraction
            if self.recover_rollin:
                distance = torch.linalg.vector_norm(goal[0, :3]).item()
                fraction *= float(np.clip((.12-distance)/.06, 0, 1))
            self.rollin_fractions.append(fraction)
            command = torch.lerp(command, self.student(history, goal), fraction)
        return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--starts", type=int, default=3, help="Equally spaced initial phases in each training clip")
    parser.add_argument("--stance-weight", type=float, default=0.,
                        help="Penalty on near-ground sole planar speed in the action-label solver")
    parser.add_argument("--exploration", type=float, default=0.,
                        help="Gaussian execution noise for nonzero starts; action labels stay clean")
    parser.add_argument("--rollin-checkpoint", type=Path,
                        help="Optional locally trained physics-imitation student for visiting correction states")
    parser.add_argument("--student-fraction", type=float, default=0.)
    parser.add_argument("--long-preview", action="store_true",
                        help="Use a 30-step, four-knot preview with stronger horizontal tracking")
    parser.add_argument("--segment-steps", type=int, help="Optional cap for each training-only correction segment")
    parser.add_argument("--recover-rollin", action="store_true",
                        help="Hand control back to physics labels as root tracking drifts during data collection")
    args = parser.parse_args()
    if args.recover_rollin and not args.rollin_checkpoint:
        parser.error("recover-rollin requires the student's checkpoint")
    if args.segment_steps is not None and args.segment_steps <= 0:
        parser.error("segment-steps must be positive")
    if not 0 <= args.student_fraction <= 1 or bool(args.rollin_checkpoint) != bool(args.student_fraction):
        parser.error("Set a student checkpoint and a positive fraction together")
    if not np.isfinite(args.exploration) or not 0 <= args.exploration <= 1:
        parser.error("exploration must be in [0, 1]")
    if not np.isfinite(args.stance_weight) or args.stance_weight < 0:
        parser.error("stance-weight must be finite and nonnegative")
    if args.starts <= 0 or args.threads <= 0:
        parser.error("starts and threads must be positive")
    torch.set_num_threads(1)
    cfg = json.loads((COURSE_ROOT / "pole_task/config-scratch-b.json").read_text())
    cfg["evaluation_case_ids"] = []
    cases, _, _ = load_training_cases(cfg, manifest_path=ROOT/cfg["manifest"])
    assert all(c.split in ("train", "retention") for c in cases)
    student = None
    inputs = []
    if args.rollin_checkpoint:
        student, origin = load_pole_actor(args.rollin_checkpoint, "cpu")
        if origin.get("initialization") != "random" or origin.get("training_method") != "physics_label_imitation":
            raise ValueError("Only this experiment's own from-scratch student may supply roll-in actions")
        inputs.append({"role": "student_rollin", "path": str(args.rollin_checkpoint.resolve()),
                       "sha256": origin["checkpoint_sha256"], "initialization": origin["initialization"],
                       "training_method": origin["training_method"], "fraction": args.student_fraction})
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    assets = out / "assets"
    assets.mkdir()
    shutil.copyfile(__file__,out/"generator.py")
    xml = source_robot_xml(ROOT/cfg["source_manifest"])
    robot = SourcePoleRobot(xml)
    motions = PoleMotions(robot, cases, [write_vendor_motion(c, assets/f"{c.case_id}.npz") for c in cases])
    motions.base.cache_dir = assets / "cache"
    motions.prepare()
    report = {"method": "reference_physics_shooting_v1", "checkpoint_inputs": inputs, "seed": 20261103,
              "generator_sha256": digest(Path(__file__)), "data_manifest_sha256": digest(ROOT/cfg["manifest"]),
              "robot_xml_sha256": digest(xml), "reference_sha256": {c.case_id:c.sha256 for c in cases},
              "recover_rollin":args.recover_rollin, "segment_steps":args.segment_steps, "horizon":30 if args.long_preview else 22, "long_preview":args.long_preview, "stance_weight":args.stance_weight, "exploration":args.exploration, "episodes": [], "completed": False}
    atomic_json(out/"report.json", report)
    with rollout.Rollout(nthread=args.threads) as workers:
        for clip, case in enumerate(cases):
            scene = assets/f"physical-{case.case_id}.xml"
            env = SourcePoleEnvironment(case, scene, robot, seed=20261103)
            env.reset(0)
            solver = PhysicsLabels(env, assets, workers, args.threads, args.stance_weight, student, args.student_fraction, args.long_preview, args.recover_rollin)
            for start in np.linspace(0, case.control_steps, args.starts, endpoint=False).astype(int):
                start = int(start)
                solver.start_episode()
                start_time = time.monotonic()
                noise = args.exploration if start else 0.
                ep = run_source_episode(solver, robot, motions, case, clip, scene, start_frame=start,
                                        seed=20261103 + start, environment=env, action_noise=noise, max_steps=args.segment_steps)
                history, goal, action = map(np.stack, zip(*solver.examples))
                assert len(action) == ep.steps and np.isfinite(action).all() and np.max(np.abs(action)) <= 1
                if not noise and student is None:
                    assert np.array_equal(action, ep.actions)
                fname = f"{case.case_id}-{start:04d}.npz"
                np.savez_compressed(out/fname, history=history, goal=goal, action=action, executed=ep.actions)
                row = {"file": fname, "sha256": digest(out/fname), "case": case.case_id, "start": start,
                       "steps": ep.steps, "execution_noise": noise, "seconds": time.monotonic()-start_time, "result": ep.result}
                if solver.rollin_fractions:
                    row["mean_student_fraction"] = float(np.mean(solver.rollin_fractions))
                report["episodes"].append(row)
                atomic_json(out/"report.json", report)
                print(case.case_id, start, ep.steps, "steps; root XY RMSE", ep.result["root_xy_rmse_m"], flush=True)
    report["completed"] = True
    atomic_json(out/"report.json", report)


if __name__ == "__main__":
    main()
