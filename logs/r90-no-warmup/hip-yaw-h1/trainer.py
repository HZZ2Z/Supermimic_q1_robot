"""On-policy refinement of a self-trained imitation actor in parallel Q1 rollouts."""
import argparse
import copy
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
from mujoco import rollout
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from gait import route_hip_errors, hip_yaw_indices, hip_rate_cost, gait_metrics, gait_rank, roll_error, smaller_roll_on_both_routes
from start_offset import draw_offsets, offset_pose, evaluate_starts
from make_labels import prediction_model
from pole_task import ROOT
from pole_task.inference import load_pole_actor
from pole_task.source_environment import SourcePoleEnvironment
from pole_task.source_playback import load_course_bundle
from pole_task.source_profile import source_goal_features
from pole_task.source_runtime import evaluate_source_cases, source_nominal_context
from pole_task.source_training import atomic_json, digest, evaluation_score, source_acceptance
from supermimic.checkpoint import atomic_save
from supermimic.robot import quat_apply


def loaded_foot_model(env, directory, base):
    """Add eight local force sensors to the native training plant."""
    tree = ET.parse(directory / f"prediction-{env.case.case_id}.xml")
    for side in ("left", "right"):
        body = tree.find(f".//body[@name='{side}_ankle_roll_link']")
        for geom in body.findall("geom[@type='sphere']"):
            name = geom.attrib["name"]
            ET.SubElement(body, "site", name=name, pos=geom.attrib["pos"], size="0.006")
            ET.SubElement(tree.find("sensor"), "touch", site=name)
    path = directory / f"loaded-{env.case.case_id}.xml"
    tree.write(path)
    model = mujoco.MjModel.from_xml_path(str(path))
    for field in ("actuator_ctrllimited", "actuator_forcelimited", "actuator_forcerange",
                  "actuator_biastype", "actuator_gainprm", "actuator_biasprm"):
        getattr(model, field)[:] = getattr(base, field)
    model.opt.timestep = base.opt.timestep
    if model.nsensordata != base.nsensordata + 8:
        raise ValueError("Expected a force sensor at each of the eight foot contacts")
    return model


def loaded_slip(sensors, dt):
    """Accumulate per-foot speed using substep force weights, matching the task metric."""
    centers = sensors[:, :, -32:-8].reshape(*sensors.shape[:2], 2, 4, 3)
    load = sensors[:, 1:, -8:].reshape(len(sensors), -1, 2, 4)
    speed = np.linalg.norm(np.diff(centers[..., :2], axis=1), axis=-1) / dt
    total = load.sum(axis=-1)
    foot_speed = (speed * load).sum(axis=-1) / np.maximum(total, 1e-8)
    loaded = total > 10.
    count = loaded.sum(axis=(1, 2)).clip(1)
    return ((foot_speed * loaded).sum(axis=(1, 2)) / count,
            ((foot_speed > .05) & loaded).sum(axis=(1, 2)) / count)


class ParallelCourse:
    """Nominal Q1 physics for collecting fresh policy data on training clips only."""

    def __init__(self, robot, motions, cases, directory, count, threads, device, *,
                 nominal_share=.25, slip_fraction_weight=0., fall_penalty=5., force_slip=False,
                 position_weight=1., roll_weight=0., hip_yaw_weight=0.):
        self.robot, self.device, self.count = robot, device, count
        self.cases = list(cases.values())
        self.nominal_share = nominal_share
        self.slip_fraction_weight = slip_fraction_weight
        self.fall_penalty = fall_penalty
        self.force_slip = force_slip
        self.start_offset_scale = 0.
        self.position_weight = position_weight
        self.roll_weight = roll_weight
        self.hip_yaw_weight = hip_yaw_weight
        self.hip_rate_indices = [35 + i for i in hip_yaw_indices(robot)]
        assert len(self.cases) == 4 and all(c.split in ("train", "retention") for c in self.cases)
        self.models, clips, self.native_reference = [], [], []
        for i, c in enumerate(self.cases):
            env = SourcePoleEnvironment(c, directory/f"train-{c.case_id}.xml", robot, seed=20261103)
            env.reset(0)
            model = prediction_model(env, directory)
            if force_slip:
                model = loaded_foot_model(env, directory, model)
            self.models.append(model)
            poses = c.qpos.astype(np.float64)
            vel = np.empty((len(poses), model.nv))
            for t in range(len(poses)):
                lo, hi = max(0,t-1), min(t+1,len(poses)-1)
                mujoco.mj_differentiatePos(model, vel[t], .02*(hi-lo), poses[lo], poses[hi])
            self.native_reference.append(np.column_stack((np.zeros(len(poses)),poses,vel)))
            ids = torch.tensor([i])
            packed = motions.sequence(ids, ids*0, torch.arange(len(poses)))[0,:,:79]
            clips.append(packed)
        self.reference = torch.stack([torch.cat([x,x[-1:].expand(max(map(len,clips))-len(x),-1)]) for x in clips]).to(device)
        self.ends = np.array([c.control_steps for c in self.cases], dtype=np.int64)
        self.poles = torch.as_tensor(np.stack([c.poles_xy for c in self.cases]),device=device)
        self.workers = rollout.Rollout(nthread=threads)
        self.buffers = [mujoco.MjData(self.models[0]) for _ in range(threads)]
        self.state = np.zeros((count,58),dtype=np.float64)
        self.clip = np.zeros(count,dtype=np.int64)
        self.frame = np.zeros(count,dtype=np.int64)
        self.previous = torch.zeros((count,22),device=device)
        self.history = torch.zeros(count,10,78,device=device)
        self.offsets = torch.arange(1,11,device=device)
        self.dt = env.model.opt.timestep
        self.decimation = env.decimation
        self.zero = env.zero
        self.scale = env.action_scale

    def reset(self, mask):
        ids = np.flatnonzero(mask)
        if not len(ids):
            return
        if self.nominal_share == .25:
            ci = np.random.randint(4,size=len(ids))
        else:
            probs = [self.nominal_share if c.case_id == "nominal-01" else (1-self.nominal_share)/3
                     for c in self.cases]
            ci = np.random.choice(4,size=len(ids),p=probs)
        start = (np.random.rand(len(ids)) * (self.ends[ci]-16)).astype(np.int64)
        start[np.random.rand(len(ids)) < .30] = 0
        self.clip[ids], self.frame[ids] = ci, start
        for row,clip,t in zip(ids,ci,start):
            self.state[row] = self.native_reference[clip][t]
        if self.start_offset_scale:
            xy, yaw = draw_offsets(np.random, len(ids), self.start_offset_scale)
            # Advanced indexing returns a copy; write the perturbed root back explicitly.
            root = self.state[ids, 1:8]
            offset_pose(root, xy, yaw)
            self.state[ids, 1:8] = root
        self.previous[ids] = 0
        physical,_,_,context = self.inputs()
        self.history[ids] = self.robot.observation(physical[ids],context[ids])[:,None]

    def inputs(self):
        x = torch.as_tensor(self.state[:,1:],dtype=torch.float32,device=self.device)
        state = torch.cat((x[:,:32],quat_apply(x[:,3:7],x[:,32:35]),x[:,35:],self.previous),dim=-1)
        c = torch.as_tensor(self.clip,device=self.device)
        t = torch.as_tensor(self.frame,device=self.device)
        last = torch.as_tensor(self.ends[self.clip],device=self.device)
        ref = self.reference[c[:,None],torch.minimum(t[:,None]+self.offsets,last[:,None])]
        context = source_nominal_context(self.robot,self.poles[c])
        return state, source_goal_features(self.robot,ref,state), ref[:,0], context

    def step(self, action):
        controls = self.zero + self.scale*action.cpu().numpy()
        xx, sensors = self.workers.rollout([self.models[i] for i in self.clip],self.buffers,self.state,
                    np.ascontiguousarray(np.repeat(controls[:,None], self.decimation, axis=1)))
        _,_,target,context = self.inputs()
        previous = self.previous
        self.previous = action
        self.state = xx[:,-1].copy()
        self.frame += 1
        state,_,_,_ = self.inputs()
        pos = (state[:,:3]-target[:,:3]).square().sum(-1)
        rot = 1 - (state[:,3:7]*target[:,3:7]).sum(-1).abs().clamp_max(1)
        pose = (state[:,7:19]-target[:,7:19]).square().mean(-1)
        vel = (state[:,29:32]-target[:,29:32]).square().sum(-1)
        if self.force_slip:
            speed, fraction = loaded_slip(sensors, self.dt)
        else:
            centers = sensors[:, :, -24:].reshape(self.count, self.decimation, 8, 3)
            near = centers[..., 2].mean(1) < .007
            travel = np.linalg.norm(centers[:, -1, :, :2] - centers[:, 0, :, :2], axis=-1)
            point_speed = travel / ((self.decimation - 1) * self.dt)
            count = near.sum(1).clip(1)
            speed = (near * point_speed).sum(1) / count
            fraction = (near * (point_speed > .05)).sum(1) / count
        slip = torch.as_tensor(speed, dtype=state.dtype, device=self.device)
        slip_fraction = torch.as_tensor(fraction, dtype=state.dtype, device=self.device)
        fell = self.robot.terminated(state,target)
        clearance = torch.linalg.vector_norm(state[:,None,:2]-self.poles[torch.as_tensor(self.clip,device=self.device)],dim=-1).amin(-1)
        failed = fell | (clearance < .12) | (pos > .50**2)
        end = torch.as_tensor(self.frame >= self.ends[self.clip],device=self.device)
        done = end | failed
        reward = (.35 + self.position_weight*torch.exp(-pos/.075**2) + .35*torch.exp(-rot/.016)
                  + .3*torch.exp(-pose/.20**2) + .25*torch.exp(-vel/.5**2)
                  - .35*slip.clamp_max(2) - .08*(action-previous).square().mean(-1)
                  - self.slip_fraction_weight*slip_fraction - self.fall_penalty*failed.float()
                  + 2*(end & ~failed).float())
        if self.roll_weight:
            error = roll_error(state[:, 3:7], target[:, 3:7])
            reward -= self.roll_weight * (1 - torch.exp(-error.square() / np.deg2rad(5.)**2))
        if self.hip_yaw_weight:
            ix = self.hip_rate_indices
            reward -= self.hip_yaw_weight * hip_rate_cost(state[:, ix], target[:, ix])
        obs = self.robot.observation(state, context)
        self.history = torch.cat((self.history[:,1:],obs[:,None]),dim=1)
        self.reset(done.cpu().numpy())
        return reward, done


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--updates",type=int,default=300)
    p.add_argument("--envs",type=int,default=64)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--seed",type=int,default=20261103)
    p.add_argument("--actor-lr", type=float, default=4e-5)
    p.add_argument("--exploration-std", type=float, default=float(np.exp(-1.7)))
    p.add_argument("--critic-only-updates", type=int, default=0,
                   help="Fit the new critic first when warm-starting an existing self-trained actor")
    p.add_argument("--report-interval", type=int, default=20)
    p.add_argument("--nominal-share",type=float,default=.25)
    p.add_argument("--slip-fraction-weight",type=float,default=0.)
    p.add_argument("--fall-penalty",type=float,default=5.)
    p.add_argument("--force-slip", action="store_true", help="Use force-weighted per-foot slip on training substeps")
    p.add_argument("--start-jitter", action="store_true",
                   help="Ramp reset offsets to 5 cm and 5 degrees over the first 200 updates")
    p.add_argument("--position-weight", type=float, default=1.,
                   help="Weight of the existing root XYZ tracking reward")
    p.add_argument("--parent-sha256", help="Verify the configured parent checkpoint before training")
    p.add_argument("--check", action="store_true", help="Validate the recipe, parent, training inputs and device")
    p.add_argument("--max-updates", type=int, help="Stop early without changing the training schedule")
    p.add_argument("--gait-selection", action="store_true")
    p.add_argument("--roll-weight", type=float, default=0.)
    p.add_argument("--paired-roll-selection", action="store_true",
                   help="Keep each gait checkpoint and require less sway on both benchmark routes")
    p.add_argument("--hip-yaw-weight", type=float, default=0.)
    p.add_argument("--hip-yaw-selection", action="store_true")
    args=p.parse_args()
    if not np.isfinite(args.hip_yaw_weight) or args.hip_yaw_weight < 0:
        p.error("hip-yaw-weight must be finite and nonnegative")
    if args.hip_yaw_selection and not args.paired_roll_selection:
        p.error("hip-yaw-selection requires the paired roll and slip gates")
    if args.paired_roll_selection and not args.gait_selection:
        p.error("paired-roll-selection requires gait-selection")
    if not np.isfinite(args.roll_weight) or args.roll_weight < 0:
        p.error("roll-weight must be finite and nonnegative")
    if args.gait_selection and not args.start_jitter:
        p.error("Gait selection requires the eight start-jitter probes")
    if args.max_updates is not None and args.max_updates < 1:
        p.error("max-updates must be positive")
    stop_update = args.updates if args.max_updates is None else min(args.max_updates, args.updates)
    if not np.isfinite(args.position_weight) or args.position_weight <= 0:
        p.error("position-weight must be finite and positive")
    if not (0 < args.nominal_share < 1 and 0 <= args.slip_fraction_weight <= 2 and 0 < args.fall_penalty <= 50):
        p.error("Invalid sampling or reward parameters")
    if min(args.updates,args.envs,args.threads,args.report_interval)<1 or not (0 < args.actor_lr < .01 and 0 < args.exploration_std <= 1 and 0 <= args.critic_only_updates < args.updates):
        p.error("training budgets must be positive")
    torch.set_num_threads(1); torch.manual_seed(args.seed); np.random.seed(args.seed)
    actor, parent=load_pole_actor(args.parent,"cpu")
    if args.parent_sha256 and parent["checkpoint_sha256"] != args.parent_sha256:
        p.error("Parent checkpoint SHA-256 differs from the training recipe")
    if (parent.get("initialization")!="random" or parent.get("training_method") not in ("physics_label_imitation","self_trained_imitation_then_ppo")
            or getattr(actor,"goal_velocity",True)):
        raise ValueError("PPO needs a stateless, self-trained tracking-residual student")
    cfg=json.loads((args.parent.parent/"config.json").read_text())
    cfg.update(training_method="self_trained_imitation_then_ppo",evaluation_case_ids=[])
    if args.hip_yaw_selection:
        with (args.parent.parent/"development.jsonl").open() as stream:
            initial = json.loads(next(stream))
        if initial["update"] != 0:
            raise ValueError("Expected B-900 measurements at update zero in the parent training log")
        roll_baseline = initial["cases"]
    if args.check:
        from pole_task.source_training import load_training_cases
        train, _, _ = load_training_cases(cfg, manifest_path=ROOT / cfg["manifest"])
        torch.zeros(1, device=args.device)
        print(json.dumps({"training_ready": True, "parent": str(args.parent),
                          "parent_sha256": parent["checkpoint_sha256"], "training_cases": [c.case_id for c in train],
                          "effective_options": vars(args)}, default=str, indent=2))
        return
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(__file__,out/"trainer.py")
    atomic_json(out/"config.json",cfg)
    robot,motions,cases,_=load_course_bundle(out/"config.json",out/"references",cache_dir=out/"cache")
    evaluator=copy.deepcopy(actor).eval()
    sim=ParallelCourse(robot,motions,cases,out,args.envs,args.threads,args.device,
                       nominal_share=args.nominal_share,slip_fraction_weight=args.slip_fraction_weight,
                       fall_penalty=args.fall_penalty,force_slip=args.force_slip,
                       position_weight=args.position_weight,roll_weight=args.roll_weight,
                       hip_yaw_weight=args.hip_yaw_weight)
    sim.robot=copy.deepcopy(robot).to(args.device)
    actor.to(args.device).train()
    anchor=copy.deepcopy(actor).eval().requires_grad_(False)
    value=nn.Sequential(nn.Linear(actor.network[0].in_features,256),nn.Tanh(),nn.Linear(256,128),nn.Tanh(),nn.Linear(128,1)).to(args.device)
    opt=torch.optim.Adam(actor.parameters(),lr=args.actor_lr)
    critic_opt=torch.optim.Adam(value.parameters(),lr=.0006)
    identity=dict(parent)
    for key in ("checkpoint_path","checkpoint_sha256"):
        identity.pop(key,None)
    identity.update(training_method=cfg["training_method"], parent=str(args.parent.resolve()),
                    parent_sha256=parent["checkpoint_sha256"],training_simulator="MuJoCo native bounded PD",
                    seed=args.seed,code_sha256=digest(Path(__file__)),envs=args.envs,actor_lr=args.actor_lr,
                    exploration_std=args.exploration_std,critic_only_updates=args.critic_only_updates,
                    nominal_share=args.nominal_share,slip_fraction_weight=args.slip_fraction_weight,
                    fall_penalty=args.fall_penalty,force_slip=args.force_slip,
                    position_weight=args.position_weight,start_jitter=args.start_jitter,
                    roll_weight=args.roll_weight,gait_selection=args.gait_selection,
                    start_offset_code_sha256=digest(Path(__file__).with_name("start_offset.py")))
    if args.hip_yaw_selection or args.hip_yaw_weight:
        identity.update(hip_yaw_weight=args.hip_yaw_weight, hip_yaw_selection=args.hip_yaw_selection)
    if args.paired_roll_selection:
        identity.update(paired_roll_selection=True, report_interval=args.report_interval)
    if args.gait_selection or args.roll_weight:
        identity["gait_code_sha256"] = digest(Path(__file__).with_name("gait.py"))
    atomic_json(out/"identity.json",identity)
    horizon=32

    def features(h,g):
        f=actor.features(h,g)
        if hasattr(actor,"feature_scale"):
            f=(f-actor.feature_center)/actor.feature_scale
        return f

    def distribution(h,g):
        a=actor(h,g)
        return a,Normal(torch.atanh(a[:,:12].clamp(-.9999,.9999)),args.exploration_std)

    best=None
    sim.reset(np.ones(args.envs,dtype=bool))
    try:
        for update in range(stop_update+1):
            summary={}
            if update:
                if args.start_jitter:
                    sim.start_offset_scale = min(update / 200., 1.)
                history,goals,latent,oldlog,vs,rs,masks=[],[],[],[],[],[],[]
                with torch.no_grad():
                    for t in range(horizon):
                        _,g,_,_=sim.inputs();h=sim.history.clone()
                        a,normal=distribution(h,g)
                        z=normal.sample();cmd=torch.cat((z.tanh(),a[:,12:]),dim=-1)
                        history.append(h);goals.append(g);latent.append(z);oldlog.append(normal.log_prob(z).sum(-1));vs.append(value(features(h,g)).squeeze(-1))
                        reward,done=sim.step(cmd);rs.append(reward);masks.append(~done)
                    _,g,_,_=sim.inputs();next_v=value(features(sim.history,g)).squeeze(-1)
                    gae=torch.zeros_like(next_v);advantages=[]
                    for t in reversed(range(horizon)):
                        delta=rs[t]+.99*masks[t]*next_v-vs[t]
                        gae=delta+.99*.95*masks[t]*gae
                        advantages.append(gae);next_v=vs[t]
                    adv=torch.cat(list(reversed(advantages)));returns=adv+torch.cat(vs)
                    adv=(adv-adv.mean())/(adv.std()+1e-8)
                    h,g,z,lp=map(torch.cat,(history,goals,latent,oldlog))
                    anchor_action=anchor(h,g)[:,:12]
                    f=features(h,g)
                for _ in range(4):
                    for ii in torch.randperm(len(h),device=args.device).split(256):
                        if update > args.critic_only_updates:
                            a,normal=distribution(h[ii],g[ii])
                            ratio=(normal.log_prob(z[ii]).sum(-1)-lp[ii]).clamp(-12,12).exp()
                            loss=-torch.minimum(ratio*adv[ii],ratio.clamp(.82,1.18)*adv[ii]).mean()
                            loss+=.1*(a[:,:12]-anchor_action[ii]).square().mean()
                            opt.zero_grad(set_to_none=True);loss.backward()
                            torch.nn.utils.clip_grad_norm_(actor.parameters(),.6,error_if_nonfinite=True);opt.step()
                        vloss=(value(f[ii]).squeeze(-1)-returns[ii]).square().mean()
                        critic_opt.zero_grad(set_to_none=True);vloss.backward()
                        torch.nn.utils.clip_grad_norm_(value.parameters(),1.,error_if_nonfinite=True);critic_opt.step()
                summary={"mean_reward":float(torch.cat(rs).mean()),"terminations":int((~torch.cat(masks)).sum())}
            if update%args.report_interval and update!=stop_update:
                continue
            evaluator.load_state_dict(actor.state_dict(),strict=True)
            reports=evaluate_source_cases(evaluator,robot,motions,list(cases.values()),out/"development.xml",
                                          config=cfg,seed=args.seed,
                                          episode_metrics=gait_metrics if args.gait_selection else None)
            frac=[r["steps"]/cases[k].control_steps for k,r in reports.items()]
            passed=source_acceptance(reports,cfg) and all(r["route_completed"] for r in reports.values())
            rank=(int(passed),-evaluation_score(reports,cfg) if passed else min(frac),
                  float(np.mean(frac)),-np.mean([r["root_xy_rmse_m"] for r in reports.values()]))
            if args.start_jitter:
                starts = evaluate_starts(evaluator,robot,motions,cases["nominal-01"],out/"development-offset.xml")
                # First preserve four-case acceptance, then rank by perturbed completions and survival.
                rank = (rank[0], sum(r["route_success"] for r in starts),
                        sum(r["steps"] for r in starts), *rank[1:])
                summary["development_starts"] = starts
            if args.gait_selection:
                if update == 0:
                    baseline_slip = {k: float(np.mean([r[k] for r in reports.values()])) for k in
                                     ("foot_slip_mean_m_s", "foot_slip_fraction")}
                    if args.hip_yaw_selection:
                        # Preserve the previous experiment's absolute slip ceilings as well.
                        for key in baseline_slip:
                            previous_mean = np.mean([r[key] for r in roll_baseline.values()])
                            baseline_slip[key] = min(baseline_slip[key], float(previous_mean))
                rank = gait_rank(rank, reports, baseline_slip)
                print("nominal gait", reports["nominal-01"]["gait"], flush=True)
            eligible = True
            if args.paired_roll_selection:
                if update == 0:
                    parent_reports = reports
                    if not args.hip_yaw_selection:
                        roll_baseline = reports
                eligible = bool(passed and rank[1] == 8 and rank[2] == 1
                                and smaller_roll_on_both_routes(reports, roll_baseline))
                if args.hip_yaw_selection:
                    complete = all(reports[k]["route_success"] and reports[k]["gait"] is not None
                                   for k in ("nominal-01", "straight"))
                    hip_score = 0.
                    if complete:
                        errors = route_hip_errors(reports)
                        hip_score = -float(errors.mean())
                        eligible = bool(eligible and np.all(errors < route_hip_errors(parent_reports) - 1e-6))
                    else:
                        eligible = False
                    rank = (*rank[:3], hip_score, *rank[3:])
                summary["eligible_improvement"] = eligible
                print("left turn:", reports["left_turn"]["steps"], "/", cases["left_turn"].control_steps,
                      "straight roll:", reports["straight"]["gait"], "eligible:", eligible, flush=True)
            row={"update":update,"environment_steps":update*args.envs*horizon,"rank":rank,"cases":reports,**summary}
            with (out/"development.jsonl").open("a") as stream: stream.write(json.dumps(row)+"\n")
            payload={"format":identity["format"],"update":update,"config":cfg,"identity":identity,"actor":evaluator.state_dict()}
            atomic_save(payload,out/"latest.pt")
            if args.paired_roll_selection:
                atomic_save(payload, out/f"checkpoint-{update:06d}.pt")
            if best is None or (eligible and rank > best):
                best=rank;atomic_save(payload,out/"best.pt")
            print(update,{k:v["steps"] for k,v in reports.items()},
                  {k:v for k,v in summary.items() if k != "development_starts"},
                  f"offset routes {rank[1]}/8" if args.start_jitter else "", flush=True)
    finally:
        sim.workers.close()


if __name__=="__main__":
    main()
