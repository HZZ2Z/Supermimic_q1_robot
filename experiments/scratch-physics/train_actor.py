"""Fit a randomly initialized pole actor to self-generated physics action labels."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from q1_supermimic.profiles import SCRATCH_CHECKPOINT_FORMAT

from pole_task import COURSE_ROOT, ROOT
from supermimic.checkpoint import atomic_save
from pole_task.models import SourcePoleActor
from pole_task.physics_student import TrackingResidualActor, overlapping_goal_velocity
from pole_task.foot_contact import foot_slip_limits
from pole_task.source import source_robot_xml
from pole_task.source_playback import load_course_bundle
from pole_task.source_runtime import evaluate_source_cases
from pole_task.startup import probe_starts
from pole_task.source_training import atomic_json, digest, evaluation_score, source_acceptance


def source_rank(report, case):
    """Choose a label generator on training physics, before fitting a student."""
    rows = [row for row in report["episodes"] if row["case"] == case.case_id]
    zero = next(row for row in rows if row["start"] == 0)
    result = zero["result"]
    completed = [row["result"]["route_completed"] and not row["result"]["fall"]
                 and not row["result"]["pole_collision"] for row in rows]
    slip = result["foot_slip_mean_m_s"]
    fraction = result["foot_slip_fraction"]
    slip_score = slip/.1 + fraction/.2 if slip is not None and fraction is not None else float("inf")
    return (int(result["success"]), int(result["route_completed"] and not result["fall"]),
            zero["steps"]/case.control_steps, float(np.mean(completed)), -slip_score,
            -result["root_xy_rmse_m"])


def load_labels(directories, cfg, cases, device, *, select_sources=False):
    manifest_hash = digest(ROOT / cfg["manifest"])
    robot_hash = digest(source_robot_xml(ROOT / cfg["source_manifest"]))
    refs = {name: case.sha256 for name, case in cases.items()}
    cols = {"history": [], "goal": [], "action": []}
    group_rows = {name: [] for name in cases}
    startup_rows = {name: [] for name in cases}
    velocities = []
    total = 0
    reports = {d: json.loads((d/"report.json").read_text()) for d in directories}
    sources = [d for d, report in reports.items() if not report["checkpoint_inputs"]]
    selected = {}
    if select_sources:
        if not sources:
            raise ValueError("Case selection requires a physics-only baseline source")
        selected = {name:max(sources, key=lambda d:source_rank(reports[d],case))
                    for name,case in cases.items()}
    for directory, report in reports.items():
        if (not report["completed"] or report["method"] != "reference_physics_shooting_v1"
                or report["data_manifest_sha256"] != manifest_hash
                or report["robot_xml_sha256"] != robot_hash or report["reference_sha256"] != refs):
            raise ValueError(f"Unverified scratch training dataset: {directory}")
        if digest(directory / "generator.py") != report["generator_sha256"]:
            raise ValueError(f"Data generator snapshot hash differs in {directory}")
        for source in report["checkpoint_inputs"]:
            if (source["role"] != "student_rollin" or source["initialization"] != "random"
                    or source["training_method"] != "physics_label_imitation"
                    or digest(Path(source["path"])) != source["sha256"]):
                raise ValueError(f"Unverified student roll-in provenance in {directory}")
        for row in report["episodes"]:
            if selected and not report["checkpoint_inputs"] and selected[row["case"]] != directory:
                continue
            path = directory / row["file"]
            if path.resolve().parent != directory.resolve() or digest(path) != row["sha256"]:
                raise ValueError(f"Training example hash/path mismatch: {path}")
            n = row["steps"]
            # The final planning horizon of a failed solve is not a recovery demonstration.
            usable = max(0, n - report.get("horizon", 22)) if row["result"]["fall"] or row["result"]["pole_collision"] else n
            with np.load(path, allow_pickle=False) as values:
                for key, shape in (("history", (n,10,78)), ("goal", (n,570)), ("action", (n,22))):
                    arr = values[key]
                    if arr.shape != shape or arr.dtype != np.float32 or not np.isfinite(arr).all():
                        raise ValueError(f"Invalid {key} in {path}")
                    if key == "action" and np.max(np.abs(arr)) > 1:
                        raise ValueError(f"Invalid action range in {path}")
                    cols[key].append(arr[:usable])
            if usable:
                goals = torch.from_numpy(cols["goal"][-1])
                v = torch.cat((goals[:1, 29:32] * 3, overlapping_goal_velocity(goals[:-1], goals[1:])))
                velocities.append(v)
            group_rows[row["case"]].append(np.arange(total, total+usable))
            startup_rows[row["case"]].append(np.arange(total,total+min(10,usable)))
            total += usable
    values = {key:torch.from_numpy(np.concatenate(rows)).to(device) for key,rows in cols.items()}
    values["velocity"] = torch.cat(velocities).to(device)
    indices = [torch.as_tensor(np.concatenate(rows), device=device) for rows in group_rows.values()]
    if any(len(group) == 0 for group in indices):
        raise ValueError("Every training case needs at least one usable decision")
    early = [torch.as_tensor(np.concatenate(rows),device=device) for rows in startup_rows.values()]
    return values, indices, early, {name:str(d.resolve()) for name,d in selected.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--select-source-per-case", action="store_true",
                        help="Keep the strongest pure-physics label generator per training case; add roll-ins")
    parser.add_argument("--tracking-residual", action="store_true",
                        help="Train bounded leg corrections around the observable motion target")
    parser.add_argument("--standardize", action="store_true", help="Normalize residual network features on training inputs")
    parser.add_argument("--startup-sampling", action="store_true", help="Reserve a quarter of each group for episode starts")
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--goal-velocity", action="store_true",
                        help="Estimate pelvis velocity from consecutive visible goals; reset each episode")
    args = parser.parse_args()
    if args.goal_velocity and not args.tracking_residual:
        parser.error("goal-velocity requires tracking-residual")
    if args.eval_interval < 1 or (args.standardize and not args.tracking_residual):
        parser.error("Invalid evaluation interval or input normalization mode")
    if args.updates < 1:
        parser.error("updates must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, out/"trainer.py")
    cfg = json.loads((COURSE_ROOT/"pole_task/config-scratch-b.json").read_text())
    cfg.update(evaluation_case_ids=[], training_method="physics_label_imitation",
               use_goal_overlap_velocity=args.goal_velocity, standardize_tracking_inputs=args.standardize, startup_sampling=args.startup_sampling,
               student_architecture="tracking_residual_v1" if args.tracking_residual else "source",
               seed=args.seed, dataset_reports={str(d.resolve()):digest(d/"report.json") for d in args.dataset})
    atomic_json(out/"config.json",cfg)
    robot, motions, cases, _ = load_course_bundle(out/"config.json",out/"references",cache_dir=out/"cache")
    values, indices, early, selected = load_labels(args.dataset, cfg, cases, args.device,
                                           select_sources=args.select_source_per_case)
    def new_actor():
        if args.tracking_residual:
            actor = TrackingResidualActor(goal_velocity=args.goal_velocity)
            if args.standardize:
                actor.enable_standardization()
            return actor
        actor = SourcePoleActor(robot)
        actor.enable_bounded_actions()
        # Without course poles the scene uses landmark coordinates of about 100 metres.
        actor.obs_scale[-6:] = 100
        return actor

    actor = new_actor().to(args.device)
    if args.standardize:
        with torch.no_grad():
            features = actor.features(values["history"], values["goal"],
                                      values["velocity"] if args.goal_velocity else None)
            actor.feature_center.copy_(features.mean(0))
            actor.feature_scale.copy_(features.std(0).clamp_min(0.10))
    later = [group[~torch.isin(group,start)] for group,start in zip(indices,early)] if args.startup_sampling else indices
    optimizer = torch.optim.AdamW(actor.parameters(), lr=0.0003, weight_decay=0.0001)
    evaluate_actor = new_actor().eval()
    identity = {
        "format":SCRATCH_CHECKPOINT_FORMAT, "profile":"pole-weaving","training_method":cfg["training_method"],
        "initialization":"random","seed":args.seed,"data_split":{"train":list(cases),"held_out":[]},
        "dataset_reports":cfg["dataset_reports"], "source_warmup_checkpoint_path":None,
        "source_warmup_checkpoint_sha256":None, "source_final_checkpoint_loaded":False,
        "source_revision":json.loads((ROOT/cfg["source_manifest"]).read_text())["source_revision"],
        "robot_xml_sha256":digest(source_robot_xml(ROOT/cfg["source_manifest"])),
        "data_manifest_sha256":digest(ROOT/cfg["manifest"]),
        "code_sha256":digest(Path(__file__)), "selected_label_sources":selected,
        "usable_decisions_by_case":dict(zip(cases, map(len,indices))),
    }
    atomic_json(out/"identity.json",identity)
    best_rank = None
    best_metrics = None
    for step in range(args.updates+1):
        loss = None
        if step:
            # Equal allocation to the four development cases; sequence lengths differ.
            batch_parts = []
            for group, start in zip(later,early):
                n_start = 8 if args.startup_sampling else 0
                batch_parts.append(group[torch.randint(len(group),(32-n_start,),device=args.device)])
                if n_start:
                    batch_parts.append(start[torch.randint(len(start),(n_start,),device=args.device)])
            pick = torch.cat(batch_parts)
            inputs = (values["history"][pick], values["goal"][pick])
            prediction = actor(*inputs, velocity=values["velocity"][pick]) if args.goal_velocity else actor(*inputs)
            loss = (prediction-values["action"][pick]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite action regression loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        if step % args.eval_interval and step != args.updates:
            continue
        evaluate_actor.load_state_dict(actor.state_dict(),strict=True)
        reports=evaluate_source_cases(evaluate_actor,robot,motions,list(cases.values()),
                                     out/"development.xml",seed=args.seed,config=cfg)
        fractions=[row["steps"]/cases[name].control_steps for name,row in reports.items()]
        passed=source_acceptance(reports,cfg) and all(row["route_completed"] for row in reports.values())
        slip_limit, fraction_limit = foot_slip_limits(cfg)
        slip_cost = np.mean([
            r["foot_slip_mean_m_s"] / slip_limit + r["foot_slip_fraction"] / fraction_limit
            if r["foot_slip_mean_m_s"] is not None and r["foot_slip_fraction"] is not None else 100.
            for r in reports.values()
        ])
        rank = (int(passed), -evaluation_score(reports, cfg) if passed else min(fractions),
                float(np.mean(fractions)), -float(slip_cost),
                -float(np.mean([r["root_xy_rmse_m"] for r in reports.values()])))
        metrics={"update":step,"regression_mse":None if loss is None else float(loss.detach()),
                 "rank":rank,"cases":reports}
        with (out/"development.jsonl").open("a") as stream:
            stream.write(json.dumps(metrics)+"\n")
        payload={"format":SCRATCH_CHECKPOINT_FORMAT,"update":step,"config":cfg,"identity":identity,
                 "actor":evaluate_actor.state_dict()}
        if step > 0 and (best_rank is None or rank > best_rank):
            best_rank=rank
            best_metrics=metrics
            atomic_save(payload,out/"best.pt")
        if step in (0,args.updates):
            atomic_save(payload,out/f"checkpoint-{step:06d}.pt")
        print(step,{n:r["steps"] for n,r in reports.items()},rank,flush=True)
    selected = torch.load(out/"best.pt", map_location="cpu", weights_only=True)
    evaluate_actor.load_state_dict(selected["actor"], strict=True)
    nominal = cases["nominal-01"]
    nominal_clip = list(cases).index(nominal.case_id)
    probes = probe_starts(evaluate_actor, robot, motions, nominal, nominal_clip,
                          out/"selected-starts.xml", "cpu", args.seed, cfg)
    atomic_json(out/"selected-development.json", {
        "checkpoint_sha256": digest(out/"best.pt"), "update": selected["update"],
        "fixed_cases": best_metrics, "seven_starts": probes,
    })



if __name__ == "__main__":
    main()
