"""On-policy PPO for Q1 kicking. One JSON record per optimization cycle."""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .policy import WIDTH, actor, mlp
from .sim import Field


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=args.resume)
    n, h = args.envs, args.horizon
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 1)
    trainer = torch.device(args.device)
    pi = actor().to(trainer)
    vf = mlp(WIDTH + 9, (256, 128, 64), 1).to(trainer)
    infer = actor().eval()
    if args.start:
        bundle = torch.load(args.start, weights_only=True, map_location="cpu")
        pi.load_state_dict(bundle["pi"])
        vf.load_state_dict(bundle["vf"])
    opt = torch.optim.Adam(
        [{"params": pi.parameters(), "lr": args.lr}, {"params": vf.parameters(), "lr": 0.0015}],
        fused=trainer.type == "cuda",
    )
    lr = args.lr
    env = Field(n, args.seed, args.threads, args.placement, args.finish)
    start = time.perf_counter()
    meta = dict(
        vars(args),
        python=platform.python_version(),
        torch=torch.__version__,
        device_name=torch.cuda.get_device_name() if trainer.type == "cuda" else "cpu",
        command=sys.argv,
        gamma=0.985,
        gae_lambda=0.95,
        clip=0.2,
        epochs=4,
        minibatch=2048,
        dt=0.02,
    )
    cfg = out / "config.json"
    path = out / "learning.jsonl"
    recovery = out / "resume.pt"
    fields = ("act", "t", "queue", "delay", "hist", "vis", "prev", "startdist", "got", "best")
    first, elapsed = 1, 0.0
    if args.resume:
        previous = json.loads(cfg.read_text())
        for key, val in vars(args).items():
            if (
                key not in ("threads", "resume")
                and previous.get(key, 0.0 if key in ("aim", "placement", "finish") else None) != val
            ):
                raise ValueError(f"Settings changed: {key}")
        st = torch.load(recovery, weights_only=True, map_location="cpu")
        pi.load_state_dict(st["pi"])
        vf.load_state_dict(st["vf"])
        opt.load_state_dict(st["opt"])
        lr = opt.param_groups[0]["lr"]
        env.b.state[:] = st["physics"].numpy()
        for k in fields:
            getattr(env, k)[:] = st[k].numpy()
        rng.bit_generator.state = st["rng"]
        env.rng.bit_generator.state = st["env_rng"]
        torch.set_rng_state(st["torch_rng"])
        if trainer.type == "cuda":
            torch.cuda.set_rng_state(st["cuda_rng"])
        obs, priv = st["obs"], st["priv"]
        first, elapsed = st["update"] + 1, st["elapsed_s"]
        lines = path.read_text().splitlines(True)
        with (out / "restarts.jsonl").open("a") as f:
            print(
                json.dumps(
                    dict(
                        next_update=first,
                        threads=args.threads,
                        discarded_records=lines[first - 1 :],
                    )
                ),
                file=f,
            )
        path.write_text("".join(lines[: first - 1]))
        print("Resuming update", first, flush=True)
    else:
        cfg.write_text(json.dumps(meta, indent=2) + "\n")
        obs, priv = env.observe()
    logs = path.open("a")
    for j in range(first, args.updates + 1):
        level = min(1.0, args.level + (1 - args.level) * (j - 1) / args.ramp)
        sigma = args.noise * (1 - 0.32 * (j - 1) / args.updates)
        infer.load_state_dict(pi.state_dict())
        buf = []
        with torch.no_grad():
            for _ in range(h):
                mu = infer(obs)
                eps = torch.from_numpy(rng.standard_normal(mu.shape, dtype=np.float32))
                action = mu + eps * sigma
                rew, done, stats = env.step(action.numpy(), level, args.kick, args.aim)
                buf.append(
                    (obs, priv, mu, action, torch.from_numpy(rew), torch.from_numpy(done), stats)
                )
                obs, priv = env.observe()
            entries = list(zip(*buf))
            X, P, M, A, R, D = [torch.cat(t).to(trainer) for t in entries[:6]]
            values = vf(torch.cat((P, priv.to(trainer))))[:, 0].view(h + 1, n)
            mask = (~D).float().view(h, n)
            td = R.view(h, n) + 0.985 * values[1:] * mask - values[:-1]
            adv = td.clone()
            for k in range(h - 2, -1, -1):
                adv[k] += 0.985 * 0.95 * mask[k] * adv[k + 1]
            ret = (adv + values[:-1]).flatten()
            adv = (adv.flatten() - adv.mean()) / (adv.std() + 1e-7)
        stats = np.concatenate(entries[6])
        losses = []
        for epoch in range(4):
            for batch in torch.randperm(n * h, device=trainer).split(2048):
                mean = pi(X[batch])
                old = M[batch]
                acts = A[batch]
                delta = ((acts - old).square() - (acts - mean).square()).sum(1) * (0.5 / sigma**2)
                ratio = torch.exp(delta.clamp(-20, 20))
                ga = adv[batch]
                loss = -torch.minimum(ga * ratio, ga * ratio.clamp(0.8, 1.2)).mean()
                bound = (mean.abs() - 1.35).relu().square().mean()
                vloss = (vf(P[batch]).flatten() - ret[batch]).square().mean()
                opt.zero_grad(set_to_none=True)
                (loss + 0.5 * vloss + 0.4 * bound).backward()
                nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
                nn.utils.clip_grad_norm_(vf.parameters(), 2.0)
                opt.step()
                losses.append(
                    torch.stack(
                        (
                            loss.detach(),
                            vloss.detach(),
                            (old - mean.detach()).square().sum(1).mean() * (0.5 / sigma**2),
                        )
                    )
                )
        pl, vl, kl = torch.stack(losses).mean(0).tolist()
        if not np.isfinite(kl):
            raise ValueError("Nonfinite update")
        if kl > 0.028:
            lr = max(1.0e-5, lr * 0.77)
        elif kl < 0.012:
            lr = min(0.001, lr * 1.15)
        opt.param_groups[0]["lr"] = lr
        falls, hits, after, approach, gaze, up, dp, distance, ends, length = stats.sum(0)
        record = dict(
            update=j,
            steps=j * n * h,
            elapsed_s=round(elapsed + time.perf_counter() - start, 3),
            level=level,
            sigma=sigma,
            lr_next=lr,
            policy_loss=pl,
            value_loss=vl,
            kl=kl,
            reward=R.mean().item(),
            falls=int(falls),
            ball_advances=int(hits),
            episodes=int(ends),
            steps_completed=int(length),
            mean_speed_toward_ball=approach / (n * h),
            mean_alignment=gaze / (n * h),
            mean_up=up / (n * h),
            ball_gain_m=dp,
            after_fraction=after / (n * h),
        )
        print(json.dumps(record), file=logs, flush=True)
        if j % 10 == 0 or j == 1:
            print(
                "u%04d %.1fs r %.3f speed %.3f advances %d / %d after %.2f kl %.3f"
                % (
                    j,
                    record["elapsed_s"],
                    record["reward"],
                    record["mean_speed_toward_ball"],
                    hits,
                    ends,
                    record["after_fraction"],
                    kl,
                ),
                flush=True,
            )
        if j % 5 == 0 or j == args.updates:
            snapshot = dict(
                pi=pi.state_dict(),
                vf=vf.state_dict(),
                opt=opt.state_dict(),
                update=j,
                elapsed_s=record["elapsed_s"],
                obs=obs,
                priv=priv,
                physics=torch.from_numpy(env.b.state),
                rng=rng.bit_generator.state,
                env_rng=env.rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if trainer.type == "cuda" else None,
            )
            snapshot.update({k: torch.from_numpy(getattr(env, k)) for k in fields})
            temp = recovery.with_suffix(".part")
            torch.save(snapshot, temp)
            temp.replace(recovery)
        if j % args.save == 0 or j == args.updates:
            torch.save(dict(pi=pi.state_dict(), vf=vf.state_dict(), update=j), out / f"u{j:04d}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--start")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--finish", action="store_true")
    parser.add_argument("--device", default="cpu")
    for k, v in dict(
        seed=7141, envs=512, threads=16, horizon=32, updates=400, save=25, ramp=300
    ).items():
        parser.add_argument("--" + k, type=int, default=v)
    for k, v in dict(kick=1.0, aim=0.0, placement=0.0, level=0.0, noise=0.29, lr=0.00045).items():
        parser.add_argument("--" + k, type=float, default=v)
    run(parser.parse_args())
