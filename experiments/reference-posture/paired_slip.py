"""Compare matched turn starts, retaining incomplete routes in the completion count."""
import argparse
from pathlib import Path

import numpy as np

from rank import score
from screen import OUT, atomic_json, digest
from search import read


def compare(base_path, path):
    base, trial = read(base_path)["rows"], read(path)["rows"]
    assert base and [r["seed"] for r in base] == [r["seed"] for r in trial]
    assert all(a["xy"] == b["xy"] and a["yaw"] == b["yaw"] for a,b in zip(base,trial))
    paired = [(a,b) for a,b in zip(base,trial) if a["completed"] and b["completed"]]
    summary = dict(count=len(trial), completed=sum(r["completed"] for r in trial), paired=len(paired))
    for phase,metric in (("all","slip"),("sustained","slip_mean_m_s"),("continuous","slip_mean_m_s"),("reloading","slip_mean_m_s"),("touchdown","slip_mean_m_s"),("liftoff","slip_mean_m_s")):
        def value(row):
            if phase in ("continuous","reloading"):
                return row["phases"]["sustained_continuity"][phase][metric]
            return row[metric] if phase == "all" else row["phases"][phase][metric]
        if paired:
            old,new = np.array([(value(a),value(b)) for a,b in paired]).T
            delta = new-old
            summary[phase] = dict(parent=float(old.mean()), candidate=float(new.mean()),
                                  delta=float(delta.mean()), improved=int((delta<0).sum()))
    return summary


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("heads",type=Path,nargs="+")
    p.add_argument("--first-seed",type=int,default=681501)
    p.add_argument("--count",type=int,default=8)
    p.add_argument("--case",choices=("left_turn","right_turn"),default="left_turn")
    p.add_argument("--baseline",type=Path,default=OUT/"contact-blend/43.pt")
    args=p.parse_args()
    baseline=args.baseline.resolve()
    def rows_path(head):
        prefix="right-turn-starts" if args.case=="right_turn" else "turn-starts"
        return head.parent/f"{prefix}-{head.stem}-{args.first_seed}-{args.count}"/"paired.json"
    for head in args.heads:
        assert read(rows_path(head))["head_sha256"]==digest(head)
        assert read(rows_path(baseline))["head_sha256"]==digest(baseline)
        summary=compare(rows_path(baseline),rows_path(head))
        summary["fixed"]=score(head.parent/f"eval-{head.stem.removesuffix('-policy')}")
        summary["baseline_sha256"]=digest(baseline)
        filename="comparison.json" if baseline==(OUT/"contact-blend/43.pt").resolve() else f"comparison-{summary['baseline_sha256'][:12]}.json"
        atomic_json(rows_path(head).with_name(filename),summary)
        print(head.parent.name,head.stem,summary)
