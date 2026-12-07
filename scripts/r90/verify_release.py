"""Check the frozen policy, official episode files and evidence manifest."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]
VERSION = ROOT / "docs/versions/r90"
POLICY = ROOT / "courses/pole-weaving/policies/r90"
SEEDS = list(range(20261103, 20261143))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def without_paths(checkpoint):
    return {key: value for key, value in checkpoint.items() if not key.endswith("_path")}


def official_data(directory):
    report = json.loads((directory / "evaluation.json").read_text())
    with (directory / "evaluation.csv").open() as stream:
        records = list(csv.DictReader(stream))
    episodes = report["episodes"]
    assert len(episodes) == len(records) == 40
    assert [episode["seed"] for episode in episodes] == SEEDS
    assert report["task"] == "pole-weaving" and report["protocol"] == "q1-course-evaluation-v3"
    assert report["config"]["position_jitter_m"] == 0.05 and report["config"]["yaw_jitter_deg"] == 5
    checkpoint = report["checkpoint"]
    assert checkpoint["checkpoint_sha256"] == digest(POLICY / "policy.pt")
    assert checkpoint["policy_source_sha256"] == digest(POLICY / "student_posture.py")
    assert checkpoint["policy_entry"] == "student_posture:load"
    assert Path(checkpoint["checkpoint_path"]).as_posix().endswith("/unpacked_policy/policy.pt")
    assert Path(checkpoint["policy_source_path"]).as_posix().endswith("/unpacked_policy/student_posture.py")
    assert checkpoint["checkpoint_path"].isascii() and checkpoint["policy_source_path"].isascii()
    for record, episode in zip(records, episodes):
        assert set(record) == set(episode)
        assert episode["checkpoint"] == checkpoint and episode["initial_conditions"]["base_case"] == "nominal-01"
        for key, value in episode.items():
            other = record[key]
            if isinstance(value, (list, dict)):
                assert json.loads(other) == value, (episode["seed"], key)
            else:
                assert other == ("" if value is None else str(value)), (episode["seed"], key)
        assert episode["success"] and episode["route_completed"] and episode["poles_correctly_passed"] == 3
        assert not episode["fall"] and not episode["pole_collision"] and episode["failure_reason"] is None
    assert report["task_score_out_of_15"] == 15.0
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, default=VERSION)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    with ZipFile(POLICY / "q1_student_posture.zip") as archive:
        assert sorted(archive.namelist()) == ["policy.pt", "student_posture.py"]
        assert archive.testzip() is None
        for name in archive.namelist():
            assert archive.read(name) == (POLICY / name).read_bytes()
    manifest = json.loads((VERSION / "evidence/lineage.json").read_text())
    for name, expected in manifest["files"].items():
        assert digest(ROOT / name) == expected, name
    assert not manifest["unresolved_parent_links"]
    for entry in manifest["nodes"].values():
        assert digest(ROOT / entry["path"]) == entry["sha256"], entry["path"]
    measured = official_data(args.official)
    if args.previous:
        previous = json.loads(args.previous.read_text())
        for report in (previous, measured):
            report["checkpoint"] = without_paths(report["checkpoint"])
            for episode in report["episodes"]:
                episode["checkpoint"] = without_paths(episode["checkpoint"])
        assert previous == measured, "Official metrics or metadata changed beyond file paths"
    calibration = json.loads((ROOT / "outputs/reference-posture-1205/ankle-calibration-r86/training.json").read_text())
    independent = [json.loads((VERSION / f"evidence/{filename}.json").read_text())
                   for filename in ("r90-independent24", "r90-new-starts24")]
    seed_groups = [set(SEEDS), set(calibration["source"]["seeds"]), *({r["seed"] for r in data} for data in independent)]
    assert all(not seeds & earlier for i, seeds in enumerate(seed_groups) for earlier in seed_groups[:i])
    assert all(len(results) == 24 and all(row["success"] for row in results) for results in independent)
    assert not (ROOT / "logs/q1-pole-weaving").exists()
    assert (ROOT / "logs/historical-warmup/b2400").is_dir()
    assert (ROOT / "logs/r90-no-warmup/physics-c4/development.jsonl").is_file()
    print(f"Validated {len(manifest['files'])} archived file hashes, {len(manifest['nodes'])} model nodes, and 40 matched JSON/CSV episodes.")
    if args.previous:
        print("The complete official report matches the previous result after removing path metadata.")


if __name__ == "__main__":
    main()
