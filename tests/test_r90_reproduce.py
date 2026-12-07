"""Reproduction must reject a path that redirects writes into archived outputs."""
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("archive", ("logs", "outputs"))
def test_eval_rejects_output_inside_student_archive(tmp_path, archive):
    alias = tmp_path / "archive"
    alias.symlink_to(ROOT / archive, target_is_directory=True)
    run = subprocess.run(
        ["bash", str(ROOT / "scripts/r90/reproduce_all.sh"), "--eval-only", str(tmp_path),
         str(alias / "reproduction-test")],
        text=True,
        capture_output=True,
    )
    assert run.returncode == 2
    assert "outside both repositories" in run.stderr
