# Q1 soccer kicking

Run from the root of the Q1 course repository at a16664cc with the pinned SuperMimic submodule initialized. Use Python 3.11, the course dependencies and an editable installation (python -m pip install --no-deps -e .). No teacher download or reference clips are needed.

## Commands

- Interface and split checks: `python -m pytest -q kicking/test_contract.py`
- Full training, validation, freeze and comparison: `bash kicking/reproduce.sh logs/reproduction` (fresh directory).
- Evaluate a supplied actor: `python -m course_evaluation --task kicking --checkpoint /path/to/kicking.pt --output logs/check/kicking.json`
- Audit its reports: `python -m kicking.audit logs/check/kicking.json --checkpoint /path/to/kicking.pt`

The shell script is a readable command list. If training is interrupted, repeat just the interrupted train command with --resume, then continue with subsequent lines. The latest resume.pt holds physics state, input buffers, optimizer and random streams, not the course submission format. Do not restart training in a directory with completed selection results.

## Implementation

- sim.py: custom native batched rollouts, causal sensor noise and delay, bounded joint targets, curriculum and training-only rewards. The 1.2 cm movement flag is not an evaluation label.
- train.py: PPO with asymmetric critic and step-level exploration. The JSONL record is one update, not one episode: an advance can occur in a different update from termination.
- policy.py: causal 77-feature leg controller and a function-preserving embedding inside the course student format. All exported tensors start at zero before inserting the sparse feature map and learned parameters.
- validate.py and freeze.py: fixed 12-case validation and selection; the public benchmark is not called until selection finishes. No-ball masks only the three history channels that summarize ball detection.
- placement.py: evaluate the Aim parent and five goal-line refinements on a second fixed 48-case suite. Then compare the two parents and three longer-horizon candidates on a disjoint 48-case validation bank. Rank by course score, then fewer falls and faster successful completion. The projection and line-crossing rewards are training-only. The two earlier public scores were already known before the follow-up experiments; neither public plan nor results are inputs to training or ranking. After any interrupted validation, repeat that candidate command with unchanged weights to continue at the next unrecorded case. This continuation does not apply to public evaluation.
- audit.py and film.py: check the score, records and checkpoint identity; reproduce uncut video from the course episode function. Rendering uses EGL, Pillow, DejaVu Sans and imageio-ffmpeg.
- The course model, bounded PD controller, student loader, scoring protocol and success conditions are unmodified. The only weights consumed by the aiming branch are the locally learned Drive actor and critic at update 240.

Primary algorithm references: Schulman et al., Proximal Policy Optimization Algorithms (2017), https://arxiv.org/abs/1707.06347; High-Dimensional Continuous Control Using Generalized Advantage Estimation (2016), https://arxiv.org/abs/1506.02438.
