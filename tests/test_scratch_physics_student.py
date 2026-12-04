"""Public-observation conventions used by the learned feedback policies."""
import torch

from pole_task.physics_student import TrackingResidualActor, horizontal_velocity, overlapping_goal_velocity


def test_stationary_poles_measure_pelvis_translation_and_padded_start():
    h = torch.zeros(1, 10, 78)
    h[..., 49] = -1.
    h[..., 72:78] = torch.tensor([1., .3, 3., .3, 5., .3])
    for i in range(10):
        h[:, i, [72, 74, 76]] -= .01*i
    v = horizontal_velocity(h, torch.zeros(1, 3))
    torch.testing.assert_close(v, torch.tensor([[.5, 0., 0.]]), atol=1e-5, rtol=0)
    ref = torch.tensor([[.7, .1, -.1]])
    torch.testing.assert_close(horizontal_velocity(h[:, :1].expand_as(h), ref), ref)


def test_velocity_from_shared_reference_is_in_current_body_frame():
    old = torch.zeros(1, 10, 57)
    new = torch.zeros_like(old)
    old[:, 1, :3] = torch.tensor([.12, .05, -.01])
    old[:, 1, 3] = 1.
    # Current body is yawed 90 degrees relative to the previous body/target.
    new[:, 0, 3] = 2**-.5
    new[:, 0, 6] = -2**-.5
    new[:, 0, :3] = torch.tensor([.04, -.10, -.01])
    torch.testing.assert_close(overlapping_goal_velocity(old, new), torch.tensor([[.5, -1., 0.]]))


def test_residual_student_reloads_and_keeps_visible_upper_body_target():
    h = torch.zeros(1, 10, 78)
    g = torch.randn(1, 570)
    actor = TrackingResidualActor(goal_velocity=True)
    actor.enable_standardization()
    restored = TrackingResidualActor(goal_velocity=True)
    restored.enable_standardization()
    restored.load_state_dict(actor.state_dict(), strict=True)
    result = restored(h, g)
    torch.testing.assert_close(result, actor(h, g))
    assert result.shape == (1, 22) and result.abs().max() <= 1
    torch.testing.assert_close(result[:, 12:], (2*g[:, 19:29]).clamp(-1, 1))
    restored(h, g+.1)
    restored.reset()
    torch.testing.assert_close(restored(h, g), result)


def test_training_slip_uses_force_weights_and_ignores_unloaded_feet(monkeypatch):
    from pathlib import Path
    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/scratch-physics"))
    from ppo import loaded_slip

    sensors = np.zeros((2, 10, 32))
    sensors[0, :, 24:26] = [12., 3.]
    sensors[:, :, 0] = np.arange(10) * .002 * .1
    sensors[:, :, 12] = np.arange(10) * .002
    speed, fraction = loaded_slip(sensors, .002)
    np.testing.assert_allclose(speed, [.08, 0.])
    np.testing.assert_allclose(fraction, [1., 0.])


def test_start_offset_moves_root_in_world_frame_and_preserves_other_joints(monkeypatch):
    from pathlib import Path
    import numpy as np
    from scipy.spatial.transform import Rotation
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/scratch-physics"))
    from start_offset import draw_offsets, offset_pose

    xy, yaw = draw_offsets(np.random.default_rng(4000), 8)
    assert np.all(np.linalg.norm(xy, axis=1) <= .05) and np.all(np.abs(yaw) <= 5.)
    q = np.zeros((8, 29))
    original = Rotation.from_euler("xy", [35., 12.], degrees=True)
    q[:, 3:7] = np.roll(original.as_quat(), 1)
    q[:, 2] = .42
    q[:, 7:] = .2
    offset_pose(q, xy, yaw)
    expected = Rotation.from_euler("z", yaw[:, None], degrees=True) * original
    np.testing.assert_allclose(q[:, :2], xy)
    np.testing.assert_allclose(q[:, 3:7], np.roll(expected.as_quat(), 1, axis=-1))
    np.testing.assert_equal(q[:, 2], .42)
    np.testing.assert_equal(q[:, 7:], .2)
