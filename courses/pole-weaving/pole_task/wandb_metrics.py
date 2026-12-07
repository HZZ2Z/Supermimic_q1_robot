"""Scalar history for the source trainer's optional W&B run."""
import math


def training_scalars(metrics):
    values = {}

    def put(key, value):
        if isinstance(value, (float, int)) and math.isfinite(value):
            values[key] = value

    for key, value in metrics.items():
        put(f"train/{key}", value)
    for case, report in metrics.get("evaluation", {}).items():
        for key in ("route_success", "fall", "pole_collision", "root_xy_rmse_m",
                    "foot_slip_mean_m_s", "foot_slip_fraction", "arm_velocity_worst_nrmse",
                    "arm_velocity_nrmse", "arm_pitch_still_fraction", "arm_pitch_amplitude_ratio",
                    "arm_pitch_velocity_correlation", "arm_leg_error", "upper_arm_extra10_fraction"):
            value = report.get(key)
            path = f"eval/{case}/{key}"
            if isinstance(value, list) and len(value) == 2:
                for side, item in zip(("left", "right"), value):
                    put(f"{path}/{side}", item)
            else:
                put(path, value)
    return values
