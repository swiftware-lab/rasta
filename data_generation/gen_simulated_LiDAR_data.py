import csv
from pathlib import Path
import numpy as np


# ---------- Trajectories (3 groups / scenes) ----------
def traj_linear_wall(t: np.ndarray) -> np.ndarray:
    """
    Smooth-ish motion, similar to your previous one.
    Returns poses: [x, y, theta] for each t.
    """
    x = -4.0 + 0.25 * t
    y = 0.8 * np.sin(0.35 * t)
    theta = 0.25 * np.sin(0.2 * t)
    return np.stack([x, y, theta], axis=1)


def traj_semicircle(t: np.ndarray) -> np.ndarray:
    """
    A curved trajectory (not the environment semicircle; just a different motion).
    """
    # slowly sweeping angle
    ang = 0.12 * t
    r = 3.5 + 0.3 * np.sin(0.15 * t)
    x = r * np.cos(ang)
    y = r * np.sin(ang)
    theta = ang + 0.2 * np.sin(0.1 * t)
    return np.stack([x, y, theta], axis=1)


def traj_random_wiggle(t: np.ndarray, seed: int = 13) -> np.ndarray:
    """
    Random-ish but smooth-ish wiggle using filtered noise.
    """
    rng = np.random.default_rng(seed)
    base_x = -5.0 + 0.28 * t

    # Smooth noise via cumulative sum + normalization
    n = len(t)
    eps = rng.normal(0.0, 1.0, size=n)
    smooth = np.cumsum(eps)
    smooth = (smooth - smooth.mean()) / (smooth.std() + 1e-12)

    y = 0.7 * np.tanh(0.5 * smooth)  # bounded wiggle
    theta = 0.15 * np.sin(0.25 * t) + 0.05 * smooth
    x = base_x + 0.2 * np.sin(0.1 * t)

    return np.stack([x, y, theta], axis=1)


# ---------- Noise model (Gaussian + Outlier) ----------
def apply_noise_xy(
        poses: np.ndarray,
        rng: np.random.Generator,
        *,
        gauss_prob: float,
        gauss_sigma: float,
        outlier_prob: float,
        outlier_min: float,
        outlier_max: float,
) -> np.ndarray:
    """
    Apply noise to x/y only. theta kept unchanged.

    - Gaussian noise: with probability gauss_prob, add N(0, sigma) to x and y.
    - Outlier noise: with probability outlier_prob, add a big random displacement
      with random direction and magnitude in [outlier_min, outlier_max].
    Outlier is applied first; gaussian is applied on non-outlier points (so outliers stay obvious).
    """
    noisy = poses.copy()
    n = noisy.shape[0]

    # choose outliers
    out_mask = rng.random(n) < outlier_prob
    num_out = int(out_mask.sum())
    if num_out > 0:
        mag = rng.uniform(outlier_min, outlier_max, size=num_out)
        ang = rng.uniform(-np.pi, np.pi, size=num_out)
        dx = mag * np.cos(ang)
        dy = mag * np.sin(ang)
        noisy[out_mask, 0] += dx
        noisy[out_mask, 1] += dy

    # gaussian on non-outliers
    gauss_mask = (rng.random(n) < gauss_prob) & (~out_mask)
    num_g = int(gauss_mask.sum())
    if num_g > 0:
        noisy[gauss_mask, 0] += rng.normal(0.0, gauss_sigma, size=num_g)
        noisy[gauss_mask, 1] += rng.normal(0.0, gauss_sigma, size=num_g)

    return noisy


def apply_R_t(poses, dtheta, tx, ty):
    c, s = np.cos(dtheta), np.sin(dtheta)

    x = poses[:, 0]
    y = poses[:, 1]

    # rotate + translate
    x_new = c * x - s * y + tx
    y_new = s * x + c * y + ty

    out = poses.copy()
    out[:, 0] = x_new
    out[:, 1] = y_new
    out[:, 2] = poses[:, 2] + dtheta

    return out


# ---------- CSV writing ----------
def save_pose_csv(path: Path, t: np.ndarray, poses: np.ndarray) -> None:
    """
    CSV columns: t, x, y, theta
    Overwrites existing file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "x", "y", "theta"])
        for ti, (x, y, th) in zip(t, poses):
            w.writerow([float(ti), float(x), float(y), float(th)])


# ---------- Main generation ----------
def generate_group(
        name: str,
        traj_fn,
        out_dir: Path,
        *,
        T: float,
        dt: float,
        noise_seed_1: int,
        noise_seed_2: int,
        gauss_prob: float,
        gauss_sigma: float,
        outlier_prob: float,
        outlier_min: float,
        outlier_max: float,
        rotation: float,
        translation_x: float,
        translation_y: float
):
    t = np.arange(0.0, T + 1e-12, dt)
    gt = traj_fn(t)

    # Noisy #1
    rng1 = np.random.default_rng(noise_seed_1)
    noisy1 = apply_noise_xy(
        gt, rng1,
        gauss_prob=gauss_prob, gauss_sigma=gauss_sigma,
        outlier_prob=outlier_prob, outlier_min=outlier_min, outlier_max=outlier_max,
    )

    # Noisy #2 (same params, different seed)
    rng2 = np.random.default_rng(noise_seed_2)
    noisy2 = apply_noise_xy(
        gt, rng2,
        gauss_prob=gauss_prob, gauss_sigma=gauss_sigma,
        outlier_prob=outlier_prob, outlier_min=outlier_min, outlier_max=outlier_max,
    )
    noisy2 = apply_R_t(noisy2, dtheta=rotation, tx=translation_x, ty=translation_y)

    save_pose_csv(out_dir / f"{name}_gt.csv", t, gt)
    save_pose_csv(out_dir / f"{name}_Q.csv", t, noisy1)
    save_pose_csv(out_dir / f"{name}_P.csv", t, noisy2)

    print(f"[{name}] wrote 3 files:")
    print(" -", out_dir / f"{name}_gt.csv")
    print(" -", out_dir / f"{name}_Q.csv")
    print(" -", out_dir / f"{name}_P.csv")


def main():
    # Output directory: <project_root>/data
    out_dir = Path(__file__).resolve().parent.parent / "data"

    # --- Global controls (you can tune these) ---
    T = 30.0
    dt = 0.01  # continuous points (30s / 0.01 = ~3001 rows)

    # Two noise types (independent concepts)
    gauss_prob = 0.30      # "Gaussian percent": 30% points get small noise
    gauss_sigma = 0.01     # "Gaussian strength": std dev on x,y (meters)

    outlier_prob = 0.02    # "Outlier percent": 3% points become obvious outliers
    outlier_min = 0.10     # "Outlier strength range": displacement magnitude
    outlier_max = 0.30

    # --- 3 groups (3 scenes) × (gt, noisy1, noisy2) ---
    generate_group(
        "linear_wall",
        traj_linear_wall,
        out_dir,
        T=T, dt=dt,
        noise_seed_1=4598, noise_seed_2=7850,
        gauss_prob=gauss_prob, gauss_sigma=gauss_sigma,
        outlier_prob=outlier_prob, outlier_min=outlier_min, outlier_max=outlier_max,
        rotation=np.pi/4, translation_x=1.0, translation_y=1.0
    )

    generate_group(
        "semicircle",
        traj_semicircle,
        out_dir,
        T=T, dt=dt,
        noise_seed_1=1102, noise_seed_2=4356,
        gauss_prob=gauss_prob, gauss_sigma=gauss_sigma,
        outlier_prob=outlier_prob, outlier_min=outlier_min, outlier_max=outlier_max,
        rotation=np.pi/-4, translation_x=-1.0, translation_y=-1.0
    )

    generate_group(
        "random_wall",
        lambda tt: traj_random_wiggle(tt, seed=13),
        out_dir,
        T=T, dt=dt,
        noise_seed_1=2479, noise_seed_2=6693,
        gauss_prob=gauss_prob, gauss_sigma=gauss_sigma,
        outlier_prob=outlier_prob, outlier_min=outlier_min, outlier_max=outlier_max,
        rotation=np.pi/3, translation_x=1.0, translation_y=-1.0
    )


if __name__ == "__main__":
    main()
