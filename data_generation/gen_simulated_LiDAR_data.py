import numpy as np
from pathlib import Path
import csv

# rotation matrix 2D -> 2x2
def rot2(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s],
                     [s,  c]], dtype=np.float64)
#
def cross2(a, b):
    return a[0]*b[1] - a[1]*b[0]

def ray_segment_intersection(ray_o, ray_d, p0, p1, eps=1e-12):
    v = p1 - p0
    denom = cross2(ray_d, v)
    if abs(denom) < eps:
        return None
    w = p0 - ray_o
    t = cross2(w, v) / denom
    u = cross2(w, ray_d) / denom
    if t >= 0.0 and 0.0 <= u <= 1.0:
        return t
    return None

def cast_scan(pose_xytheta, segments, angles, max_range):
    x, y, th = pose_xytheta
    R = rot2(th)
    o = np.array([x, y], dtype=np.float64)

    ranges = np.full(len(angles), max_range, dtype=np.float64)
    for i, a in enumerate(angles):
        d_l = np.array([np.cos(a), np.sin(a)], dtype=np.float64)
        d_w = R @ d_l

        best = None
        for (p0, p1) in segments:
            t = ray_segment_intersection(o, d_w, p0, p1)
            if t is None:
                continue
            if t <= max_range and (best is None or t < best):
                best = t
        if best is not None:
            ranges[i] = best
    return ranges

# Scenes 3 groups
def scene_corner_90():
    segs = []
    def add(p0, p1):
        segs.append((np.array(p0, dtype=np.float64), np.array(p1, dtype=np.float64)))
    # Wall along +x axis and +y axis
    add((0.0, 0.0), (10.0, 0.0))
    add((0.0, 0.0), (0.0, 10.0))
    return segs

def scene_semicircle(radius=6.0, n_segments=60):
    segs = []
    thetas = np.linspace(0.0, np.pi, n_segments + 1)
    pts = np.stack([radius*np.cos(thetas), radius*np.sin(thetas)], axis=1)
    for i in range(n_segments):
        p0 = pts[i]
        p1 = pts[i+1]
        segs.append((p0.astype(np.float64), p1.astype(np.float64)))
    return segs

def scene_irregular(seed=1):
    rng = np.random.default_rng(seed)
    # Create a polyline that wiggles in y as x increases
    xs = np.linspace(-6, 6, 10)
    ys = rng.uniform(-2.5, 2.5, size=len(xs))
    pts = np.stack([xs, ys], axis=1)

    segs = []
    for i in range(len(pts)-1):
        segs.append((pts[i].astype(np.float64), pts[i+1].astype(np.float64)))
    return segs

# Trajectory: continuous GT + downsampled LiDAR frames
def make_gt_trajectory(T=30.0, gt_dt=0.01):
    t = np.arange(0.0, T + 1e-12, gt_dt)
    # smooth-ish motion
    x = -4.0 + 0.25 * t                  # constant forward
    y =  0.8 * np.sin(0.35 * t)          # lateral oscillation
    theta = 0.25 * np.sin(0.2 * t)       # heading oscillation
    poses = np.stack([x, y, theta], axis=1)
    return t, poses

def downsample_lidar_frames(t_gt, poses_gt, lidar_dt=0.2):
    t_frames = np.arange(t_gt[0], t_gt[-1] + 1e-12, lidar_dt)
    idx = np.searchsorted(t_gt, t_frames)
    idx = np.clip(idx, 0, len(t_gt)-1)
    return t_frames, poses_gt[idx]

# Noise model on LiDAR true
def apply_noise(r_true, rng, max_range,
                sigma=0.05,
                dropout_prob=0.05,
                outlier_prob=0.03,
                outlier_min=0.2,
                outlier_max=0.8):
    r = r_true.copy()

    # 1) Gaussian noise on valid hits
    hit = r < (max_range * 0.999)
    r[hit] += rng.normal(0.0, sigma, size=np.count_nonzero(hit))

    # 2) dropout -> max_range
    drop = rng.random(r.shape) < dropout_prob
    r[drop] = max_range

    # 3) physically-plausible outliers (around true hit)
    out = rng.random(r.shape) < outlier_prob
    out = out & hit

    num_out = np.count_nonzero(out)
    if num_out > 0:
        delta = rng.uniform(outlier_min, outlier_max, size=num_out)
        sign = rng.choice([-1.0, 1.0], size=num_out)
        r[out] = r_true[out] + sign * delta

    # 4) clamp
    r = np.clip(r, 0.0, max_range)
    return r


# Saving
def save_gt_csv(path, t_gt, poses_gt):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "x", "y", "theta"])
        for ti, (x, y, th) in zip(t_gt, poses_gt):
            w.writerow([float(ti), float(x), float(y), float(th)])

def save_lidar_csv(path, t_frames, poses_frames, angle_min, angle_inc, max_range, ranges_all):
    F, N = ranges_all.shape
    header = ["frame", "t", "x", "y", "theta", "angle_min", "angle_inc", "max_range"]
    header += [f"r{i}" for i in range(N)]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for fi in range(F):
            x, y, th = poses_frames[fi]
            row = [fi, float(t_frames[fi]), float(x), float(y), float(th),
                   float(angle_min), float(angle_inc), float(max_range)]
            row += [float(v) for v in ranges_all[fi]]
            w.writerow(row)

# Main generation
def generate_scene(name, segments, out_dir, *,
                   T=30.0, gt_dt=0.01, lidar_dt=0.2,
                   num_beams=361, angle_min=-np.pi/2, fov=np.pi, max_range=10.0,
                   noise_seed=0):
    angle_inc = fov / (num_beams - 1)
    angles = angle_min + np.arange(num_beams) * angle_inc

    # 1) GT (continuous)
    t_gt, poses_gt = make_gt_trajectory(T=T, gt_dt=gt_dt)

    # 2) LiDAR frames (downsampled from GT)
    t_frames, poses_frames = downsample_lidar_frames(t_gt, poses_gt, lidar_dt=lidar_dt)

    # Cast true and noisy scans
    F = len(t_frames)
    ranges_true = np.zeros((F, num_beams), dtype=np.float64)
    ranges_noisy = np.zeros((F, num_beams), dtype=np.float64)
    rng = np.random.default_rng(noise_seed)

    for i in range(F):

        r_true = cast_scan(poses_frames[i], segments, angles, max_range)
        r_noisy = apply_noise(r_true, rng, max_range)
        ranges_true[i] = r_true
        ranges_noisy[i] = r_noisy

    # Save ONLY 3 files
    save_gt_csv(out_dir / f"{name}_gt.csv", t_gt, poses_gt)
    save_lidar_csv(out_dir / f"{name}_lidar_true.csv", t_frames, poses_frames,
                   angle_min, angle_inc, max_range, ranges_true)
    save_lidar_csv(out_dir / f"{name}_lidar_noisy.csv", t_frames, poses_frames,
                   angle_min, angle_inc, max_range, ranges_noisy)

    print(f"[{name}] wrote:")
    print(" -", out_dir / f"{name}_gt.csv")
    print(" -", out_dir / f"{name}_lidar_true.csv")
    print(" -", out_dir / f"{name}_lidar_noisy.csv")

def main():
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 3 scenes (each -> 3 files)
    generate_scene("linear_wall_1", scene_corner_90(), out_dir, noise_seed=4598)
    generate_scene("semicircle_1", scene_semicircle(radius=6.0, n_segments=80), out_dir, noise_seed=1102)
    generate_scene("random_wall_1", scene_irregular(seed=13), out_dir, noise_seed=2479)

    generate_scene("linear_wall_2", scene_corner_90(), out_dir, noise_seed=7850)
    generate_scene("semicircle_2", scene_semicircle(radius=6.0, n_segments=80), out_dir, noise_seed=4356)
    generate_scene("random_wall_2", scene_irregular(seed=13), out_dir, noise_seed=6693)

if __name__ == "__main__":
    main()
