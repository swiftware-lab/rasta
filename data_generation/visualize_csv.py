import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def rot2(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s],
                     [s,  c]], dtype=np.float64)

def scan_to_xy(angle_min, angle_inc, ranges, max_range,
               min_range=0.05):
    N = len(ranges)
    angles = angle_min + np.arange(N) * angle_inc
    ranges = np.asarray(ranges, dtype=np.float64)

    valid = np.isfinite(ranges) & (ranges > min_range) & (ranges < max_range*0.999)
    r = ranges[valid]
    a = angles[valid]

    xs = r * np.cos(a)
    ys = r * np.sin(a)
    return xs, ys

def transform_to_world(xs, ys, pose):
    x, y, th = pose
    P = np.stack([xs, ys], axis=1)
    Pw = (P @ rot2(th).T) + np.array([x, y])
    return Pw[:, 0], Pw[:, 1]

# Load one frame (one CSV row)
def load_lidar_frame(csv_path: Path, frame_idx: int):
    with csv_path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)

        idx = {name: i for i, name in enumerate(header)}

        for row in reader:
            if int(row[idx["frame"]]) == frame_idx:
                x = float(row[idx["x"]])
                y = float(row[idx["y"]])
                th = float(row[idx["theta"]])
                angle_min = float(row[idx["angle_min"]])
                angle_inc = float(row[idx["angle_inc"]])
                max_range = float(row[idx["max_range"]])

                # ranges start after max_range
                r_start = idx["max_range"] + 1
                ranges = np.array(list(map(float, row[r_start:])),
                                  dtype=np.float64)
                return (x, y, th), angle_min, angle_inc, max_range, ranges

    raise RuntimeError(f"Frame {frame_idx} not found in {csv_path}")

def plot_frame(csv_path, frame_idx=0, world=True):
    pose, angle_min, angle_inc, max_range, ranges = load_lidar_frame(csv_path, frame_idx)
    xs, ys = scan_to_xy(angle_min, angle_inc, ranges, max_range)

    plt.figure()
    if world:
        X, Y = transform_to_world(xs, ys, pose)
        plt.scatter(X, Y, s=3, label="LiDAR points (world)")
        plt.scatter([pose[0]], [pose[1]], s=40, label="robot")
        plt.arrow(pose[0], pose[1],
                  0.5*np.cos(pose[2]), 0.5*np.sin(pose[2]),
                  width=0.02)
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.title(f"{csv_path.name} | frame {frame_idx} (world)")
    else:
        plt.scatter(xs, ys, s=3, label="LiDAR points (lidar frame)")
        plt.xlabel("x (m)")
        plt.ylabel("y (m)")
        plt.title(f"{csv_path.name} | frame {frame_idx} (lidar frame)")

    plt.axis("equal")
    plt.legend()
    plt.show()

def main():
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"

    frame_idx = 0
    world = True

    csv_files = sorted(data_dir.glob("*_lidar_*.csv"))

    if not csv_files:
        raise RuntimeError(f"No lidar csv found in {data_dir}")

    for csv_path in csv_files:
        print(f"\nVisualizing: {csv_path.name}")
        plot_frame(csv_path, frame_idx=frame_idx, world=world)

if __name__ == "__main__":
    main()
