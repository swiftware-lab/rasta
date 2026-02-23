import os
import glob
import pandas as pd
import matplotlib.pyplot as plt


def read_pose_csv(path: str):
    df = pd.read_csv(path)
    if not {"x", "y"}.issubset(df.columns):
        raise ValueError(f"{path} missing x/y columns. Columns={list(df.columns)}")
    return df


def visualize_each_csv(data_dir="data"):
    csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csv_files:
        raise RuntimeError(f"No CSV files found in {data_dir}")

    for csv_path in csv_files:
        df = read_pose_csv(csv_path)
        x, y = df["x"].to_numpy(), df["y"].to_numpy()

        plt.figure(figsize=(7, 7))
        plt.plot(x, y, ".", markersize=2, alpha=0.7)
        plt.axis("equal")
        plt.grid(True)
        plt.xlabel("x")
        plt.ylabel("y")
        plt.title(os.path.basename(csv_path) + f"  (N={len(x)})")
        print(f"Showing: {os.path.basename(csv_path)}  N={len(x)}")
        plt.show()


def visualize_by_group(data_dir="data"):
    gt_files = sorted(glob.glob(os.path.join(data_dir, "*_gt.csv")))
    if not gt_files:
        raise RuntimeError(f"No *_gt.csv found in {data_dir}")

    for gt_path in gt_files:
        base = os.path.basename(gt_path).replace("_gt.csv", "")
        n1_path = os.path.join(data_dir, f"{base}_Q.csv")
        n2_path = os.path.join(data_dir, f"{base}_P.csv")

        if not os.path.exists(n1_path) or not os.path.exists(n2_path):
            print(f"Skip {base}: missing noisy files")
            continue

        df_gt = read_pose_csv(gt_path)
        df_n1 = read_pose_csv(n1_path)
        df_n2 = read_pose_csv(n2_path)

        plt.figure(figsize=(5, 5))
        plt.plot(df_gt["x"], df_gt["y"], "-", color = "black", linewidth=1.0, alpha=1.0, label="GT")
        plt.plot(df_n1["x"], df_n1["y"], ".", color = "blue", markersize=5, alpha=0.5, label="Noisy #1")
        plt.plot(df_n2["x"], df_n2["y"], ".", color = "red", markersize=5, alpha=0.5, label="Noisy #2")

        plt.axis("equal")
        plt.grid(True)
        plt.xlabel("x")
        plt.ylabel("y")
        plt.title(f"{base}: GT vs Noisy (N={len(df_gt)})")
        plt.legend()
        print(f"Showing group: {base}")
        plt.show()


if __name__ == "__main__":
    visualize_each_csv("../data")
    visualize_by_group("../data")
