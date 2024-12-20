import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

def calculate_accuracy(data):
    accuracy = np.log10(data["primal_feasibility"].replace(0, np.nan))
    return accuracy.fillna(0)

csv_file = "final_log.csv"
df = pd.read_csv(csv_file)
df = df[df["Solver Name"] != "OSQP"]

df["Memory (KB)"] = df["Memory Usage (bytes)"] / 1024

df["Accuracy (log10)"] = calculate_accuracy(df)

df["Time (s)"] = df["Total Time (sec)"]

converged = df[df["Converged"] == True]
not_converged = df[df["Converged"] == False]

x_c = converged["Accuracy (log10)"]
y_c = converged["Memory (KB)"]
z_c = converged["Time (s)"]

xyz_c = np.vstack([x_c, y_c, z_c])
density_c = gaussian_kde(xyz_c)(xyz_c)

x_nc = not_converged["Accuracy (log10)"]
y_nc = not_converged["Memory (KB)"]
z_nc = not_converged["Time (s)"]

fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')

scatter = ax.scatter(x_c, y_c, z_c, c=density_c, cmap="plasma", s=50, alpha=0.8, label="Converged")

scatter_nc = ax.scatter(x_nc, y_nc, z_nc, c="black", s=50, alpha=0.8, label="Not Converged")

ax.set_ylabel("Memory (KB)")
ax.set_xlabel("Accuracy (log10)")
ax.set_zlabel("Time (s)")
ax.legend(loc="upper right")

cbar = plt.colorbar(scatter, ax=ax, pad=0.1, aspect=20)
cbar.set_label("Density")

output_file = "plot_05.png"
plt.savefig(output_file, dpi=300, bbox_inches="tight", pad_inches=0.3)
print(f"Plot saved as {output_file}")
