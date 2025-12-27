import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Reproducibility
np.random.seed(0)

# Parameters
n = 80
num_steps = 300

# Random complex matrices
A = np.random.randn(n, n) + 1j * np.random.randn(n, n)
B = np.random.randn(n, n) + 1j * np.random.randn(n, n)

# Interpolation
t_values = np.linspace(0, 1, num_steps)

# Precompute eigenvalues
eigs_all = []
for t in t_values:
    M = (1 - t) * A + t * B
    eigs_all.append(np.linalg.eigvals(M))
eigs_all = np.array(eigs_all)

# Figure setup
fig, ax = plt.subplots(figsize=(7, 7))
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("Real part")
ax.set_ylabel("Imaginary part")

# Fixed axis limits
re = eigs_all.real.flatten()
im = eigs_all.imag.flatten()
pad = 0.1
ax.set_xlim(re.min() - pad, re.max() + pad)
ax.set_ylim(im.min() - pad, im.max() + pad)

# Scatter plot (small dots)
scat = ax.scatter([], [], s=0.5, c=[], cmap="viridis", alpha=0.9)

# Time normalization
norm = plt.Normalize(0, 1)

def update(frame):
    # Accumulate eigenvalues up to current frame
    eigs = eigs_all[:frame + 1].reshape(-1)
    t_vals = np.repeat(t_values[:frame + 1], n)

    scat.set_offsets(np.column_stack((eigs.real, eigs.imag)))
    scat.set_array(t_vals)
    scat.set_norm(norm)

    ax.set_title(f"Eigenvalue Flow (t = {t_values[frame]:.3f})")
    return scat

ani = FuncAnimation(
    fig,
    update,
    frames=num_steps,
    interval=40,
    blit=False,
    repeat=False
)

plt.show()
