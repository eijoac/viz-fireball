import numpy as np
import matplotlib.pyplot as plt

# Reproducibility
np.random.seed(0)

# Parameters
n = 240
num_steps = 300

# Two random complex matrices
A = np.random.randn(n, n) + 1j * np.random.randn(n, n)
B = np.random.randn(n, n) + 1j * np.random.randn(n, n)

# Interpolation parameters
t_values = np.linspace(0, 1, num_steps)

# Compute eigenvalues
eigs_all = []
for t in t_values:
    M = (1 - t) * A + t * B
    eigs_all.append(np.linalg.eigvals(M))
eigs_all = np.array(eigs_all)

# Flatten eigenvalues and assign colors by time
eigs_flat = eigs_all.reshape(-1)
t_flat = np.repeat(t_values, n)

# Plot
fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(
    eigs_flat.real,
    eigs_flat.imag,
    color="goldenrod",
    s=1,
    linewidths=0,
    edgecolors='none',
    alpha=0.5
)


ax.set_aspect("equal", adjustable="box")
ax.axis('off')
ax.spines[:].set_visible(False)
fig.patch.set_facecolor('black')

plt.show()
