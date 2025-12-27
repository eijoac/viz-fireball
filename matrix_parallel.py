import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor

import os

# Limit the number of threads for linear algebra libraries to avoid oversubscription
# https://stackoverflow.com/questions/30791550/limit-number-of-threads-in-numpy
os.environ["OMP_NUM_THREADS"] = "1" # export OMP_NUM_THREADS=4
os.environ["OPENBLAS_NUM_THREADS"] = "1" # export OPENBLAS_NUM_THREADS=4 
os.environ["MKL_NUM_THREADS"] = "1" # export MKL_NUM_THREADS=6
os.environ["VECLIB_MAXIMUM_THREADS"] = "1" # export VECLIB_MAXIMUM_THREADS=4
os.environ["NUMEXPR_NUM_THREADS"] = "1" # export NUMEXPR_NUM_THREADS=6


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

# Function to compute eigenvalues for a single t
def compute_eigs(t):
    M = (1 - t) * A + t * B
    return np.linalg.eigvals(M)

if __name__ == '__main__':
    # Parallel computation
    # Probably not much speedup for small matrices as the np.linalg.eigvals() is parallelized internally
    with ProcessPoolExecutor() as executor:
        eigs_all = list(executor.map(compute_eigs, t_values))

    eigs_all = np.array(eigs_all)

    # Flatten eigenvalues and assign colors by time
    eigs_flat = eigs_all.reshape(-1)
    t_flat = np.repeat(t_values, n)

    # Plot
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(
        eigs_flat.real,
        eigs_flat.imag,
        c=t_flat,
        s=1,
        linewidths=0,
        edgecolors='none',
        cmap="viridis",
        alpha=0.5
    )

    # plt.axhline(0)
    # plt.axvline(0)
    plt.xlabel("Real part")
    plt.ylabel("Imaginary part")
    plt.title("Eigenvalue Flow Under Linear Interpolation (colored by t)")
    plt.gca().set_aspect("equal", adjustable="box")
    # plt.colorbar(label="Interpolation parameter t")
    plt.show()
