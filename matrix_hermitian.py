import numpy as np
import matplotlib.pyplot as plt

# Reproducibility
np.random.seed(0)

# Parameters
n = 10
num_steps = 300

# Generate two random Hermitian matrices
X = np.random.randn(n, n) + 1j * np.random.randn(n, n)
A = (X + X.conj().T) / 2

Y = np.random.randn(n, n) + 1j * np.random.randn(n, n)
B = (Y + Y.conj().T) / 2

# Interpolation parameters
t_values = np.linspace(0, 1, num_steps)

# Store eigenvalues
eigs_all = np.zeros((num_steps, n))

for i, t in enumerate(t_values):
    M = (1 - t) * A + t * B
    eigs_all[i] = np.linalg.eigvalsh(M)  # faster + stable for Hermitian

# Plot eigenvalues vs interpolation parameter
plt.figure(figsize=(8, 6))
for k in range(n):
    plt.plot(t_values, eigs_all[:, k], color="black", alpha=0.25, linewidth=0.7)

plt.xlabel("Interpolation parameter t")
plt.ylabel("Eigenvalue")
plt.title("Eigenvalue Flow for Linear Interpolation of Hermitian Matrices")
plt.show()
