# https://x.com/S_Conradi/status/2004277011204940276
# https://x.com/SuryaGanguli/status/2004663031444492651
import numpy as np
import matplotlib.pyplot as plt

# Reproducibility
np.random.seed(0)

# Parameters
n = 80                  # matrix size (large but manageable)
num_steps = 300         # interpolation steps

# Two random complex matrices
A = np.random.randn(n, n) + 1j * np.random.randn(n, n)
B = np.random.randn(n, n) + 1j * np.random.randn(n, n)

# Interpolation parameters
t_values = np.linspace(0, 1, num_steps)

# Store eigenvalues
eigs_all = []

for t in t_values:
    M = (1 - t) * A + t * B
    eigs = np.linalg.eigvals(M)
    eigs_all.append(eigs)

eigs_all = np.array(eigs_all)

# Plot eigenvalues in the complex plane
plt.figure(figsize=(7, 7))
for eigs in eigs_all:
    plt.scatter(eigs.real, eigs.imag, s=1, alpha=0.15, color="goldenrod")

# plt.axhline(0)
# plt.axvline(0)
plt.xlabel("Real part")
plt.ylabel("Imaginary part")
plt.title("Eigenvalue Flow Under Linear Interpolation")
plt.gca().set_aspect("equal", adjustable="box")
plt.show()
