import numpy as np
import matplotlib.pyplot as plt
import math

# 1. High-order HG Mode Function
def hg_mode(m, n, x, y, w0=0.5): 
    norm = np.sqrt(2 / (np.pi * w0**2 * 2**(m+n) * math.factorial(m) * math.factorial(n)))
    
    def hermite(n, val):
        if n == 0: return np.ones_like(val)
        if n == 1: return 2 * val
        h = [np.ones_like(val), 2 * val]
        for i in range(2, n + 1):
            h.append(2 * val * h[i-1] - 2 * (i-1) * h[i-2])
        return h[n]

    term_x = hermite(m, np.sqrt(2)*x/w0) * np.exp(-x**2 / w0**2)
    term_y = hermite(n, np.sqrt(2)*y/w0) * np.exp(-y**2 / w0**2)
    return norm * term_x * term_y

# 2. Define the Square Target Mask
def get_square_mask(X, Y, size=1.2):
    # A square is defined by |x| < size AND |y| < size
    mask = (np.abs(X) < size) & (np.abs(Y) < size)
    return mask.astype(float)

# 3. Setup Grid
res = 400
range_lim = 4
x_vec = np.linspace(-range_lim, range_lim, res)
y_vec = np.linspace(-range_lim, range_lim, res)
X, Y = np.meshgrid(x_vec, y_vec)

# 4. Modal Decomposition for the Square
target = get_square_mask(X, Y)
E_reconstructed = np.zeros_like(X, dtype=complex)

# We use a 10x10 grid of modes. 
# For a square, only EVEN modes (0, 2, 4...) contribute due to symmetry.
max_mode = 18
for m in range(0, max_mode, 2):
    for n in range(0, max_mode, 2):
        mode = hg_mode(m, n, X, Y)
        # Numerical Overlap Integral (The "Derivation" Step)
        coeff = np.sum(target * mode) 
        E_reconstructed += coeff * mode

Intensity = np.abs(E_reconstructed)**2

# 5. Plotting
plt.figure(figsize=(7, 6))
im = plt.pcolormesh(X, Y, Intensity, cmap='viridis', shading='auto')
plt.title(f'Intensity of HG Superposition: Square (Modes up to {max_mode})')
plt.xlabel('x')
plt.ylabel('y')
plt.colorbar(im, label='Intensity')
plt.show()
