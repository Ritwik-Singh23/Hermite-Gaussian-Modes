import numpy as np
import matplotlib.pyplot as plt
import math

# 1. Improved HG Mode function with very small waist for high-res
def hg_mode(m, n, x, y, w0=0.4): 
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

# 2. Define the "Target" - This is a Triangle mask
def get_triangle_mask(X, Y, size=1.5):
    # Equilateral triangle math
    mask = (Y > -size/2) & (Y < -np.sqrt(3)*X + size) & (Y < np.sqrt(3)*X + size)
    return mask.astype(float)

# 3. Setup Grid
res = 400
range_lim = 4
x_vec = np.linspace(-range_lim, range_lim, res)
y_vec = np.linspace(-range_lim, range_lim, res)
X, Y = np.meshgrid(x_vec, y_vec)

# 4. Modal Decomposition (The "Derivation" in action)
# We calculate coefficients by projecting the target onto the modes
target = get_triangle_mask(X, Y)
E_reconstructed = np.zeros_like(X, dtype=complex)

max_mode = 15 # Higher = Sharper. Your screenshot looks like index 8-10.
for m in range(max_mode):
    for n in range(max_mode):
        mode = hg_mode(m, n, X, Y)
        # Numerical overlap integral: Sum(Target * Mode)
        coeff = np.sum(target * mode) 
        E_reconstructed += coeff * mode

Intensity = np.abs(E_reconstructed)**2

# 5. Plot
plt.figure(figsize=(6, 5))
plt.pcolormesh(X, Y, Intensity, cmap='viridis', shading='auto')
plt.title(f'HG Superposition: Triangle (Modes up to {max_mode})')
plt.colorbar(label='Intensity')
plt.show()