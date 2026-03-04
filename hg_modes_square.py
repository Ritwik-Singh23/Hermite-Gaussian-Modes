import numpy as np
import matplotlib.pyplot as plt
from scipy.special import hermite

# Parameters
w0 = 1.0
x = np.linspace(-3, 3, 500)
y = np.linspace(-3, 3, 500)
X, Y = np.meshgrid(x, y)

def get_hg_field(m, n, X, Y, w0):
    """Calculates the electric field (not intensity) of an HG mode"""
    Hm = hermite(m)
    Hn = hermite(n)
    x_scaled = np.sqrt(2) * X / w0
    y_scaled = np.sqrt(2) * Y / w0
    
    # We return the FIELD (complex/real) so we can sum them coherently
    field = (Hm(x_scaled) * Hn(y_scaled) * np.exp(-(X**2 + Y**2) / w0**2))
    return field

# To create a square, we sum the first few even modes.
# These coefficients (weights) are chosen to flatten the center.
coeffs = [1.0, 0.5, 0.1] # Weights for modes 0, 2, and 4
orders = [0, 2, 4]

total_field = np.zeros_like(X, dtype=complex)

for i, m in enumerate(orders):
    for j, n in enumerate(orders):
        # We multiply the weights: weight_m * weight_n
        weight = coeffs[i] * coeffs[j]
        total_field += weight * get_hg_field(m, n, X, Y, w0)

# Calculate final intensity
intensity_square = np.abs(total_field)**2

# Visualization
plt.figure(figsize=(10, 5))

# 2D Plot
plt.subplot(1, 2, 1)
plt.imshow(intensity_square, extent=[-3,3,-3,3], cmap='inferno')
plt.title("2D Square 'Flat-Top' Profile")
plt.colorbar(label='Intensity')

# 1D Cross-section to prove it's square/flat
plt.subplot(1, 2, 2)
plt.plot(x, intensity_square[250, :], color='red', lw=2)
plt.title("Cross-section (1D Slice)")
plt.xlabel("x")
plt.ylabel("Intensity")
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()