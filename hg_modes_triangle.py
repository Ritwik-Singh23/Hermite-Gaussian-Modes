import numpy as np
import matplotlib.pyplot as plt
from scipy.special import hermite

# 1. Setup (Same as your square code)
w0 = 1.0
x = np.linspace(-3, 3, 500)
y = np.linspace(-3, 3, 500)
X, Y = np.meshgrid(x, y)

def get_hg_field(m, n, X, Y, w0):
    Hm = hermite(m)
    Hn = hermite(n)
    x_scaled = np.sqrt(2) * X / w0
    y_scaled = np.sqrt(2) * Y / w0
    return (Hm(x_scaled) * Hn(y_scaled) * np.exp(-(X**2 + Y**2) / w0**2))

# 2. THE TRIANGLE RECIPE
# We mix the fundamental mode with a vertical gradient (0,1) 
# and a horizontal spreader (2,0) to create three corners.
f00 = get_hg_field(0, 0, X, Y, w0) # The center
f01 = get_hg_field(0, 1, X, Y, w0) # The vertical shift
f20 = get_hg_field(2, 0, X, Y, w0) # The horizontal base

# By subtracting f01, we sharpen the top and broaden the bottom
total_field = f00 - 0.7*f01 + 0.3*f20

intensity = np.abs(total_field)**2

# 3. Visualization (Matching your UI)
plt.figure(figsize=(10, 5))

# Plot 1: 2D Intensity (Should look like a 3-sided wedge)
plt.subplot(1, 2, 1)
plt.imshow(intensity, extent=[-3, 3, -3, 3], cmap='viridis', origin='lower')
plt.title("2D Triangle Profile")
plt.axis('off')

# Plot 2: 1D Cross-section
plt.subplot(1, 2, 2)
# Vertical slice shows the "point" vs "flat base"
plt.plot(y, intensity[:, 250], color='blue', lw=2)
plt.fill_between(y, intensity[:, 250], color='blue', alpha=0.1)
plt.title("Vertical Slice (Top to Bottom)")
plt.xlabel("Position")
plt.ylabel("Intensity")

plt.tight_layout()
plt.show()