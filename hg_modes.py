import numpy as np
import matplotlib.pyplot as plt
from scipy.special import hermite

# Parameters
w0 = 1.0  # beam waist
z = 0  # position along beam axis (at waist for simplicity)
lam = 532e-9  # wavelength in meters (e.g., green laser)
k = 2 * np.pi / lam  # wave number

# Rayleigh range
z_R = np.pi * w0**2 / lam

# Beam parameters at position z
w_z = w0 * np.sqrt(1 + (z/z_R)**2)
R_z = z * (1 + (z_R/z)**2) if z != 0 else np.inf

# Gouy phase for HG_22 mode (l=2, m=2, so N=l+m=4)
psi_z = (4 + 1) * np.arctan(z / z_R)

# Create grid
x = np.linspace(-4*w0, 4*w0, 500)
y = np.linspace(-4*w0, 4*w0, 500)
X, Y = np.meshgrid(x, y)

def hermite_gaussian_mode(l, m, X, Y, w0, z, z_R):
    """
    Calculate HG_lm mode based on Wikipedia formulation
    
    E_lm(x,y,z) = E_0 * (w_0/w(z)) * H_l(√2 x/w(z)) * H_m(√2 y/w(z)) 
                  * exp(-(x² + y²)/w(z)²) 
                  * exp(-i*k(x² + y²)/(2R(z))) 
                  * exp(i*(l+m+1)*ψ(z))
    """
    # Beam width at z
    w_z = w0 * np.sqrt(1 + (z/z_R)**2)
    
    # Radius of curvature at z
    if z != 0:
        R_z = z * (1 + (z_R/z)**2)
    else:
        R_z = np.inf
    
    # Gouy phase
    N = l + m
    psi_z = (N + 1) * np.arctan(z / z_R)
    
    # Hermite polynomials
    Hl = hermite(l)
    Hm = hermite(m)
    
    # Normalized coordinates
    x_norm = np.sqrt(2) * X / w_z
    y_norm = np.sqrt(2) * Y / w_z
    
    # Amplitude factor
    amplitude = (w0 / w_z) * Hl(x_norm) * Hm(y_norm)
    
    # Gaussian envelope
    gaussian = np.exp(-(X**2 + Y**2) / w_z**2)
    
    # Phase terms (for intensity, we can ignore these, but they're here for completeness)
    if R_z != np.inf:
        phase_curvature = np.exp(-1j * k * (X**2 + Y**2) / (2 * R_z))
    else:
        phase_curvature = 1.0
    
    phase_gouy = np.exp(1j * psi_z)
    
    # Complete field
    field = amplitude * gaussian * phase_curvature * phase_gouy
    
    return field

# Calculate HG_22 mode
field_22 = hermite_gaussian_mode(1, 1, X, Y, w0, z, z_R)

# Intensity is |E|²
intensity_22 = np.abs(field_22)**2

# Visualization
plt.figure(figsize=(14, 5))

# 2D intensity plot
plt.subplot(1, 3, 1)
plt.imshow(intensity_22, extent=[x.min(), x.max(), y.min(), y.max()], 
           cmap='inferno', origin='lower')
plt.title("HG₂₂ Mode - 2D Intensity")
plt.xlabel("x / w₀")
plt.ylabel("y / w₀")
plt.colorbar(label='Intensity (arb. units)')
plt.axhline(0, color='white', linestyle='--', alpha=0.3, linewidth=0.5)
plt.axvline(0, color='white', linestyle='--', alpha=0.3, linewidth=0.5)

# Cross-section along x-axis
plt.subplot(1, 3, 2)
center_idx = len(y) // 2
plt.plot(x/w0, intensity_22[center_idx, :], 'r-', linewidth=2, label='x-cut (y=0)')
plt.title("Cross-section along x-axis")
plt.xlabel("x / w₀")
plt.ylabel("Intensity (arb. units)")
plt.grid(True, alpha=0.3)
plt.legend()

# Cross-section along y-axis
plt.subplot(1, 3, 3)
center_idx = len(x) // 2
plt.plot(y/w0, intensity_22[:, center_idx], 'b-', linewidth=2, label='y-cut (x=0)')
plt.title("Cross-section along y-axis")
plt.xlabel("y / w₀")
plt.ylabel("Intensity (arb. units)")
plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()
plt.show()
