import numpy as np
import matplotlib.pyplot as plt
from scipy.special import hermite

# First, we need to import the necessary libraries:
# We will be using numpy for numerical operations 
# matplotlib for plotting
# scipy for scientific computations 

# This file follows z = 0, the beam waist, and the beam is propagating in the +z direction.
# Because we are at the beam waist, the radius of curvature is infinite and the Gouy phase is zero. 

# Beam waist
w0 = 1.0

# Create grid
x = np.linspace(-4, 4, 500)
y = np.linspace(-4, 4, 500)

X, Y = np.meshgrid(x, y)

def hermite_gaussian(m, n, X, Y, w0):
    
    # Get Hermite polynomials
    Hm = hermite(m)
    Hn = hermite(n)
    
    # Scaled coordinates
    x_scaled = np.sqrt(2) * X / w0
    y_scaled = np.sqrt(2) * Y / w0
    
    # Field amplitude
    field = (
        Hm(x_scaled) *
        Hn(y_scaled) *
        np.exp(-(X**2 + Y**2) / w0**2)
    )
    
    # Intensity
    intensity = np.abs(field)**2
    
    return intensity

# Define first 12 modes
modes = [
    (0,0),(1,0),(0,1),
    (2,0),(1,1),(0,2),
    (3,0),(2,1),(1,2),
    (0,3),(2,2),(3,1)
]

# Create figure
plt.figure(figsize=(12, 9))

index = 1
for n in range(3):        # rows
    for m in range(4):    # columns
        plt.subplot(3, 4, index)
        I = hermite_gaussian(m, n, X, Y, w0)
        plt.imshow(I, extent=[-4,4,-4,4])
        plt.title(f"HG({m},{n})")
        plt.axis('off')
        index += 1

plt.tight_layout()
plt.show()
