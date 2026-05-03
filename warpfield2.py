import numpy as np
import matplotlib.pyplot as plt

# --- Grid & Physics ---
N = 128  # Power of 2 is better for FFT
L = 100.0
dx = L / N
dt = 0.01 
num_steps = 1000

# Constants
hbar, m, q = 1.0, 1.0, 0.1
x = np.linspace(-L/2, L/2, N, endpoint=False)
X, Y = np.meshgrid(x, x)
R2 = X**2 + Y**2

# --- Fourier Space Setup ---
k = 2 * np.pi * np.fft.fftfreq(N, d=dx)
KX, KY = np.meshgrid(k, k)
K2 = KX**2 + KY**2
# Kinetic propagator: exp(-i * KE * dt / hbar)
K_prop = np.exp(-0.5j * (hbar / m) * K2 * dt)

# --- Initial State: Flat Vacuum with noise ---
Phi = np.ones((N, N), dtype=np.complex128) + 0.01*np.random.randn(N, N)

def get_V_ext(t):
    # Moving bubble: x_center shifts with time
    speed = 40.0 
    x_c = -L/2 + (speed * t) % L 
    y_c = 0.0
    
    s = 8.0  # Slightly tighter bubble
    amp = -15.0 # Stronger pinch
    
    # Distance from moving center
    dist2 = (X - x_c)**2 + (Y - y_c)**2
    return amp * np.exp(-dist2 / (2 * s**2))

# --- Simulation ---
plt.ion()
fig, ax = plt.subplots()
im = ax.imshow(np.abs(Phi)**2, cmap='magma', extent=[-L/2, L/2, -L/2, L/2])

for n in range(num_steps):
    t = n * dt
    
    # 1. Potential/Nonlinear step (Half step)
    rho = np.abs(Phi)**2 + 1e-10
    V = get_V_ext(t) + ( -q * np.log(rho) )
    Phi *= np.exp(-0.5j * V * dt / hbar)
    
    # 2. Kinetic step (Full step in Fourier Space)
    Phi_hat = np.fft.fft2(Phi)
    Phi_hat *= K_prop
    Phi = np.fft.ifft2(Phi_hat)
    
    # 3. Potential/Nonlinear step (Half step)
    rho = np.abs(Phi)**2 + 1e-10
    V = get_V_ext(t) + ( -q * np.log(rho) )
    Phi *= np.exp(-0.5j * V * dt / hbar)

    if n % 10 == 0:
        im.set_data(np.abs(Phi)**2)
        ax.set_title(f"Warp Field Density t={t:.2f}")
        plt.pause(0.01)