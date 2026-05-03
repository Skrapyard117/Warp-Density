import numpy as np
import matplotlib.pyplot as plt
import time

# -----------------------
# Grid and time settings
# -----------------------
Nx, Ny = 200, 200
dx = dy = 1.0
dt = 0.0005         
num_steps = 10000    # More steps for a longer show

# --- STARTUP SETTINGS ---
t_on = 2.0          # Take 2.0 simulation seconds to reach full power
t_off = 4.0         # Shutdown starts at 4.0 seconds
total_time = num_steps * dt

# -----------------------
# Physical parameters
# -----------------------
hbar, m, q = 1.0, 1.0, 1.0
b0, rho_bar = 0.0, 1.0

x = np.arange(Nx) * dx
y = np.arange(Ny) * dy
X, Y = np.meshgrid(x, y, indexing="ij")
R2 = X**2 + Y**2

# Center coordinates for the bubble/ship
x_c, y_c = Nx * dx / 2.0, Ny * dy / 2.0
sigma = 20.0      # Bubble size
V_amp = -0.5      # Depth of the warp well

def laplacian_z(z, dx, dy):
    return (
        (np.roll(z, 1, axis=0) - 2 * z + np.roll(z, -1, axis=0)) / dx**2 +
        (np.roll(z, 1, axis=1) - 2 * z + np.roll(z, -1, axis=1)) / dy**2
    )

def time_envelope(t):
    """Slow ramp-up for the 2-second delay feel."""
    if t < t_on:
        return (t / t_on)**2 
    elif t > t_off:
        return max(0.0, 1.0 - (t - t_off) / (total_time - t_off))
    else:
        return 1.0

def V_ext(X, Y, t):
    """Warp bubble + Solid Ship Hull."""
    # 1. The Warp Bubble (Gravity Well)
    r2_bubble = (X - x_c)**2 + (Y - y_c)**2
    bubble = V_amp * np.exp(-r2_bubble / (2.0 * sigma**2))
    
    # 2. The Ship (A hard 'Potential Barrier')
    ship_w, ship_h = 6.0, 3.0  # Dimensions of your ship
    in_hull = (np.abs(X - x_c) < ship_w) & (np.abs(Y - y_c) < ship_h)
    hull = np.where(in_hull, 5.0, 0.0) # High positive potential = solid object
    
    return time_envelope(t) * (bubble + hull)

def F_log(Phi, R2):
    rho = np.abs(Phi)**2 + 1e-16
    return b0 - q * R2 * np.log(rho / rho_bar)

def step_Phi(Phi, t, dt):
    lap_Phi = laplacian_z(Phi, dx, dy)
    kinetic = -(hbar**2 / (2.0 * m)) * lap_Phi
    V = V_ext(X, Y, t)
    F = F_log(Phi, R2)
    H_Phi = kinetic + (V + F) * Phi
    return Phi - 1j * dt / hbar * H_Phi

# Initial condition: Uniform vacuum with noise
Phi = np.ones((Nx, Ny), dtype=np.complex128)
Phi += 0.01 * (np.random.rand(Nx, Ny) + 1j * np.random.rand(Nx, Ny))
norm = np.sqrt(np.sum(np.abs(Phi)**2))
Phi /= norm / np.sqrt(Nx * Ny)

# Setup Figure
fig, ax = plt.subplots(figsize=(6, 6))
rho = np.abs(Phi)**2
im = ax.imshow(rho.T, origin="lower", cmap="magma", extent=[0, Nx*dx, 0, Ny*dy])
plt.colorbar(im, ax=ax)
ax.set_title("System Standby...")
plt.ion()
plt.show()

# --- THE 2 SECOND WAIT ---
print("Initializing. Launching in 2 seconds...")
time.sleep(2) 
print("Engaging!")

# Run loop
t = 0.0
for n in range(num_steps):
    Phi = step_Phi(Phi, t, dt)
    t += dt
    if n % 20 == 0:
        rho = np.abs(Phi)**2
        im.set_data(rho.T)
        im.set_clim(rho.min(), rho.max())
        ax.set_title(f"Ship at Warp | t = {t:.3f}")
        plt.pause(0.001)

plt.ioff()
plt.show()