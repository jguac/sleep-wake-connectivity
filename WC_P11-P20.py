import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
import csv

#grid search
# Fixing the random seed for reproducibility
np.random.seed(35)

# Parameters
M = 1 - 1 / (1 + np.exp(-6 * (0 - 1)))  # Maximum value of the sigmoid F(x)
τs = 5  # Time constant for sleep (ms)
τw = 5  # Time constant for wake (ms)
Cws = 14  # Connectivity from wake to sleep --> inhibit sleep (change wake bouts)
Csw = 21  # Connectivity from sleep to wake --> inhibit wake (change sleep bouts)

# Noise parameters
spike_strength = 1  # Overall strength of the spike
mean_level_noise = 0.9  # Where the noise is centered
noisy_level = 1  # Scaler of how noisy the noise is
interval = 1  # Hold noise constant

# LC parameters
w1, w2 = 0.5, 0.5
Cls1,Cls2 = 1,2  # Connectivity from LC to sleep
τg, τh = 500, 500  
# Tau g 2500 is .3hz, 1500 is .4hz, 500  is .7hz -- tau h stays in 500 ms
# both tau g and h 100 ms is 3hz 
Csl = 25  # Sleep to LC
Ce, Ci = 1.0, 1.25  # Oscillation
τl = 5  # Time constant for LC (ms)
Cwlx, Cwly, Cwlz = 0.34, 0.52, 0.31  # w to LC
Clu, Clv = 0.08, 0.08  # LC1 to LC1, LC2 to LC2
τx, τy, τz = 15000, 35000, 80000  # Time constants
τu, τv = 300000, 300000  # Time constants

# LC noise parameters
spike_strength_LC1, mean_level_noise_LC1, noisy_level_LC1 = 0.025, 0.7, 1
spike_strength_LC2, mean_level_noise_LC2, noisy_level_LC2 = 0.025, 0.6, 1

# Bout calculation parameters
min_bout = 999  # Minimum bout duration

# Sigmoid function F(x)
def F(x):
    return 1 / (1 + np.exp(-6 * (x - 1))) - 1 / (1 + np.exp(-6 * (0 - 1)))

# White noise functions
def generate_white_noise(num_steps, spike, noisy_level, mean_level_noise):
    return noisy_level * spike * np.random.randn(num_steps) + mean_level_noise

def wilson_cowan_model(duration, dt):
    num_steps = int(duration / dt)
    time = np.linspace(0, duration, num_steps)

    # Pre-allocate arrays for populations
    S, W, LC1, LC2 = np.zeros(num_steps), np.zeros(num_steps), np.zeros(num_steps), np.zeros(num_steps)
    g, h, x, y, z, u, v = np.zeros(num_steps), np.zeros(num_steps), np.zeros(num_steps), np.zeros(num_steps), np.zeros(num_steps), np.zeros(num_steps), np.zeros(num_steps)
    LS1,LS2, WL1, WL2, WS, SW = np.zeros(num_steps), np.zeros(num_steps), np.zeros(num_steps), np.zeros(num_steps), np.zeros(num_steps), np.zeros(num_steps)

    # Generate white noise outside of the loop
    noise_updates = int(num_steps / interval)
    ξs_noise = generate_white_noise(noise_updates, spike_strength, noisy_level, mean_level_noise)
    ξw_noise = generate_white_noise(noise_updates, spike_strength, noisy_level, mean_level_noise)
    ξl1_noise = generate_white_noise(noise_updates, spike_strength_LC1, noisy_level_LC1, mean_level_noise_LC1)
    ξl2_noise = generate_white_noise(noise_updates, spike_strength_LC2, noisy_level_LC2, mean_level_noise_LC2)

    # Precompute divisions to avoid doing it inside the loop
    inv_τs, inv_τw, inv_τl = 1 / τs, 1 / τw, 1 / τl
    inv_τg, inv_τh = 1 / τg, 1 / τh
    inv_τx, inv_τy, inv_τz = 1 / τx, 1 / τy, 1 / τz
    inv_τu, inv_τv = 1 / τu, 1 / τv

    # Initialize noise
    ξs, ξw, ξl1, ξl2 = ξs_noise[0], ξw_noise[0], ξl1_noise[0], ξl2_noise[0]

    # Run the Wilson-Cowan model with optimized loop
    for i in range(1, num_steps):
        # Update noise periodically
        if i % interval == 0:
            ξs = ξs_noise[i // interval]
            ξw = ξw_noise[i // interval]
            ξl1 = ξl1_noise[i // interval]
            ξl2 = ξl2_noise[i // interval]

        # Calculate F inputs using precomputed values
        F_input_S = F(-Cws * W[i-1] - w1 * Cls1 * LC1[i-1] - w2 * Cls2 * LC2[i-1] + ξs)
        F_input_W = F(-Csw * S[i-1] + ξw)
        F_input_LC1 = F(Ce * LC1[i-1] - Ci * g[i-1] - Csl * S[i-1] + Cwlx * x[i-1] + Cwly * y[i-1] + Cwlz * z[i-1] + Clu * u[i-1] + ξl1)
        F_input_LC2 = F(-Csl * S[i-1] + Cwlx * x[i-1] + Cwly * y[i-1] + Cwlz * z[i-1] + Clv * v[i-1] + ξl2)

        # Update the differential equations (Euler's method)
        S[i] = S[i-1] + dt * (-S[i-1] + M * F_input_S) * inv_τs
        W[i] = W[i-1] + dt * (-W[i-1] + M * F_input_W) * inv_τw
        LC1[i] = LC1[i-1] + dt * (-LC1[i-1] + M * F_input_LC1) * inv_τl
        LC2[i] = LC2[i-1] + dt * (-LC2[i-1] + M * F_input_LC2) * inv_τl
        g[i] = g[i-1] + dt * (-g[i-1] + h[i-1]) * inv_τg
        h[i] = h[i-1] + dt * (-h[i-1] + LC1[i-1]) * inv_τh
        x[i] = x[i-1] + dt * (-x[i-1] + W[i-1]) * inv_τx
        y[i] = y[i-1] + dt * (-y[i-1] + W[i-1]) * inv_τy
        z[i] = z[i-1] + dt * (-z[i-1] + W[i-1]) * inv_τz
        u[i] = u[i-1] + dt * (-u[i-1] + LC1[i-1]) * inv_τu
        v[i] = v[i-1] + dt * (-v[i-1] + LC2[i-1]) * inv_τv

        # Update inhibition and excitation
        LS1[i] = - w1 * Cls1 * LC1[i-1]
        LS2[i] = - w2 * Cls2 * LC2[i-1]
        WS[i]= -Cws * W[i-1]
        SW[i]= -Csw * S[i-1]
        WL1[i] = Cwlx * x[i-1] + Cwly * y[i-1] + Cwlz * z[i-1] + Clu * u[i-1]
        WL2[i] = Cwlx * x[i-1] + Cwly * y[i-1] + Cwlz * z[i-1] + Clv * v[i-1]

    return time, S, W, LC1, LC2, LS1, LS2, WS, WL1, WL2, SW

# Calculate bout times based on S > W and W > S conditions, ignoring bouts less than min_bout_duration
def calculate_bout_times(S, W, dt, min_bout):
    bout_tf = S >= W
    bouts = []
    asleep = bout_tf[0]
    bout_start = 0

    for i in range(1, len(bout_tf)):
        if bout_tf[i] != bout_tf[i-1]:
            bout_duration = (i - bout_start) * dt
            if bout_tf[i-1] == asleep:
                bouts.append(('sleep', bout_duration))
            else:
                bouts.append(('wake', bout_duration))
            bout_start = i

    final_bout_duration = (len(bout_tf) - bout_start) * dt
    if final_bout_duration >= min_bout:
        if bout_tf[-1] == asleep:
            bouts.append(('sleep', final_bout_duration))
        else:
            bouts.append(('wake', final_bout_duration))

    bouts = [bout for bout in bouts if bout[1] >= min_bout]
    return bouts

# Merge adjacent bouts of the same type
def merge_bouts(bouts):
    if not bouts:
        return []

    merged_bouts = [list(bouts[0])]
    for bout in bouts[1:]:
        if merged_bouts[-1][0] == bout[0]:
            merged_bouts[-1][1] += bout[1]
        else:
            merged_bouts.append(list(bout))

    # merged_bouts = [bout for bout in merged_bouts if bout[1] >= min_bout]
    return merged_bouts

def save_bouts(bouts, filename):
    """Save merged bout data to a CSV file."""
    with open(filename, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Type', 'Duration (s)'])  # Optional header
        writer.writerows(bouts)  # Write bout data rows

# Usage
duration = 30000000  # Time duration (ms)
dt = 1  # Time step
scale = 1000

# WC
time, S, W, LC1, LC2, LS1, LS2, WS, WL1, WL2, SW = wilson_cowan_model(duration, dt)

# Filter bouts
bouts = calculate_bout_times(S, W, dt, min_bout)
# np.savez("11to20simulation.npz",  # Save all dynamics arrays
    # time=time, S=S, W=W, LC1=LC1, LC2=LC2, LS1=LS1, LS2=LS2, WS=WS, WL1=WL1, WL2 = WL2, SW = SW)
bouts2 = merge_bouts(bouts)
bouts2 = [[b[0], b[1] / scale] for b in bouts2]
save_bouts(bouts2, '11to20bouts.csv')

# Results
for i in bouts2:
    print(f"{i[0].capitalize()} bout duration: {i[1]:.2f}s")

sleep_count = sum(1 for bout in bouts2 if bout[0] == 'sleep')
wake_count = sum(1 for bout in bouts2 if bout[0] == 'wake')

print(f"Number of sleep bouts: {sleep_count}")
print(f"Number of wake bouts: {wake_count}")

# Separate sleep and wake bouts
sleep_durations = np.array([bout[1] for bout in bouts2 if bout[0] == 'sleep'])
wake_durations = np.array([bout[1] for bout in bouts2 if bout[0] == 'wake'])

# Calculate mean sleep_duration and wake_duration
mean_sleep_duration = np.mean(sleep_durations)
mean_wake_duration = np.mean(wake_durations)

print(f"Mean sleep duration: {mean_sleep_duration:.2f} s")
print(f"Mean wake duration: {mean_wake_duration:.2f} s")

# Create another figure with multiple subplots for dynamics
fig2, axs2 = plt.subplots(4, 1, figsize=(14, 7), constrained_layout=True)

# Plot sleep dynamics
axs2[0].plot(time, S, label='Sleep', color='blue')
axs2[0].plot(time, WS/30, label='Wake to Sleep inhibition', color='lightgreen')
axs2[0].plot(time, LS1/2, label='LC1 to Sleep inhibition', color='orange')
axs2[0].plot(time, LS2/2, label='LC2 to Sleep inhibition', color='purple')
axs2[0].set_ylabel('Activity')
axs2[0].set_title('Sleep Dynamics')
axs2[0].legend()
axs2[0].grid(False)

# Plot wake dynamics
axs2[1].plot(time, W, label='Wake', color='red')
axs2[1].plot(time, SW/30, label='Sleep to Wake inhibition', color='lightgreen')
axs2[1].set_ylabel('Activity')
axs2[1].set_title('Wake Dynamics')
axs2[1].legend()
axs2[1].grid(False)

# Plot LC2 activity
axs2[2].plot(time, LC1, label='LC1', color='green')
axs2[2].plot(time, WL1, label='Overall Excitation to LC2', color='royalblue')
axs2[2].set_ylabel('Activity')
axs2[2].set_title('LC Activity')
axs2[2].legend()
axs2[2].grid(False)

# Plot overall LC2 excitation
axs2[3].plot(time, LC2, label='LC2', color='green')
axs2[3].plot(time, WL2, label='Overall Excitation to LC2', color='royalblue')
axs2[3].set_xlabel('Time')
axs2[3].set_ylabel('Activity')
axs2[3].set_title('Individual LC Excitation')
axs2[3].legend()
axs2[3].grid(False)
plt.show()