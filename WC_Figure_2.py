import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
import csv

def load_bouts(filename):
    """Load merged bout data from a CSV file."""
    bouts = []
    with open(filename, 'r', newline='') as file:
        reader = csv.reader(file)
        next(reader)  # Skip header
        for row in reader:
            bouts.append([row[0], float(row[1])])  # [type, duration]
    return bouts

def load_simulation_data(filename):
    """Load saved simulation data from .npz file."""
    data = np.load(filename)
    return {key: data[key] for key in data.files}

def ln_probability(durations):
    """Calculate log probability of durations exceeding threshold T."""
    T_values = np.sort(durations)
    prob = np.array([np.mean(durations > T) for T in T_values])
    return T_values, np.log(prob)

def analyze_bouts(bouts, ax, label=None, i = None):
    """Analyze and plot bout statistics on given axis."""
    sleep_durations = np.array([b[1] for b in bouts if b[0] == 'sleep'])
    wake_durations = np.array([b[1] for b in bouts if b[0] == 'wake'])
    
    # Log probability plots
    T_values_s, sleep_ln_prob = ln_probability(sleep_durations)
    T_values_w, wake_ln_prob = ln_probability(wake_durations)
    
    ax.scatter(T_values_s, sleep_ln_prob, label='S', color='blue', alpha=0.7, s=30)
    ax.scatter(T_values_w, wake_ln_prob, label='W', color='red', alpha=0.7, s=30)
    
    if label:
        ax.text(0.5, 0.95, label, transform=ax.transAxes, 
                fontsize=12, weight='bold', ha='center')
    
    ax_a3.set_xlabel("Time T (s)", fontsize=12)
    ax.set_ylabel("ln(P(Bout > T))", fontsize=12)

    # Set yticks to actual probability values (e.g., [1, 0.1, 0.01])
    yticks = [-0, -1, -2, -3, -4, -5, -6]
    ax.set_yticks(yticks)

    # Position legend in upper right but adjust y-position based on data
    ax.legend(fontsize=12, loc='upper right', bbox_to_anchor=(0.98, 0.95))
    ax.grid(False)
    ax.set_xlim(0, 200)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=10)
    ax.text(-0.125, 1.05, i+')', transform=ax.transAxes, fontsize=16, fontweight='bold', va='top')

def plot_simulation_data(sim_data, axs):
    """Plot simulation dynamics on given axes."""
    time = sim_data['time'] / 1000  # Convert ms to seconds
    S = sim_data['S']
    W = sim_data['W']
    LC1 = sim_data['LC1']
    LS = sim_data['LS']
    LSS = sim_data['LSS']
    SW = sim_data['SW']
    
    # Plot sleep dynamics - adjust legend position to lower left
    axs[0].text(-0.125, 1.05, 'D)', transform=axs[0].transAxes, fontsize=16, fontweight='bold', va='top')
    axs[0].plot(time, S, label='S', color='blue', linewidth=1)
    axs[0].plot(time, LSS/30, label='W→S Inh', color='lightgreen')
    axs[0].plot(time, LS/3, label='LC→S Inh', color='purple', linewidth=1)
    axs[0].set_ylabel('Activity', fontsize=12)
    # Position legend in lower left corner where there's empty space
    # axs[0].legend(fontsize=12, loc='upper right', bbox_to_anchor=(0.95, 0.6))
    axs[0].legend(fontsize=12)
    axs[0].grid(False)
    axs[0].set_xticks(np.arange(0, 41, 10)) 
    axs[0].spines['top'].set_visible(False)
    axs[0].spines['right'].set_visible(False)
    axs[0].tick_params(axis='both', which='major', labelsize=10)
    
    # Plot wake dynamics - adjust legend position to upper left
    axs[1].text(-0.125, 1.05, 'E)', transform=axs[1].transAxes, fontsize=16, fontweight='bold', va='top')
    axs[1].plot(time, W, label='W', color='red', linewidth=1)
    axs[1].plot(time, SW/30, label='S→W Inh', color='lightgreen')
    axs[1].set_ylabel('Activity', fontsize=12)
    # Position legend in upper left corner
    # axs[1].legend(fontsize=12, loc='upper right', bbox_to_anchor=(0.95, 0.6))
    axs[1].legend(fontsize=12)
    axs[1].grid(False)
    axs[1].set_xticks(np.arange(0, 41, 10)) 
    axs[1].spines['top'].set_visible(False)
    axs[1].spines['right'].set_visible(False)
    axs[1].tick_params(axis='both', which='major', labelsize=10)
    
    # Plot LC1 activity - adjust legend position to upper right
    axs[2].text(-0.125, 1.05, 'F)', transform=axs[2].transAxes, fontsize=16, fontweight='bold', va='top')
    axs[2].plot(time, LC1, label='LC', color='green', linewidth=1)
    axs[2].set_xlabel('Time T (s)', fontsize=12)
    axs[2].set_ylabel('Activity', fontsize=12)
    # Position legend in upper right but lower than default
    # axs[2].legend(fontsize=12, loc='upper right', bbox_to_anchor=(0.95, 0.6))
    axs[2].legend(fontsize=12)
    axs[2].grid(False)
    axs[2].set_ylim(-0.05, 1.05)
    axs[2].set_xticks(np.arange(0, 41, 10))
    axs[2].spines['top'].set_visible(False)
    axs[2].spines['right'].set_visible(False)
    axs[2].tick_params(axis='both', which='major', labelsize=10)

# Create figure with two columns
fig = plt.figure(figsize=(12, 7))

# Create gridspec
gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.5])

# Column A: (2,1) subplot grid
ax_a1 = fig.add_subplot(gs[0, 0])
ax_a2 = fig.add_subplot(gs[1, 0])
ax_a3 = fig.add_subplot(gs[2, 0])

# Column B: (3,1) subplot grid
ax_b1 = fig.add_subplot(gs[0, 1])
ax_b2 = fig.add_subplot(gs[1, 1])
ax_b3 = fig.add_subplot(gs[2, 1])

# Add column titles with larger font
fig.text(0.25, 0.95, 'P2 and P10 bouts', fontsize=14, ha='center', va='center', weight='bold')
fig.text(0.675, 0.95, 'Sample P10 activity', fontsize=14, ha='center', va='center', weight='bold')

# Plot data
bouts2 = load_bouts('2bouts.csv')
analyze_bouts(bouts2, ax_a1, 'P2', 'A')
bouts210 = load_bouts('2to10bouts.csv')
analyze_bouts(bouts210, ax_a2, 'Increase S to W Inh Only', 'B')
bouts10 = load_bouts('10bouts.csv')
analyze_bouts(bouts10, ax_a3, 'P10', 'C')
sim_data = load_simulation_data('10simulation.npz')
plot_simulation_data(sim_data, [ax_b1, ax_b2, ax_b3])

# Adjust layout
plt.tight_layout()
plt.subplots_adjust(top=0.92)  # Make space for column titles
plt.show()
