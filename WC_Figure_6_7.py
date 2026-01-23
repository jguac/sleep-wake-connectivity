import numpy as np
import csv
import matplotlib.pyplot as plt
from scipy.stats import linregress

# Set global font sizes for all plots
plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 15,
    'axes.labelsize': 15,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 14,
})

def load_bouts(filename):
    """Load merged bout data from a CSV file."""
    bouts = []
    with open(filename, 'r', newline='') as file:
        reader = csv.reader(file)
        next(reader)  # Skip header
        for row in reader:
            bouts.append([row[0], float(row[1])])  # [type, bout]
    return bouts

def extract_wsw_sequences(bouts):
    """Extract wake-sleep-wake sequences from bout data."""
    sequences = []
    for i in range(len(bouts)-2):
        if (bouts[i][0] == 'wake' and 
            bouts[i+1][0] == 'sleep' and 
            bouts[i+2][0] == 'wake'):
            sequences.append((
                bouts[i][1],    # Current wake bout (Wₜ)
                bouts[i+1][1],  # Intermediate sleep (Sₜ)
                bouts[i+2][1]   # Next wake bout (Wₜ₊₁)
            ))
    return np.array(sequences)

def plot_unbinned_log_wake_wake(sequences, ax):
    """Plot overall unbinned log-log plot of previous wake to current wake."""
    log_W_t = np.log(sequences[:, 0])  # log(Current Wake)
    log_W_t1 = np.log(sequences[:, 2])  # log(Next Wake)

    ax.scatter(log_W_t, log_W_t1, alpha=0.5)
    slope, intercept, r_value, _, _ = linregress(log_W_t, log_W_t1)
    x = np.linspace(log_W_t.min(), log_W_t.max(), 100)
    ax.plot(x, slope * x + intercept, color='red', label=f'Slope: {slope:.2f}, R²: {r_value**2:.2f}')
    ax.set_xlabel('Current Wake Bout [s]')
    ax.set_ylabel('Next Wake Bout [s]')
    ax.legend(loc='upper left')

def plot_unbinned_log_sleep_wake(sequences, ax):
    """Plot overall unbinned log-log plot of previous sleep to current wake."""
    log_S_t = np.log(sequences[:, 1])  # log(Sleep)
    log_W_t1 = np.log(sequences[:, 2])  # log(Next Wake)

    ax.scatter(log_S_t, log_W_t1, alpha=0.5)
    slope, intercept, r_value, _, _ = linregress(log_S_t, log_W_t1)
    x = np.linspace(log_S_t.min(), log_S_t.max(), 100)
    ax.plot(x, slope * x + intercept, color='red', label=f'Slope: {slope:.2f}, R²: {r_value**2:.2f}')
    ax.set_xlabel('Sleep Bout [s]')
    ax.set_ylabel('Next Wake Bout [s]')
    ax.legend(loc='upper left')

def plot_wake_memory_scatter_log(sequences, axes):
    """Plot 4 panels of wake memory scatter plots conditioned on sleep Bout."""
    log_W_t = np.log(sequences[:, 0])  # log(Current Wake)
    log_S_t = np.log(sequences[:, 1])  # log(Sleep)
    log_W_t1 = np.log(sequences[:, 2])  # log(Next Wake)

    # Original binning method preserved
    sleep_bins = np.percentile(log_S_t, np.linspace(0, 100, 5))
    labels = ['B1', 'B2', 'B3', 'B4']

    for i in range(len(sleep_bins) - 1):
        mask = (log_S_t >= sleep_bins[i]) & (log_S_t < sleep_bins[i + 1])
        subset_log_W_t = log_W_t[mask]
        subset_log_W_t1 = log_W_t1[mask]

        if len(subset_log_W_t) > 10:
            axes[i].scatter(subset_log_W_t, subset_log_W_t1, alpha=0.5)
            slope, intercept, r_value, _, _ = linregress(subset_log_W_t, subset_log_W_t1)
            x = np.linspace(subset_log_W_t.min(), subset_log_W_t.max(), 100)
            axes[i].plot(x, slope * x + intercept, color='red', label=f'Slope: {slope:.2f}, R²: {r_value**2:.2f}')
            axes[i].set_xlabel('Current Wake Bout [s]')
            axes[i].set_ylabel('Next Wake Bout [s]')
            axes[i].set_title(f'Sleep Bin {i+1} ({labels[i]})')
            axes[i].legend(loc='upper left')

def plot_wake_memory_sleep_x_scatter_log(sequences, axes):
    """Plot 4 panels of wake memory scatter plots conditioned on wake bout."""
    log_W_t = np.log(sequences[:, 0])  # log(Current Wake)
    log_S_t = np.log(sequences[:, 1])  # log(Sleep)
    log_W_t1 = np.log(sequences[:, 2])  # log(Next Wake)

    # Original binning method preserved
    min_wake = log_W_t.min()
    max_wake = log_W_t.max()
    bin_width = (max_wake - min_wake) / 4
    bins = [min_wake + i * bin_width for i in range(5)]
    labels = ['B1', 'B2', 'B3', 'B4']

    for i in range(len(bins) - 1):
        if i == 0:
            mask = (log_W_t >= bins[i]) & (log_W_t <= bins[i + 1])
        else:
            mask = (log_W_t > bins[i]) & (log_W_t <= bins[i + 1])
        subset_log_S_t = log_S_t[mask]
        subset_log_W_t1 = log_W_t1[mask]

        if len(subset_log_S_t) > 10:
            axes[i].scatter(subset_log_S_t, subset_log_W_t1, alpha=0.5)
            slope, intercept, r_value, _, _ = linregress(subset_log_S_t, subset_log_W_t1)
            x = np.linspace(subset_log_S_t.min(), subset_log_S_t.max(), 100)
            axes[i].plot(x, slope * x + intercept, color='red', 
                        label=f'Slope: {slope:.2f}, R²: {r_value**2:.2f}')
            axes[i].set_xlabel('Sleep Bout [s]')
            axes[i].set_ylabel('Next Wake Bout [s]')
            axes[i].set_title(f'Wake Bin {i+1} ({labels[i]})')
            axes[i].legend(loc='upper left')

def plot_wake_memory_log(sequences, ax):
    """Plot wake memory strength mediated by sleep bout (log-log, 4 quartiles)."""
    log_W_t = np.log(sequences[:, 0])  # log(Current Wake)
    log_S_t = np.log(sequences[:, 1])  # log(Sleep)
    log_W_t1 = np.log(sequences[:, 2])  # log(Next Wake)

    # Original binning method preserved
    sleep_bins = np.percentile(log_S_t, np.linspace(0, 100, 5))
    labels = ['B1', 'B2', 'B3', 'B4']

    # Set consistent axis limits
    x_min, x_max = log_W_t.min(), log_W_t.max()
    y_min, y_max = log_W_t1.min(), log_W_t1.max()
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    for i in range(len(sleep_bins) - 1):
        mask = (log_S_t >= sleep_bins[i]) & (log_S_t < sleep_bins[i + 1])
        subset_log_W_t = log_W_t[mask]
        subset_log_W_t1 = log_W_t1[mask]

        if len(subset_log_W_t) > 10:
            slope, intercept, r_value, _, _ = linregress(subset_log_W_t, subset_log_W_t1)
            x = np.linspace(subset_log_W_t.min(), subset_log_W_t.max(), 100)
            ax.plot(x, slope * x + intercept, label=f'{labels[i]}')

    ax.set_xlabel('Current Wake Bout [s]')
    ax.set_ylabel('Next Wake Bout [s]')
    ax.legend(loc='upper left')

def plot_wake_memory_sleep_x_log(sequences, ax):
    """Plot wake memory strength mediated by wake bout (log-log, 4 bins)."""
    log_W_t = np.log(sequences[:, 0])  # log(Current Wake)
    log_S_t = np.log(sequences[:, 1])  # log(Sleep)
    log_W_t1 = np.log(sequences[:, 2])  # log(Next Wake)

    # Original binning method preserved
    min_wake = log_W_t.min()
    max_wake = log_W_t.max()
    bin_width = (max_wake - min_wake) / 4
    log_bins = [min_wake + i * bin_width for i in range(5)]
    labels = ['B1', 'B2', 'B3', 'B4']

    # Set consistent axis limits
    x_min, x_max = log_S_t.min(), log_S_t.max()
    y_min, y_max = log_W_t1.min(), log_W_t1.max()
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    for i in range(len(log_bins) - 1):
        mask = (log_W_t >= log_bins[i]) & (log_W_t < log_bins[i + 1])
        subset_log_S_t = log_S_t[mask]
        subset_log_W_t1 = log_W_t1[mask]

        if len(subset_log_S_t) > 10:
            slope, intercept, r_value, _, _ = linregress(subset_log_S_t, subset_log_W_t1)
            x = np.linspace(subset_log_S_t.min(), subset_log_S_t.max(), 100)
            ax.plot(x, slope * x + intercept, label=f'{labels[i]}')

    ax.set_xlabel('Sleep Bout [s]')
    ax.set_ylabel('Next Wake Bout [s]')
    ax.legend(loc='upper right')
    print(log_bins)

if __name__ == "__main__":
    # Load data
    bouts2 = load_bouts('21bouts.csv')
    sequences = extract_wsw_sequences(bouts2)

    # Figure 1: Wake memory mediated by sleep bout
    fig1 = plt.figure(figsize=(16, 7))
    gs1 = fig1.add_gridspec(2, 3)  # 2 rows, 3 columns
    
    # Panel A (first column, top row)
    ax1a = fig1.add_subplot(gs1[0, 0])
    plot_unbinned_log_wake_wake(sequences, ax1a)
    ax1a.text(-0.1, 1.05, 'A)', transform=ax1a.transAxes, fontsize=16, fontweight='bold', va='top')
    
    # Panel C (first column, bottom row)
    ax1c = fig1.add_subplot(gs1[1, 0])
    plot_wake_memory_log(sequences, ax1c)
    ax1c.text(-0.1, 1.05, 'C)', transform=ax1c.transAxes, fontsize=16, fontweight='bold', va='top')
    
    # Panel B (remaining columns, 2x2 grid)
    ax1b = [fig1.add_subplot(gs1[i//2, 1+i%2]) for i in range(4)]
    plot_wake_memory_scatter_log(sequences, ax1b)
    ax1b[0].text(-0.1, 1.05, 'B)', transform=ax1b[0].transAxes, fontsize=16, fontweight='bold', va='top')
    
    # Remove grids and boxes for Figure 1
    for ax in [ax1a, ax1c, *ax1b]:
        ax.grid(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()

    # Figure 2: Wake memory mediated by wake bout
    fig2 = plt.figure(figsize=(16, 7))
    gs2 = fig2.add_gridspec(2, 3)  # 2 rows, 3 columns
    
    # Panel A (first column, top row)
    ax2a = fig2.add_subplot(gs2[0, 0])
    plot_unbinned_log_sleep_wake(sequences, ax2a)
    ax2a.text(-0.1, 1.05, 'A)', transform=ax2a.transAxes, fontsize=16, fontweight='bold', va='top')
    
    # Panel C (first column, bottom row)
    ax2c = fig2.add_subplot(gs2[1, 0])
    plot_wake_memory_sleep_x_log(sequences, ax2c)
    ax2c.text(-0.1, 1.05, 'C)', transform=ax2c.transAxes, fontsize=16, fontweight='bold', va='top')
    
    # Panel B (remaining columns, 2x2 grid)
    ax2b = [fig2.add_subplot(gs2[i//2, 1+i%2]) for i in range(4)]
    plot_wake_memory_sleep_x_scatter_log(sequences, ax2b)
    ax2b[0].text(-0.3, 1.05, 'B)', transform=ax2b[0].transAxes, fontsize=16, fontweight='bold', va='top')
    
    # Remove grids and boxes for Figure 2
    for ax in [ax2a, ax2c, *ax2b]:
        ax.grid(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.show()
