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
    bouts = []
    with open(filename, 'r', newline='') as file:
        reader = csv.reader(file)
        next(reader)
        for row in reader:
            bouts.append([row[0], float(row[1])])
    return bouts

def extract_sws_sequences(bouts):
    sequences = []
    for i in range(len(bouts)-2):
        if (bouts[i][0] == 'sleep' and bouts[i+1][0] == 'wake' and bouts[i+2][0] == 'sleep'):
            sequences.append((bouts[i][1], bouts[i+1][1], bouts[i+2][1]))
    return np.array(sequences)

def plot_unbinned_log_sleep_sleep(sequences, ax):
    log_S_t = np.log(sequences[:, 0])
    log_S_t1 = np.log(sequences[:, 2])

    ax.scatter(log_S_t, log_S_t1, alpha=0.5)
    slope, intercept, r_value, _, _ = linregress(log_S_t, log_S_t1)
    x = np.linspace(log_S_t.min(), log_S_t.max(), 100)
    ax.plot(x, slope * x + intercept, color='red', label=f'Slope: {slope:.2f}, R²: {r_value**2:.2f}')
    ax.set_xlabel('Previous Sleep Bout [s]')
    ax.set_ylabel('Next Sleep Bout [s]')
    ax.legend(loc='upper left')

def plot_unbinned_log_wake_sleep(sequences, ax):
    log_W_t = np.log(sequences[:, 1])
    log_S_t1 = np.log(sequences[:, 2])

    ax.scatter(log_W_t, log_S_t1, alpha=0.5)
    slope, intercept, r_value, _, _ = linregress(log_W_t, log_S_t1)
    x = np.linspace(log_W_t.min(), log_W_t.max(), 100)
    ax.plot(x, slope * x + intercept, color='red', label=f'Slope: {slope:.2f}, R²: {r_value**2:.2f}')
    ax.set_xlabel('Current Wake Bout [s]')
    ax.set_ylabel('Next Sleep Bout [s]')
    ax.legend(loc='upper left')

def plot_sleep_memory_scatter_log(sequences, axes):
    log_S_t = np.log(sequences[:, 0])
    log_W_t = np.log(sequences[:, 1])
    log_S_t1 = np.log(sequences[:, 2])

    min_wake = log_W_t.min()
    max_wake = log_W_t.max()
    bin_width = (max_wake - min_wake) / 4
    wake_bins = [min_wake + i * bin_width for i in range(5)]
    labels = ['B1', 'B2', 'B3', 'B4']

    for i in range(4):
        mask = (log_W_t >= wake_bins[i]) & (log_W_t < wake_bins[i + 1])
        x = log_S_t[mask]
        y = log_S_t1[mask]
        if len(x) > 10:
            axes[i].scatter(x, y, alpha=0.5)
            slope, intercept, r_value, _, _ = linregress(x, y)
            fit_x = np.linspace(x.min(), x.max(), 100)
            axes[i].plot(fit_x, slope * fit_x + intercept, color='red', label=f'Slope: {slope:.2f}, R²: {r_value**2:.2f}')
            axes[i].set_xlabel('Previous Sleep Bout [s]')
            axes[i].set_ylabel('Next Sleep Bout [s]')
            axes[i].legend(loc='upper left')
            axes[i].set_title(f'Wake Bin {i+1} ({labels[i]})')

def plot_sleep_memory_wake_x_scatter_log(sequences, axes):
    log_S_t = np.log(sequences[:, 0])
    log_W_t = np.log(sequences[:, 1])
    log_S_t1 = np.log(sequences[:, 2])

    sleep_bins = np.percentile(log_S_t, np.linspace(0, 100, 5))
    labels = ['B1', 'B2', 'B3', 'B4']

    for i in range(4):
        mask = (log_S_t >= sleep_bins[i]) & (log_S_t < sleep_bins[i + 1])
        x = log_W_t[mask]
        y = log_S_t1[mask]
        if len(x) > 10:
            axes[i].scatter(x, y, alpha=0.5)
            slope, intercept, r_value, _, _ = linregress(x, y)
            fit_x = np.linspace(x.min(), x.max(), 100)
            axes[i].plot(fit_x, slope * fit_x + intercept, color='red', label=f'Slope: {slope:.2f}, R²: {r_value**2:.2f}')
            axes[i].set_xlabel('Current Wake Bout [s]')
            axes[i].set_ylabel('Next Sleep Bout [s]')
            axes[i].legend(loc='upper left')
            axes[i].set_title(f'Sleep Bin {i+1} ({labels[i]})')

def plot_sleep_memory_log(sequences, ax):
    log_S_t = np.log(sequences[:, 0])
    log_W_t = np.log(sequences[:, 1])
    log_S_t1 = np.log(sequences[:, 2])

    min_wake = log_W_t.min()
    max_wake = log_W_t.max()
    bin_width = (max_wake - min_wake) / 4
    wake_bins = [min_wake + i * bin_width for i in range(5)]
    labels = ['B', 'C', 'D', 'E']

    for i in range(4):
        mask = (log_W_t >= wake_bins[i]) & (log_W_t < wake_bins[i + 1])
        x = log_S_t[mask]
        y = log_S_t1[mask]
        if len(x) > 10:
            slope, intercept, r_value, _, _ = linregress(x, y)
            fit_x = np.linspace(x.min(), x.max(), 100)
            ax.plot(fit_x, slope * fit_x + intercept, label=labels[i])
    ax.set_xlabel('Previous Sleep Bout [s]')
    ax.set_ylabel('Next Sleep Bout [s]')
    ax.set_ylim(0, 7.25)
    ax.legend(loc='upper right')
    print(wake_bins)

def plot_sleep_memory_wake_x_log(sequences, ax):
    log_S_t = np.log(sequences[:, 0])
    log_W_t = np.log(sequences[:, 1])
    log_S_t1 = np.log(sequences[:, 2])

    sleep_bins = np.percentile(log_S_t, np.linspace(0, 100, 5))
    labels = ['B', 'C', 'D', 'E']

    for i in range(4):
        mask = (log_S_t >= sleep_bins[i]) & (log_S_t < sleep_bins[i + 1])
        x = log_W_t[mask]
        y = log_S_t1[mask]
        if len(x) > 10:
            slope, intercept, r_value, _, _ = linregress(x, y)
            fit_x = np.linspace(x.min(), x.max(), 100)
            ax.plot(fit_x, slope * fit_x + intercept, label=labels[i])
    ax.set_xlabel('Current Wake Bout [s]')
    ax.set_ylabel('Next Sleep Bout [s]')
    ax.set_ylim(0, 7.25)
    ax.legend(loc='upper right')

if __name__ == "__main__":
    bouts2 = load_bouts('21bouts.csv')
    sequences = extract_sws_sequences(bouts2)

    # Figure 1
    fig1 = plt.figure(figsize=(16, 7))
    gs1 = fig1.add_gridspec(2, 3)

    ax1a = fig1.add_subplot(gs1[0, 0])
    plot_unbinned_log_sleep_sleep(sequences, ax1a)
    ax1a.text(-0.1, 1.05, 'A)', transform=ax1a.transAxes, fontsize=16, fontweight='bold', va='top')

    ax1c = fig1.add_subplot(gs1[1, 0])
    plot_sleep_memory_log(sequences, ax1c)
    ax1c.text(-0.11, 1.05, 'E)', transform=ax1c.transAxes, fontsize=16, fontweight='bold', va='top')

    ax1b = [fig1.add_subplot(gs1[i//2, 1+i%2]) for i in range(4)]
    plot_sleep_memory_scatter_log(sequences, ax1b)
    ax1b[0].text(-0.1, 1.05, 'B)', transform=ax1b[0].transAxes, fontsize=16, fontweight='bold', va='top')

    for ax in [ax1a, ax1c, *ax1b]:
        ax.grid(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()

    # Figure 2
    fig2 = plt.figure(figsize=(16, 7))
    gs2 = fig2.add_gridspec(2, 3)

    ax2a = fig2.add_subplot(gs2[0, 0])
    plot_unbinned_log_wake_sleep(sequences, ax2a)
    ax2a.text(-0.1, 1.05, 'A)', transform=ax2a.transAxes, fontsize=16, fontweight='bold', va='top')

    ax2c = fig2.add_subplot(gs2[1, 0])
    plot_sleep_memory_wake_x_log(sequences, ax2c)
    ax2c.text(-0.11, 1.05, 'E)', transform=ax2c.transAxes, fontsize=16, fontweight='bold', va='top')

    ax2b = [fig2.add_subplot(gs2[i//2, 1+i%2]) for i in range(4)]
    plot_sleep_memory_wake_x_scatter_log(sequences, ax2b)
    ax2b[0].text(-0.1, 1.05, 'B)', transform=ax2b[0].transAxes, fontsize=16, fontweight='bold', va='top')

    for ax in [ax2a, ax2c, *ax2b]:
        ax.grid(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.show()
