import numpy as np
import csv
import matplotlib.pyplot as plt
from scipy.stats import linregress

def load_bouts(filename):
    """Load merged bout data from a CSV file."""
    bouts = []
    with open(filename, 'r', newline='') as file:
        reader = csv.reader(file)
        next(reader)  # Skip header
        for row in reader:
            bouts.append([row[0], float(row[1])])  # [type, duration]
    return bouts

def wake_bout_correlation(ax, bouts):
    """Compute correlation between wake bout durations and their sequence position."""
    wake_durations = [bout[1] for bout in bouts if bout[0] == 'wake']
    wake_indices = np.arange(1, len(wake_durations) + 1)

    slope, intercept, r_value, p_value, std_err = linregress(wake_indices, wake_durations)
    print(f"Wake bouts - Slope: {slope:.3f}, Correlation: {r_value:.3f}, p-value: {p_value:.3f}")

    ax.scatter(wake_indices, wake_durations, color='blue', alpha=0.6, label='Wake bouts')
    ax.plot(wake_indices, slope * wake_indices + intercept, color='red', label=f'Fit: slope={slope:.3f}')
    
    ax.set_title('Wake Bout Duration vs. Sequence Position', fontsize=16)
    ax.set_xlabel('Wake Bout Index', fontsize=14)
    ax.set_ylabel('Duration (s)', fontsize=14)
    ax.tick_params(axis='both', labelsize=12)
    ax.legend(fontsize=12)
    
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.text(-0.125, 1.05, 'A)', transform=ax.transAxes, fontsize=16, fontweight='bold', va='top')

def sleep_bout_correlation(ax, bouts):
    """Compute correlation between sleep bout durations and their sequence position."""
    sleep_durations = [bout[1] for bout in bouts if bout[0] == 'sleep']
    sleep_indices = np.arange(1, len(sleep_durations) + 1)

    slope, intercept, r_value, p_value, std_err = linregress(sleep_indices, sleep_durations)
    print(f"Sleep bouts - Slope: {slope:.3f}, Correlation: {r_value:.3f}, p-value: {p_value:.3f}")

    ax.scatter(sleep_indices, sleep_durations, color='purple', alpha=0.6, label='Sleep bouts')
    ax.plot(sleep_indices, slope * sleep_indices + intercept, color='red', label=f'Fit: slope={slope:.3f}')
    
    ax.set_title('Sleep Bout Duration vs. Sequence Position', fontsize=16)
    ax.set_xlabel('Sleep Bout Index', fontsize=14)
    ax.set_ylabel('Duration (s)', fontsize=14)
    ax.tick_params(axis='both', labelsize=12)
    ax.legend(fontsize=12)
    
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.text(-0.125, 1.05, 'B)', transform=ax.transAxes, fontsize=16, fontweight='bold', va='top')

if __name__ == "__main__":
    bouts = load_bouts('21bouts.csv')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))

    wake_bout_correlation(ax1, bouts)
    sleep_bout_correlation(ax2, bouts)

    plt.tight_layout()
    plt.show()
