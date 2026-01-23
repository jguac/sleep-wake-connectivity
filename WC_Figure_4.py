import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
import csv

def load_bouts(filename):
    bouts = []
    with open(filename, 'r', newline='') as file:
        reader = csv.reader(file)
        next(reader)  # Skip header
        for row in reader:
            bouts.append([row[0], float(row[1])])
    return bouts

def load_simulation_data(filename):
    data = np.load(filename)
    return {key: data[key] for key in data.files}

def ln_probability(durations):
    T_values = np.sort(durations)
    prob = np.array([np.mean(durations > T) for T in T_values])
    return T_values, np.log(prob)

def analyze_bouts(bouts):
    sleep_durations = np.array([b[1] for b in bouts if b[0] == 'sleep'])
    wake_durations = np.array([b[1] for b in bouts if b[0] == 'wake'])

    print(f"Total sleep bouts: {len(sleep_durations)}")
    print(f"Total wake bouts: {len(wake_durations)}")
    print(f"Mean sleep duration: {np.mean(sleep_durations):.2f} ± {np.std(sleep_durations):.2f}s")
    print(f"Mean wake duration: {np.mean(wake_durations):.2f} ± {np.std(wake_durations):.2f}s")

    T_values_s, sleep_ln_prob = ln_probability(sleep_durations)
    T_values_w, wake_ln_prob = ln_probability(wake_durations)

    ln_T_w = np.log(T_values_w)
    ln_T_s = np.log(T_values_s)

    valid_indices_w = np.isfinite(ln_T_w) & np.isfinite(wake_ln_prob)
    ln_T_w_valid = ln_T_w[valid_indices_w]
    wake_ln_prob_valid = wake_ln_prob[valid_indices_w]

    slope, intercept, r_value, p_value, std_err = linregress(ln_T_w_valid, wake_ln_prob_valid)

    return {
        'linear': (T_values_s, sleep_ln_prob, T_values_w, wake_ln_prob),
        'loglog': (ln_T_s, sleep_ln_prob, ln_T_w, wake_ln_prob, ln_T_w_valid, slope, intercept, r_value)
    }

def create_figure(bouts_data, sim_data):
    fig = plt.figure(figsize=(12, 7))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.5, 1, 1])

    # Section A: Probability plots (top row)
    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a2 = fig.add_subplot(gs[0, 1])
    plot_section_a(ax_a1, ax_a2, bouts_data)

    # Section B: LC plots (left column, rows 2-3)
    ax_b1 = fig.add_subplot(gs[1, 0])
    ax_b2 = fig.add_subplot(gs[2, 0])
    plot_section_b(ax_b1, ax_b2, sim_data)

    # Section C: Sleep/Wake plots (right column, rows 2-3)
    ax_c1 = fig.add_subplot(gs[1, 1])
    ax_c2 = fig.add_subplot(gs[2, 1])
    plot_section_c(ax_c1, ax_c2, sim_data)

    # Adjust layout
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)

    # # Section labels with increased font size
    # bbox_a = ax_a1.get_position()
    # bbox_b = ax_b1.get_position()
    # bbox_c = ax_c1.get_position()

    # fig.text(bbox_a.x0 - 0.05, bbox_a.y1 + 0.04, 'A)', fontsize=14, fontweight='bold', va='top')
    # fig.text(bbox_b.x0 - 0.05, bbox_b.y1 + 0.04, 'B)', fontsize=14, fontweight='bold', va='top')
    # fig.text(bbox_c.x0 - 0.05, bbox_c.y1 + 0.04, 'C)', fontsize=14, fontweight='bold', va='top')

    return fig

def plot_section_a(ax1, ax2, bouts_data):
    # Linear probability plot
    T_s, lnP_s, T_w, lnP_w = bouts_data['linear']
    ax1.scatter(T_s, lnP_s, label='S', color='blue', alpha=0.7, s=40)
    ax1.scatter(T_w, lnP_w, label='W', color='red', alpha=0.7, s=40)
    ax1.set_xlabel("Time T (s)", fontsize=12)
    ax1.set_ylabel("ln(P(Bout > T))", fontsize=12)
    ax1.legend(fontsize=11, loc='upper right', bbox_to_anchor=(0.98, 0.95))
    ax1.grid(False)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.tick_params(axis='both', which='major', labelsize=10)
    ax1.text(-0.125, 1.05, 'A)', transform=ax1.transAxes, fontsize=16, fontweight='bold', va='top')

    # Log-log probability plot with fit
    lnT_s, lnP_s, lnT_w, lnP_w, lnT_w_fit, slope, intercept, r_value = bouts_data['loglog']
    ax2.scatter(lnT_s, lnP_s, label='S', color='blue', alpha=0.7, s=40)
    ax2.scatter(lnT_w, lnP_w, label='W', color='red', alpha=0.7, s=40)
    ax2.plot(lnT_w_fit, slope * lnT_w_fit + intercept,
             label=f'W fit (α={slope:.2f}, R²={r_value**2:.2f})',
             color='black', linestyle='--')
    ax2.set_xlabel("ln(Time T [s])", fontsize=12)
    ax2.set_ylabel("ln(P(Bout > T))", fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(False)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.tick_params(axis='both', which='major', labelsize=10)
    ax2.text(-0.125, 1.05, 'B)', transform=ax2.transAxes, fontsize=16, fontweight='bold', va='top')

def plot_section_b(ax1, ax2, sim_data):
    time = sim_data['time'] / 1000  # Convert to seconds
    
    # LC Activity
    ax1.plot(time, sim_data['LC2'], label='LC', color='green', linewidth=1.5)
    ax1.plot(time, sim_data['WL'], label='Exc to LC', color='royalblue', linewidth=1.5)
    ax1.set_ylabel('Activity', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.grid(False)
    ax1.set_title("LC Activity", fontsize=12, pad=10, fontweight='bold')
    ax1.tick_params(axis='both', which='major', labelsize=10)
    ax1.text(-0.125, 1.05, 'C)', transform=ax1.transAxes, fontsize=16, fontweight='bold', va='top')
    
    # LC Excitation Components
    ax2.plot(time, sim_data['x'], label='15s W→LC', color='orange', linewidth=1)
    ax2.plot(time, sim_data['y'], label='35s W→LC', color='green', linewidth=1)
    ax2.plot(time, sim_data['z'], label='80s W→LC', color='red', linewidth=1)
    ax2.plot(time, sim_data['v'], label='300s LC→LC', color='blue', linewidth=1)
    ax2.set_xlabel('Time T (s)', fontsize=12)
    ax2.set_ylabel('Excitation', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.grid(False)
    ax2.set_title("Individual LC Excitation", fontsize=12, pad=10, fontweight='bold')
    ax2.tick_params(axis='both', which='major', labelsize=10)
    ax2.text(-0.125, 1.05, 'D)', transform=ax2.transAxes, fontsize=16, fontweight='bold', va='top')

def plot_section_c(ax1, ax2, sim_data):
    time = sim_data['time'] / 1000  # Convert to seconds
    
    # Sleep Dynamics with Inhibition
    ax1.plot(time, sim_data['S'], label='S', color='blue', linewidth=1.5)
    ax1.plot(time, sim_data['LSS']/30, label='W→S Inh', color='lightgreen', linewidth=1)
    ax1.plot(time, sim_data['LS']/3, label='LC→S Inh', color='purple', linewidth=1, alpha=0.7)
    ax1.set_ylabel('Activity', fontsize=12)
    ax1.legend(fontsize=11)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.grid(False)
    ax1.set_title("Sleep", fontsize=12, pad=10, fontweight='bold')
    ax1.tick_params(axis='both', which='major', labelsize=10)
    ax1.text(-0.125, 1.05, 'E)', transform=ax1.transAxes, fontsize=16, fontweight='bold', va='top')

    # Wake Dynamics
    ax2.plot(time, sim_data['W'], label='W', color='red', linewidth=1.5)
    ax2.plot(time, sim_data['SW']/30, label='S→W Inh', color='lightgreen', linewidth=1)
    ax2.set_ylabel('Activity', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False) 
    ax2.set_xlabel('Time T (s)', fontsize=12)
    ax2.grid(False)
    ax2.set_title("Wake", fontsize=12, pad=10, fontweight='bold')
    ax2.tick_params(axis='both', which='major', labelsize=10)
    ax2.text(-0.125, 1.05, 'F)', transform=ax2.transAxes, fontsize=16, fontweight='bold', va='top')

if __name__ == "__main__":
    bouts = load_bouts('21bouts.csv')
    sim_data = load_simulation_data('21simulation.npz')
    bouts_data = analyze_bouts(bouts)
    fig = create_figure(bouts_data, sim_data)
    plt.tight_layout()
    plt.show()
