# Wilson-Cowan Model: Developmental Sleep-Wake Dynamics & LC Activity

## 📖 Project Overview
This repository contains a computational neuroscience project modeling the development of sleep-wake cycles. It utilizes the **Wilson-Cowan mathematical model** to simulate neural populations governing Wake (W), Sleep (S), and the Locus Coeruleus (LC).

The project investigates how neural connectivity changes across developmental stages (specifically Postnatal days **P2**, **P10**, and **P21**) impact sleep architecture and bout durations.

For detailed scientific context, parameters, and results, please refer to the associated research paper. 

## 📂 File Structure & Description

### 1. Data Generation Scripts
These scripts are the core of the project. They run the differential equations to simulate neural activity.
* **`WC_P2_P10.py`**, **`WC_P11-P20.py`**, **`WC_P21.py`**:
    * These scripts are versatile. They can be configured to run **super long simulations** to calculate bout duration statistics.
    * They can also be configured to run **short simulations** to capture high-resolution activity traces of each population.
* **`WC_P10_ Activity.py`**:
    * A specialized script dedicated to capturing activity dynamics at P10 for ease of use and visualization.

### 2. Visualization & Analysis
* **`WC_Figure2.py` through `WC_Figure10.py`**:
    * These scripts load the generated data and produce the figures used for analysis (e.g., log-log probability plots, scatter plots, time-series traces).

### 3. Data Files & Formats
This project uses two specific file formats to store results. If you are unfamiliar with these formats, here is a brief explanation:

#### 📄 CSV Files (`.csv`) - "Bout Durations"
* **What it is:** A simple text file where data is separated by commas (Comma-Separated Values).
* **Purpose in this project:** These files store the calculated **"Bouts"** (the length of time a specific sleep or wake episode lasted).
* **Content:** You will see columns for `Type` (Sleep/Wake) and `Duration` (seconds). This format is used because it is lightweight and perfect for statistical analysis.

#### 📦 NPZ Files (`.npz`) - "Raw Simulation Data"
* **What it is:** A compressed file format used by Python's NumPy library.
* **Purpose in this project:** These files store the **full raw simulation** data.
* **Content:** Unlike CSVs which just list duration summaries, NPZ files contain the exact firing rate of every neuron at every millisecond of the simulation. This is necessary for plotting detailed activity traces (the "wiggly lines" in the time-series graphs).

## 🔄 Workflow

The general flow of using this repository is **Generate Data** → **Visualize Results**.

1.  **Run the Simulation (Data Generation)**
    * Choose a simulation script (e.g., `WC_P21.py`).
    * **Check the save settings:** Scroll to the bottom of the file (under `# Usage`) to see what filename it will save to (e.g., `21simulation.npz` or a `.csv` file).
    * Run the script. This will perform the calculations and save the file to your folder.

2.  **Generate the Figure**
    * Open the corresponding figure script (e.g., `WC_Figure3.py`).
    * **Load your data:** Ensure the script is trying to load the filename you just created in Step 1.
    * Run the figure script. It will read the data and display or save the graph.
---

## 🚀 Usage Instructions

### Prerequisites
You will need Python installed along with the following scientific libraries:
```bash
pip install numpy matplotlib scipy
