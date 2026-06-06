# THz Massive MIMO Channel Estimation using Federated Learning

This repository contains the implementation of Federated Learning (FL) based channel estimation for THz Massive MIMO systems using DeepMIMO-generated datasets.

## Prerequisites

* Python 3.10+
* Virtual Environment (recommended)
* Required Python packages listed in `requirements.txt`
* DeepMIMO dataset generation framework

## Project Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd thz_project
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Dataset Preparation

The dataset is not included in this repository because generated files can be very large.

### Step 1: Create Dataset Directory

```bash
mkdir -p Datasets
```

### Step 2: Download DeepMIMO Data

Download the required DeepMIMO scenario from the official DeepMIMO project and place the extracted files inside the `Datasets/` directory.

Expected structure:

```text
Datasets/
├── scenario_files/
├── ray_tracing_data/
└── ...
```

### Step 3: Generate Channel Data

Run the data generation script:

```bash
python mimo_channel_data_generation.py
```

This script will:

* Load DeepMIMO scenario data
* Generate channel matrices
* Create training and testing datasets
* Store generated outputs in the `generated/` directory

## Running Federated Learning Experiments

After dataset generation, run the federated learning pipeline:

```bash
python federated_learning.py
```

(Replace with the appropriate experiment file if your project contains multiple FL implementations.)

## Generated Files

The following directories are generated locally and are intentionally excluded from Git:

```text
generated/
Datasets/
*.npy
*.npz
*.pth
*.pt
```

Users must generate these files on their own machine using the provided scripts.

## Repository Structure

```text
thz_project/
├── Datasets/                 # User-created DeepMIMO datasets
├── generated/                # Generated channel data
├── mimo_channel_data_generation.py
├── federated_learning.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Notes

* Large generated datasets are not stored in GitHub.
* Reproducibility is ensured by regenerating datasets using the provided scripts.
* Refer to the DeepMIMO documentation for scenario-specific configuration options.

## Acknowledgements

* DeepMIMO Dataset Framework
* Federated Learning Research Community
* Massive MIMO and THz Communication Research Literature
