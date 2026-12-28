# QArchGauge
**QArchGauge: HPC-Driven Architecture Targeting for Application-Level Quantum Advantage**

## Introduction
QArchGauge is an architecture diagnosis framework that identifies which resource of a fault-tolerant quantum processor must improve first for an application, and which resource limits the application next.
Its key idea is to pair a measured circuit path with a measured classical path on the same input, to certify the finite-shot output, and to recompute one coupled fault-tolerant model after each improvement in place of ranking the resources once.

QArchGauge diagnoses an application through four stages:
- **Paired Evidence Record** attaches one native path and one circuit path to the same input, seed, and quality target, and records the output quality, gate counts, and native runtime.
- **Quality-First Gate** samples each record of a declared population with 200 repetitions and admits a record only when the exact 95% lower bound of its pass probability reaches 0.9.
- **Coupled Physical Inversion** derives the code distance, the T states per rotation, and the factory protocol from one reliability contract, and computes the logical, factory, decoding, and host times and the physical space.
- **Joint Inversion** improves each resource by 10x to find the first target, increases it until another resource becomes first (crossover), and removes it to find the successor.

QArchGauge is implemented in Python. The circuit path runs on NVIDIA GPUs with cuStateVec, and the diagnosis runs on a CPU from the measured records in `data/`.

## Key Features
- Four workload domains share one record format: quantum feature maps for classification, VQE, QAOA, and Trotterized Hamiltonian simulation, each paired with its classical solvers.
- The gate runs before any hardware projection, so a record that misses its quality target never receives a hardware target.
- T-state consumption is charged on the data path: each T state adds one logical cycle to its shot lane and one location to the code distance selection.
- The T-state supply is a coupled stack, in which each added factory also adds physical qubits, syndrome traffic, and decoder instances.
- Execution overlap, lane realization, factory protocol, reliability contract, eligibility threshold, and shot count are parameters, and each has a sensitivity experiment.
- The Microsoft QDK resource estimator serves as a second resource model for the same circuits.
- Mechanism replacement evaluates an existing technique, the point-SAM layout of LSQCA, through the same model.

## Core Components
- `qarchgauge_code/records.py` — Paired records, noiseless quality filter, declared population, and native deadlines.
- `qarchgauge_code/quality.py` — Finite-shot sampling, Clopper-Pearson bounds, and record classification.
- `qarchgauge_code/population.py` — Eligible records at a shot count and the resource model case of a record.
- `qarchgauge_code/resource_model.py` — Reliability contract, code distance, T count, factory protocols, runtime terms, execution overlap, and physical space.
- `qarchgauge_code/inversion.py` — First target, one-factor successor, joint successor, crossover, and factory break-even.
- `qarchgauge_code/scenarios.py` — 384 marginally balanced scenarios over 13 parameters.
- `qarchgauge_code/circuits.py` — Trotter circuits of the TFIM, Heisenberg, and XY chains, their gate counts, and exact evolution.
- `qarchgauge_code/qdk_model.py` — Estimates of the same circuits with the QDK resource estimator.
- `qarchgauge_code/point_sam.py` / `mechanism.py` — Load and store cycles and core cells of point-SAM, and the 10-20-qubit records.
- `qarchgauge_code/workloads/paired_suite.py` — Native and circuit paths of the four workload domains, with the cuStateVec simulator.
- `qarchgauge_code/workloads/distributed_statevector.py` — State vector distributed over GPUs with index-bit swaps, and its GHZ circuit.
- `qarchgauge_code/workloads/wide_tfim.py` — Matrix-free Krylov evolution and Trotter evolution for 10-20 qubits.
- `qarchgauge_code/paths.py` — Data root (`QARCHGAUGE_ROOT`) and the directories of the records, datasets, and results.

## Installation

### Requirements
- Python 3.11 with NumPy and SciPy for the diagnosis in `05` to `10`
- Qiskit, QDK, OpenFermion, and PySCF for the QDK estimates, QAOA, and VQE experiments
- NVIDIA A100 GPUs with 40 GB of memory, CUDA 12.9, and cuQuantum 26.01 for the circuit path in `02` to `04`
- A CUDA-aware MPI library and 16 nodes with four GPUs each for the 36-qubit circuit in `03`

### Set Up Environment
```bash
git clone https://github.com/changjongkim/QArchGauge.git
cd QArchGauge

pip install -r requirements.txt
source setup_env.sh
```

`setup_env.sh` adds `qarchgauge_code/` and the experiment directories to `PYTHONPATH`, sets the data root `QARCHGAUGE_ROOT`, which defaults to the repository root, and selects the Python interpreter `QARCHGAUGE_PY`.
`requirements.txt` covers the diagnosis, `requirements-estimators.txt` adds the circuit compiler and the resource estimator, and `requirements-gpu.txt` adds the GPU and dataset packages.
`script_example/00_setup/run.sh` installs all three into `ext/venv` and prepares the datasets.

### Verify Installation
```bash
python3 script_example/05_quality_gate/quality_gate.py
python3 script_example/06_physical_diagnosis/diagnosis.py
```

The first command reports 16 eligible, 47 inconclusive, and one failed record at 10,000 shots. The second command reports the coupled T-state supply stack as the first target of all 16 records and a median crossover of 2,220x.

## Usage

### Data Layout
The measured records are part of the repository. The experiments read them from `data/` and write one directory per experiment under `results/` of the data root.

| File | Content |
|---|---|
| `data/corpus.csv` | 3,552 paired records with the native runtime, the output quality of both paths, and the gate counts |
| `data/native_deadline.csv` | runtimes of the native candidates for the 16 eligible records |
| `data/mechanism_records.csv` | 24 records at 10-20 qubits with the native runtime and both observables |
| `data/finite_shot_other_workloads.csv` | finite-shot quality gaps of 36 classification, VQE, and QAOA records for the parameter sweep |
| `data/qdk_estimates.csv` | QDK estimates of the TFIM and Heisenberg circuits |

The native observables of the 128 Heisenberg records at 4 and 6 qubits were recomputed on a CPU with `paired_suite.py`. The runtimes of these records are the original measurements.

### Generating Paired Records
```bash
python3 script_example/02_paired_records/campaign.py list
bash script_example/02_paired_records/run.sh
```

The first command prints the 3,552 record names without a GPU run. The second command runs the native and circuit paths of each record with one process per GPU, collects the records into `results/02_paired_records/corpus.csv`, and measures the native deadline.
Native runtimes depend on the machine, while the output quality and the gate counts do not.

### Reproducing Paper Results
[script_example/](script_example/) holds one directory per group of experiments, each with the scripts and a `run.sh`.
See [script_example/README.md](script_example/README.md).

## Repository Structure
```
QArchGauge/
├── qarchgauge_code/
│   ├── paths.py
│   ├── records.py
│   ├── quality.py
│   ├── population.py
│   ├── resource_model.py
│   ├── inversion.py
│   ├── scenarios.py
│   ├── circuits.py
│   ├── qdk_model.py
│   ├── point_sam.py
│   ├── mechanism.py
│   └── workloads/
│       ├── paired_suite.py
│       ├── distributed_statevector.py
│       ├── wide_tfim.py
│       └── hamiltonians/
├── data/
├── script_example/
│   ├── 00_setup/
│   ├── 01_error_sources/
│   ├── 02_paired_records/
│   ├── 03_distributed_circuit/
│   ├── 04_quality_recovery/
│   ├── 05_quality_gate/
│   ├── 06_physical_diagnosis/
│   ├── 07_sensitivity/
│   ├── 08_ranking_sweep/
│   ├── 09_mechanism_replacement/
│   ├── 10_hamiltonians/
│   └── README.md
├── LICENSE
├── requirements.txt
├── requirements-estimators.txt
├── requirements-gpu.txt
└── setup_env.sh
```
