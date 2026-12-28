# QArchGauge — Example Scripts

Scripts for reproducing the QArchGauge results. One directory per group of
experiments, each with its scripts and a `run.sh` that uses the parameters of the
paper.

## Layout

| Directory | What it measures | Needs |
|---|---|---|
| `00_setup/` | Python environment, digits, and CIFAR-10 | network |
| `01_error_sources/` | sampling error and Trotter error of the TFIM and Heisenberg circuits over shots and steps | CPU |
| `02_paired_records/` | 3,552 paired records and the native deadline of the eligible records | GPU |
| `03_distributed_circuit/` | GHZ circuits with 24 qubits on 2 GPUs and 36 qubits on 64 GPUs, and the time of each index-bit swap | GPU, MPI |
| `04_quality_recovery/` | output quality against circuit cost for QAOA depth, VQE active space, and Trotter steps, and CIFAR-10 accuracy of quantum features, compact classifiers, and ResNet-18 | CPU, GPU for CIFAR-10 |
| `05_quality_gate/` | records that pass without shot noise, and the classification of the declared population at three shot counts | CPU |
| `06_physical_diagnosis/` | first target, crossover, successor, break-even space, and runtime against the native deadline of the 16 eligible records, and the agreement with QDK | CPU |
| `07_sensitivity/` | native deadline, reliability contract, eligibility threshold, shot count, logical width, factory protocol, execution overlap, and lane realization | CPU |
| `08_ranking_sweep/` | one-factor and joint successors over 38,400 cases | CPU |
| `09_mechanism_replacement/` | core cells, movement, and first target of point-SAM at 10-20 qubits | CPU |
| `10_hamiltonians/` | the same diagnosis for a Heisenberg chain and an XY chain | CPU |

## Environment

Set before running.

```
export QARCHGAUGE_ROOT=/path/to/data
source setup_env.sh
```

Every `run.sh` writes `results/` under `${QARCHGAUGE_ROOT}`, and `00_setup/`
writes `datasets/` and `ext/` there. `QARCHGAUGE_PY` selects the interpreter,
which defaults to `ext/venv` when it exists and to `python3` otherwise.
`QARCHGAUGE_CIFAR10` points to a CIFAR-10 copy with one PNG directory per class.

`02_paired_records/` and `03_distributed_circuit/` start their processes with
`QARCHGAUGE_LAUNCH`, which defaults to `srun`. The campaign splits the records by
the Slurm rank and binds each rank to the GPU of its local rank. The distributed
circuit needs a CUDA-aware MPI library, whose shared object is
`QARCHGAUGE_MPI_SONAME` with the default `libmpi.so`.

## Running

The diagnosis needs the records in `data/` and no GPU.

```
bash 05_quality_gate/run.sh
bash 06_physical_diagnosis/run.sh
bash 07_sensitivity/run.sh
bash 08_ranking_sweep/run.sh
bash 09_mechanism_replacement/run.sh
bash 10_hamiltonians/run.sh
```

The measurements run on GPU nodes.

```
bash 00_setup/run.sh
bash 01_error_sources/run.sh
bash 02_paired_records/run.sh
bash 03_distributed_circuit/run.sh
bash 04_quality_recovery/run.sh
```

A measurement writes its records under `results/` in the format of `data/`. To
diagnose new records, copy `corpus.csv`, `native_deadline.csv`, or
`mechanism_records.csv` into `data/`. The sampling of a record depends on its name
and shot count, so the classification of the declared population is reproducible.

`06_physical_diagnosis/model_agreement.py` and `07_sensitivity/factory_protocol.py`
read the QDK estimates from `data/qdk_estimates.csv`.
`06_physical_diagnosis/estimate_qdk.py` computes them again, and both scripts then
read the new estimates from `results/`. `09_mechanism_replacement/mechanism_quality.py`
measures the 10-20-qubit records again.

## Model Parameters

| Parameter | Value |
|---|---|
| code distance | smallest odd distance whose logical error, 0.03 (p / 0.01)^((d+1)/2) per location, meets the budget |
| T states per rotation | ceil(3 log2(1 / rotation error)) |
| factory | one T state every 15 logical cycles, with the smallest protocol that meets the output error |
| reference supply | 64 factories shared by 10,000 shot lanes |
| syndrome round | 0.4 us |
| reaction latency | 5 us of decoding and 7.8 us of communication |
| host feedback | 5 us per circuit evaluation |
| reliability contract | failure probability 1%, divided equally among logical, synthesis, and distillation faults, at a physical error rate of 0.001 |

## Workloads

| Domain | Circuit path | Native path | Quality target |
|---|---|---|---|
| `ml` | quantum feature map with a softmax head on the digits dataset | softmax, MLP, ridge, kernel ridge, nearest neighbors, and nearest centroid | accuracy loss up to 0.02 |
| `chemistry` | VQE with a hardware-efficient ansatz for H2 and a four-qubit molecular chain | dense and sparse eigensolvers | energy error up to 0.01 Ha |
| `optimization` | QAOA with one layer on ring, chordal, and ladder graphs | enumeration, greedy, local search, and annealing | approximation ratio loss up to 0.02 |
| `simulation` | first-order Trotter evolution of TFIM and Heisenberg chains | dense and Krylov evolution | observable error up to 0.01 |

## Outcomes

| Outcome in `08_ranking_sweep` | Meaning |
|---|---|
| `quality gate` | the record misses its quality target or does not cover the complete application loop |
| `rotation synthesis` | a fixed T count misses the synthesis budget |
| `factory protocol` | no protocol meets the required output error |
| `advantage` | the projected runtime is below the native deadline |
| `ranked` | the record has a first target and a successor |
