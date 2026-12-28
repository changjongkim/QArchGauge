import argparse
import json
import math
import os
import time

import numpy as np

import paths


def is_power_of_two(value):
    return value > 0 and (value & (value - 1)) == 0


def percentile(values, fraction):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    position = fraction * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def resolve_mpi_soname(mpi_extension, explicit):
    if explicit:
        return explicit
    env_value = os.environ.get("QARCHGAUGE_MPI_SONAME")
    if env_value:
        return env_value
    return "libmpi.so"


class DistributedStateVector:
    def __init__(self, args, comm, rank, world):
        import cupy as cp
        import mpi4py.MPI as mpi_extension
        import cuquantum
        from mpi4py import MPI
        from cuquantum import ComputeType, cudaDataType
        from cuquantum.bindings import custatevec as cusv

        self.args = args
        self.comm = comm
        self.rank = rank
        self.world = world
        self.cp = cp
        self.cusv = cusv
        self.MPI = MPI
        self.ComputeType = ComputeType
        self.cudaDataType = cudaDataType
        self.cuquantum_version = getattr(cuquantum, "__version__", "unknown")
        self.mpi_extension = mpi_extension.__file__
        self.n_global = int(math.log2(world))
        self.n_local = args.qubits - self.n_global
        if self.n_local < 4:
            raise ValueError("At least four local index bits are required")

        visible = cp.cuda.runtime.getDeviceCount()
        if visible < 1:
            raise RuntimeError("No CUDA device is visible")
        device = 0 if visible == 1 else rank % visible
        cp.cuda.Device(device).use()
        self.device = int(device)
        self.visible_devices = int(visible)
        self.free_before, self.total_memory = cp.cuda.runtime.memGetInfo()

        self.sv_type = int(cudaDataType.CUDA_C_32F)
        self.matrix_type = int(cudaDataType.CUDA_C_32F)
        self.compute_type = int(ComputeType.COMPUTE_32F)
        self.layout = int(cusv.MatrixLayout.ROW)
        self.local_length = 1 << self.n_local
        self.local_state_bytes = self.local_length * np.dtype(np.complex64).itemsize
        self.transfer_workspace_bytes = args.transfer_workspace_mib * 2**20
        reserve = args.memory_reserve_mib * 2**20
        usable = int(self.free_before * args.max_free_fraction)
        requested = self.local_state_bytes + self.transfer_workspace_bytes + reserve
        if requested > usable:
            raise MemoryError(
                "preflight rejects local shard: requested={} usable={}".format(
                    requested, usable
                )
            )

        self.handle = None
        self.communicator = None
        self.scheduler = None
        self.worker = None
        self.stream = None
        self.event = None
        self.state = None
        self.extra_workspace = None
        self.transfer_workspace = None
        self._gate_workspaces = []
        self.swap_records = []
        self.local_gate_records = []

        self.state = cp.zeros(self.local_length, dtype=cp.complex64)
        if rank == 0:
            self.state[0] = np.complex64(1.0)
        cp.cuda.get_current_stream().synchronize()

        self.stream = cp.cuda.Stream()
        self.event = cp.cuda.Event(disable_timing=True, interprocess=True)
        self.handle = cusv.create()
        cusv.set_stream(self.handle, self.stream.ptr)

        vendor_name = MPI.Get_library_version().splitlines()[0]
        mpi_vendor = MPI.get_vendor()
        if "MPICH" in mpi_vendor[0]:
            communicator_type = cusv.CommunicatorType.MPICH
        elif mpi_vendor[0] == "Open MPI":
            communicator_type = cusv.CommunicatorType.OPENMPI
        else:
            raise RuntimeError("Unsupported built-in communicator: {}".format(mpi_vendor))
        self.mpi_vendor = {
            "name": mpi_vendor[0],
            "version": list(mpi_vendor[1]),
            "library": vendor_name,
        }
        self.mpi_soname = resolve_mpi_soname(self.mpi_extension, args.mpi_soname)
        self.communicator = cusv.communicator_create(
            self.handle, communicator_type, self.mpi_soname
        )

        self.worker, extra_size, min_transfer_size = cusv.sv_swap_worker_create(
            self.handle,
            self.communicator,
            self.state.data.ptr,
            rank,
            self.event.ptr,
            self.sv_type,
            self.stream.ptr,
        )
        self.extra_workspace_bytes = int(extra_size)
        self.min_transfer_workspace_bytes = int(min_transfer_size)
        if self.extra_workspace_bytes:
            self.extra_workspace = cp.cuda.alloc(self.extra_workspace_bytes)
            cusv.sv_swap_worker_set_extra_workspace(
                self.handle,
                self.worker,
                self.extra_workspace.ptr,
                self.extra_workspace_bytes,
            )
        self.transfer_workspace_bytes = max(
            self.transfer_workspace_bytes, self.min_transfer_workspace_bytes
        )
        self.transfer_workspace = cp.cuda.alloc(self.transfer_workspace_bytes)
        cusv.sv_swap_worker_set_transfer_workspace(
            self.handle,
            self.worker,
            self.transfer_workspace.ptr,
            self.transfer_workspace_bytes,
        )

    def close(self):
        cp = self.cp
        if self.stream is not None:
            self.stream.synchronize()
        if self.scheduler is not None:
            self.cusv.dist_index_bit_swap_scheduler_destroy(
                self.handle, self.scheduler
            )
            self.scheduler = None
        if self.worker is not None:
            self.cusv.sv_swap_worker_destroy(self.handle, self.worker)
            self.worker = None
        if self.communicator is not None:
            self.cusv.communicator_destroy(self.handle, self.communicator)
            self.communicator = None
        if self.handle is not None:
            self.cusv.destroy(self.handle)
            self.handle = None
        self.state = None
        self._gate_workspaces.clear()
        self.extra_workspace = None
        self.transfer_workspace = None
        cp.get_default_memory_pool().free_all_blocks()

    def apply_gate(self, name, matrix, targets, controls=None):
        controls = [] if controls is None else list(controls)
        values = [1] * len(controls)
        contiguous = np.ascontiguousarray(matrix, dtype=np.complex64)
        workspace_size = self.cusv.apply_matrix_get_workspace_size(
            self.handle,
            self.sv_type,
            self.n_local,
            contiguous.ctypes.data,
            self.matrix_type,
            self.layout,
            0,
            len(targets),
            len(controls),
            self.compute_type,
        )
        workspace = self.cp.cuda.alloc(workspace_size) if workspace_size else None
        if workspace is not None:
            self._gate_workspaces.append(workspace)
        self.comm.Barrier()
        started = time.perf_counter()
        self.cusv.apply_matrix(
            self.handle,
            self.state.data.ptr,
            self.sv_type,
            self.n_local,
            contiguous.ctypes.data,
            self.matrix_type,
            self.layout,
            0,
            list(targets),
            len(targets),
            controls,
            values,
            len(controls),
            self.compute_type,
            0 if workspace is None else workspace.ptr,
            workspace_size,
        )
        self.stream.synchronize()
        self.comm.Barrier()
        elapsed = time.perf_counter() - started
        elapsed_max = self.comm.allreduce(elapsed, op=self.MPI.MAX)
        if self.rank == 0:
            self.local_gate_records.append(
                {
                    "gate": name,
                    "targets": list(targets),
                    "controls": controls,
                    "elapsed_max_sec": float(elapsed_max),
                }
            )

    def distributed_swap(self, local_bit, global_bit, label):
        if self.scheduler is not None:
            self.cusv.dist_index_bit_swap_scheduler_destroy(
                self.handle, self.scheduler
            )
        self.scheduler = self.cusv.dist_index_bit_swap_scheduler_create(
            self.handle, self.n_global, self.n_local
        )
        pairs = [(int(local_bit), int(global_bit))]
        n_batches = self.cusv.dist_index_bit_swap_scheduler_set_index_bit_swaps(
            self.handle, self.scheduler, pairs, 1, [], [], 0
        )
        self.comm.Barrier()
        started = time.perf_counter()
        transfer_elements = 0
        peers = []
        for batch_index in range(int(n_batches)):
            params = self.cusv.dist_index_bit_swap_scheduler_get_parameters(
                self.handle, self.scheduler, batch_index, self.rank
            )
            peer = int(params.dst_sub_sv_index.item())
            count = int(params.transfer_size.item())
            peers.append(peer)
            transfer_elements += count
            self.cusv.sv_swap_worker_set_parameters(
                self.handle, self.worker, params, peer
            )
            self.cusv.sv_swap_worker_execute(
                self.handle, self.worker, 0, count
            )
        self.stream.synchronize()
        self.comm.Barrier()
        elapsed = time.perf_counter() - started
        elapsed_max = self.comm.allreduce(elapsed, op=self.MPI.MAX)
        elapsed_median = percentile(self.comm.allgather(elapsed), 0.5)
        transferred_bytes = transfer_elements * np.dtype(np.complex64).itemsize
        aggregate_bytes = self.comm.allreduce(transferred_bytes, op=self.MPI.SUM)
        if self.rank == 0:
            self.swap_records.append(
                {
                    "label": label,
                    "local_bit": int(local_bit),
                    "global_bit": int(global_bit),
                    "swap_batches": int(n_batches),
                    "rank0_peers": peers,
                    "selected_bytes_per_rank0": int(transferred_bytes),
                    "selected_bytes_all_ranks": int(aggregate_bytes),
                    "elapsed_median_sec": float(elapsed_median),
                    "elapsed_max_sec": float(elapsed_max),
                }
            )
        self.cusv.dist_index_bit_swap_scheduler_destroy(
            self.handle, self.scheduler
        )
        self.scheduler = None

    def run_ghz(self):
        inv_sqrt2 = np.float32(1.0 / math.sqrt(2.0))
        h_gate = np.array(
            [[inv_sqrt2, inv_sqrt2], [inv_sqrt2, -inv_sqrt2]],
            dtype=np.complex64,
        )
        x_gate = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex64)
        self.apply_gate("H", h_gate, [0])
        self.apply_gate("CNOT", x_gate, [1], controls=[0])
        self.apply_gate("CNOT", x_gate, [2], controls=[0])

        swap_local_bit = self.n_local - 1
        for offset in range(self.n_global):
            global_bit = self.n_local + offset
            self.distributed_swap(
                swap_local_bit, global_bit, "global_q{}_in".format(offset)
            )
            self.apply_gate(
                "CNOT-global-q{}".format(offset),
                x_gate,
                [swap_local_bit],
                controls=[0],
            )
            self.distributed_swap(
                swap_local_bit, global_bit, "global_q{}_out".format(offset)
            )

    def validate(self):
        cp = self.cp
        abs2 = self.state.real * self.state.real + self.state.imag * self.state.imag
        local_norm = float(cp.sum(abs2, dtype=cp.float64).get())
        local_z0 = float(
            (
                cp.sum(abs2[0::2], dtype=cp.float64)
                - cp.sum(abs2[1::2], dtype=cp.float64)
            ).get()
        )
        top_global_sign = 1.0 if ((self.rank >> (self.n_global - 1)) & 1) == 0 else -1.0
        norm = self.comm.allreduce(local_norm, op=self.MPI.SUM)
        z0 = self.comm.allreduce(local_z0, op=self.MPI.SUM)
        z_global = self.comm.allreduce(
            top_global_sign * local_norm, op=self.MPI.SUM
        )
        z_correlation = self.comm.allreduce(
            top_global_sign * local_z0, op=self.MPI.SUM
        )
        del abs2

        expected_local_index = (1 << 3) - 1
        amp_zero = complex(self.state[0].get()) if self.rank == 0 else 0.0j
        amp_one = (
            complex(self.state[expected_local_index].get())
            if self.rank == self.world - 1
            else 0.0j
        )
        amp_zero = self.comm.allreduce(amp_zero, op=self.MPI.SUM)
        amp_one = self.comm.allreduce(amp_one, op=self.MPI.SUM)
        expected_support = abs(amp_zero) ** 2 + abs(amp_one) ** 2
        ghz_fidelity = abs((amp_zero + amp_one) / math.sqrt(2.0)) ** 2
        tolerance = self.args.validation_tolerance
        checks = {
            "norm": abs(norm - 1.0) <= tolerance,
            "expected_support": abs(expected_support - 1.0) <= tolerance,
            "ghz_fidelity": abs(ghz_fidelity - 1.0) <= tolerance,
            "z0_expectation": abs(z0) <= tolerance,
            "top_global_z_expectation": abs(z_global) <= tolerance,
            "z0_top_global_correlation": abs(z_correlation - 1.0) <= tolerance,
        }
        return {
            "pass": all(checks.values()),
            "tolerance": tolerance,
            "checks": checks,
            "norm": float(norm),
            "expected_support_probability": float(expected_support),
            "ghz_fidelity": float(ghz_fidelity),
            "z0_expectation": float(z0),
            "top_global_z_expectation": float(z_global),
            "z0_top_global_correlation": float(z_correlation),
            "expected_amplitude_zero": [float(amp_zero.real), float(amp_zero.imag)],
            "expected_amplitude_one": [float(amp_one.real), float(amp_one.imag)],
            "expected_second_rank": self.world - 1,
            "expected_second_local_index": expected_local_index,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qubits", type=int, required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--transfer-workspace-mib", type=int, default=64)
    parser.add_argument("--memory-reserve-mib", type=int, default=1024)
    parser.add_argument("--max-free-fraction", type=float, default=0.92)
    parser.add_argument("--validation-tolerance", type=float, default=2e-5)
    parser.add_argument("--mpi-soname", default=None)
    args = parser.parse_args()

    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, world = comm.Get_rank(), comm.Get_size()
    if world < 2 or not is_power_of_two(world):
        raise SystemExit("the number of ranks must be a power of two greater than one")
    if args.qubits <= int(math.log2(world)):
        raise SystemExit("the qubit count must exceed the number of global index bits")

    runner = DistributedStateVector(args, comm, rank, world)
    try:
        comm.Barrier()
        started = time.perf_counter()
        runner.run_ghz()
        comm.Barrier()
        elapsed = comm.allreduce(time.perf_counter() - started, op=MPI.MAX)
        validation = runner.validate()
        usable = comm.allreduce(int(runner.free_before * args.max_free_fraction), op=MPI.MIN)
    finally:
        runner.close()
    if not validation["pass"]:
        raise RuntimeError("the distributed circuit failed validation")
    if rank != 0:
        return

    state_bytes = (1 << args.qubits) * np.dtype(np.complex64).itemsize
    swap_time = sum(row["elapsed_max_sec"] for row in runner.swap_records)
    result = {
        "qubits": args.qubits,
        "ranks": world,
        "state_gib": state_bytes / 2**30,
        "fits_one_gpu": state_bytes <= usable,
        "minimum_gpus": math.ceil(state_bytes / usable),
        "circuit_sec": elapsed,
        "swap_sec": swap_time,
        "swap_share": swap_time / elapsed,
        "validation": validation,
        "swap_records": runner.swap_records,
        "local_gate_records": runner.local_gate_records,
    }
    name = args.output or os.path.join(
        paths.RESULTS, "03_distributed_circuit", "ghz_{}q_{}gpus.json".format(args.qubits, world))
    os.makedirs(os.path.dirname(name), exist_ok=True)
    with open(name, "w") as handle:
        json.dump(result, handle, indent=2)
    print("{} qubits on {} GPUs: fidelity {:.8f}, {} swaps, swap share {:.3f}".format(
        args.qubits, world, validation["ghz_fidelity"], len(runner.swap_records), result["swap_share"]))


if __name__ == "__main__":
    main()
