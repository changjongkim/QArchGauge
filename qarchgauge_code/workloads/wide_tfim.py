import math
import time

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply


def tfim_operator(qubits, coupling, field):
    dimension = 1 << qubits
    states = np.arange(dimension, dtype=np.uint64)
    diagonal = np.zeros(dimension, dtype=np.float64)
    for q in range(qubits - 1):
        zq = 1.0 - 2.0 * ((states >> np.uint64(q)) & np.uint64(1))
        zr = 1.0 - 2.0 * ((states >> np.uint64(q + 1)) & np.uint64(1))
        diagonal += coupling * zq * zr

    def matvec(vector):
        vector = np.asarray(vector).reshape(-1)
        output = diagonal * vector
        for q in range(qubits):
            output += field * vector[states ^ np.uint64(1 << q)]
        return output

    return LinearOperator(
        shape=(dimension, dimension),
        matvec=matvec,
        rmatvec=matvec,
        matmat=lambda matrix: np.column_stack(
            [matvec(matrix[:, index]) for index in range(matrix.shape[1])]
        ),
        dtype=np.complex128,
    )


def exact_krylov(qubits, coupling, field, evolution_time):
    dimension = 1 << qubits
    operator = tfim_operator(qubits, coupling, field)
    initial = np.zeros(dimension, dtype=np.complex128)
    initial[0] = 1.0
    start = time.perf_counter()
    final = expm_multiply(
        -1.0j * operator,
        initial,
        start=0.0,
        stop=evolution_time,
        num=2,
        endpoint=True,
        traceA=0.0,
    )[-1]
    return final, time.perf_counter() - start


def z0_expectation(state):
    probabilities = np.abs(state) ** 2
    half = probabilities.reshape(-1, 2)
    return float(np.sum(half[:, 0]) - np.sum(half[:, 1]))


def trotter_numpy(qubits, steps, coupling, field, evolution_time):
    dimension = 1 << qubits
    states = np.arange(dimension, dtype=np.uint64)
    diagonal = np.zeros(dimension, dtype=np.float64)
    for q in range(qubits - 1):
        zq = 1.0 - 2.0 * ((states >> np.uint64(q)) & np.uint64(1))
        zr = 1.0 - 2.0 * ((states >> np.uint64(q + 1)) & np.uint64(1))
        diagonal += coupling * zq * zr
    state = np.zeros(dimension, dtype=np.complex128)
    state[0] = 1.0
    dt = evolution_time / steps
    start = time.perf_counter()
    for _ in range(steps):
        state *= np.exp(-1.0j * dt * diagonal)
        cosine = math.cos(field * dt)
        sine = -1.0j * math.sin(field * dt)
        for q in range(qubits):
            stride = 1 << q
            view = state.reshape(-1, 2 * stride)
            low = view[:, :stride].copy()
            high = view[:, stride:].copy()
            view[:, :stride] = cosine * low + sine * high
            view[:, stride:] = sine * low + cosine * high
    return state, time.perf_counter() - start


def trotter_cupy(cp, qubits, steps, coupling, field, evolution_time):
    dimension = 1 << qubits
    states = cp.arange(dimension, dtype=cp.uint64)
    diagonal = cp.zeros(dimension, dtype=cp.float64)
    for q in range(qubits - 1):
        zq = 1.0 - 2.0 * ((states >> cp.uint64(q)) & cp.uint64(1))
        zr = 1.0 - 2.0 * ((states >> cp.uint64(q + 1)) & cp.uint64(1))
        diagonal += coupling * zq * zr
    state = cp.zeros(dimension, dtype=cp.complex128)
    state[0] = 1.0
    dt = evolution_time / steps
    cp.cuda.get_current_stream().synchronize()
    start = time.perf_counter()
    phase = cp.exp(-1.0j * dt * diagonal)
    cosine = math.cos(field * dt)
    sine = -1.0j * math.sin(field * dt)
    for _ in range(steps):
        state *= phase
        for q in range(qubits):
            stride = 1 << q
            view = state.reshape(-1, 2 * stride)
            low = view[:, :stride].copy()
            high = view[:, stride:].copy()
            view[:, :stride] = cosine * low + sine * high
            view[:, stride:] = sine * low + cosine * high
    final = cp.asnumpy(state)
    cp.cuda.get_current_stream().synchronize()
    return final, time.perf_counter() - start
