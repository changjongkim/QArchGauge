import math

CORE_CELLS = 7


def trotter_operands(qubits, steps):
    operands = []
    for _ in range(steps):
        for left in range(qubits - 1):
            operands += [(left, left + 1), (left + 1,), (left, left + 1)]
        operands += [(qubit,) for qubit in range(qubits)]
    return operands


def movement_cycles(operands, qubits, two_qubit_only):
    registers = []
    loads = stores = 0
    for targets in operands:
        if two_qubit_only and len(targets) == 1:
            continue
        for target in targets:
            if target in registers:
                registers.remove(target)
            else:
                loads += 1
                if len(registers) == 2:
                    registers.pop(0)
                    stores += 1
            registers.append(target)
    stores += len(registers)
    return (loads + stores) * math.ceil(7.0 * math.sqrt(qubits))


def core_cells(qubits):
    return {"conventional": 2 * qubits, "point_sam": qubits + CORE_CELLS}
