
from qiskit import QuantumCircuit


def create_ansatz(params, num_qubits, reps=1):
    """
    Create a parameterized variational quantum circuit.

    Args:
        params: Rotation angles for each qubit and repetition.
        num_qubits: Number of qubits.
        reps: Number of circuit layers.

    Returns:
        Parameterized QuantumCircuit.
    """

    if num_qubits < 1:
        raise ValueError("num_qubits must be at least 1")

    if reps < 1:
        raise ValueError("reps must be at least 1")

    expected_params = num_qubits * reps

    if len(params) != expected_params:
        raise ValueError(
            f"Expected {expected_params} parameters, "
            f"received {len(params)}"
        )

    qc = QuantumCircuit(num_qubits)

    param_index = 0

    for _ in range(reps):

        # Apply RY rotations to every qubit
        for qubit in range(num_qubits):
            qc.ry(params[param_index], qubit)
            param_index += 1

        # Entangle neighboring qubits
        for qubit in range(num_qubits - 1):
            qc.cx(qubit, qubit + 1)

    return qc


def create_qaoa_ansatz(gammas, betas, num_qubits, edges):
    """
    Create a QAOA circuit for MaxCut.

    gammas: Cost-layer parameters.
    betas: Mixer-layer parameters.
    """
    from qiskit import QuantumCircuit

    if num_qubits < 1:
        raise ValueError("num_qubits must be at least 1")

    if len(gammas) != len(betas):
        raise ValueError("gammas and betas must have equal lengths")

    if not gammas:
        raise ValueError("QAOA requires at least one layer")

    qc = QuantumCircuit(num_qubits)

    # Initial equal superposition.
    for qubit in range(num_qubits):
        qc.h(qubit)

    # Apply each QAOA layer.
    for gamma, beta in zip(gammas, betas):

        # Cost unitary for MaxCut.
        for u, v in edges:
            qc.rzz(-gamma, u, v)

        # Mixer unitary.
        for qubit in range(num_qubits):
            qc.rx(2 * beta, qubit)

    return qc



if __name__ == "__main__":
    params = [0.1, 0.2]

    qc = create_ansatz(
        params,
        num_qubits=2,
        reps=1
    )

    print(qc.draw())
