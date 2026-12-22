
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


if __name__ == "__main__":
    params = [0.1, 0.2]

    qc = create_ansatz(
        params,
        num_qubits=2,
        reps=1
    )

    print(qc.draw())
