
from qiskit.quantum_info import Statevector


def compute_expectation(
    params,
    ansatz_fn,
    observable,
    *,
    num_qubits,
    reps=1
):
    """
    Compute the exact expectation value of an observable.

    Args:
        params: Variational circuit parameters.
        ansatz_fn: Function that constructs the quantum circuit.
        observable: Pauli or operator to evaluate.
        num_qubits: Number of qubits.
        reps: Number of ansatz repetitions.

    Returns:
        Real-valued expectation value.
    """

    qc = ansatz_fn(
        params,
        num_qubits=num_qubits,
        reps=reps
    )

    state = Statevector.from_instruction(qc)

    expectation = state.expectation_value(observable)

    return float(expectation.real)


if __name__ == "__main__":
    from qiskit.quantum_info import Pauli
    from ansatz import create_ansatz

    params = [0.1, 0.2]

    exp_val = compute_expectation(
        params,
        create_ansatz,
        Pauli("ZZ"),
        num_qubits=2,
        reps=1
    )

    print(f"Expectation Value: {exp_val:.4f}")
