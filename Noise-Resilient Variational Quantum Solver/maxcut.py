
from qiskit.quantum_info import SparsePauliOp

# Complete graph K4: every pair of vertices has an edge.
NUM_QUBITS = 4

EDGES = [
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
]

MAX_CUT_VALUE = 4


def build_maxcut_hamiltonian(num_qubits=NUM_QUBITS, edges=EDGES):
    """
    Build the MaxCut Hamiltonian:

        C = sum_edges (I - Z_i Z_j) / 2

    Its expectation value is the expected number of cut edges.
    """
    terms = []

    for u, v in edges:
        if not (0 <= u < num_qubits and 0 <= v < num_qubits):
            raise ValueError("Edge contains an invalid vertex.")

        if u == v:
            raise ValueError("Self-loops are not supported.")

        # Qiskit Pauli labels use reversed qubit ordering.
        label = ["I"] * num_qubits
        label[num_qubits - 1 - u] = "Z"
        label[num_qubits - 1 - v] = "Z"

        terms.append(("I" * num_qubits, 0.5))
        terms.append(("".join(label), -0.5))

    return SparsePauliOp.from_list(terms)


if __name__ == "__main__":
    hamiltonian = build_maxcut_hamiltonian()

    print("MaxCut Hamiltonian:")
    print(hamiltonian)
    print(f"Number of vertices: {NUM_QUBITS}")
    print(f"Number of edges: {len(EDGES)}")
    print(f"Known maximum cut: {MAX_CUT_VALUE}")
