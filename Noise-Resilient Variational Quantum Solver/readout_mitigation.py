
import numpy as np


def build_readout_calibration_matrix(num_qubits, p0=0.10, p1=0.10):
    """
    Build the full readout calibration matrix.

    Rows correspond to observed bitstrings.
    Columns correspond to true bitstrings.
    """
    if num_qubits < 1:
        raise ValueError("num_qubits must be at least 1.")

    if not (0 <= p0 < 0.5 and 0 <= p1 < 0.5):
        raise ValueError("Readout error probabilities must be in [0, 0.5).")

    single_qubit_matrix = np.array([
        [1 - p0, p1],
        [p0, 1 - p1],
    ])

    calibration_matrix = single_qubit_matrix

    for _ in range(num_qubits - 1):
        calibration_matrix = np.kron(
            calibration_matrix,
            single_qubit_matrix,
        )

    return calibration_matrix


def mitigate_readout_probabilities(
    observed_probabilities,
    num_qubits,
    p0=0.10,
    p1=0.10,
):
    """
    Recover estimated ideal probabilities from observed probabilities.

    The returned values are quasi-probabilities: finite-shot
    fluctuations can produce small negative values.
    """
    calibration_matrix = build_readout_calibration_matrix(
        num_qubits,
        p0,
        p1,
    )

    observed_probabilities = np.asarray(
        observed_probabilities,
        dtype=float,
    )

    expected_size = 2 ** num_qubits

    if observed_probabilities.size != expected_size:
        raise ValueError(
            f"Expected {expected_size} probabilities, "
            f"received {observed_probabilities.size}."
        )

    if not np.isclose(np.sum(observed_probabilities), 1.0):
        raise ValueError("Observed probabilities must sum to 1.")

    return np.linalg.solve(
        calibration_matrix,
        observed_probabilities,
    )


def mitigate_counts(counts, num_qubits, p0=0.10, p1=0.10):
    """
    Convert measurement counts into mitigated quasi-probabilities.

    Bitstrings use Qiskit's displayed classical-bit ordering.
    """
    total_shots = sum(counts.values())

    if total_shots <= 0:
        raise ValueError("Counts must contain at least one shot.")

    labels = [
        format(i, f"0{num_qubits}b")
        for i in range(2 ** num_qubits)
    ]

    observed_probabilities = np.zeros(2 ** num_qubits)

    for bitstring, count in counts.items():
        normalized_bitstring = bitstring.replace(" ", "")

        if len(normalized_bitstring) != num_qubits:
            raise ValueError(
                f"Unexpected bitstring length: {bitstring}"
            )

        index = int(normalized_bitstring, 2)
        observed_probabilities[index] += count / total_shots

    mitigated_probabilities = mitigate_readout_probabilities(
        observed_probabilities,
        num_qubits,
        p0,
        p1,
    )

    return {
        label: float(probability)
        for label, probability in zip(
            labels,
            mitigated_probabilities,
        )
    }


def mitigated_expected_cut(
    counts,
    edges,
    num_qubits,
    p0=0.10,
    p1=0.10,
):
    """Calculate the MaxCut expectation using mitigated probabilities."""
    probabilities = mitigate_counts(
        counts,
        num_qubits,
        p0,
        p1,
    )

    expected_cut = 0.0

    for bitstring, probability in probabilities.items():
        bits = bitstring[::-1]

        cut_value = sum(
            1 for u, v in edges
            if bits[u] != bits[v]
        )

        expected_cut += probability * cut_value

    return float(expected_cut)
