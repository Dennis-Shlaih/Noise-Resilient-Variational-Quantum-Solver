from qiskit_aer.noise import (
    NoiseModel,
    depolarizing_error,
    thermal_relaxation_error,
    ReadoutError
)


# --------------------------------
# Noise configuration
# --------------------------------

T1 = 50
T2 = 30

GATE_TIME_1Q = 0.1
GATE_TIME_2Q = 0.3

DEPOLARIZING_1Q = 0.15
DEPOLARIZING_2Q = 0.25

READOUT_P0 = 0.10
READOUT_P1 = 0.10

ONE_QUBIT_GATES = ["ry", "rz", "sx"]
TWO_QUBIT_GATES = ["cx"]
BASIS_GATES = ["cx", "id", "rz", "sx", "ry"]


# --------------------------------
# Readout error
# --------------------------------

def add_readout_error(
    noise_model,
    p0=READOUT_P0,
    p1=READOUT_P1
):
    error = ReadoutError([
        [1 - p0, p0],
        [p1, 1 - p1]
    ])

    noise_model.add_all_qubit_readout_error(error)


# --------------------------------
# Individual noise models
# --------------------------------

def build_readout_noise_model():
    """Readout errors only."""

    noise_model = NoiseModel(basis_gates=BASIS_GATES)

    add_readout_error(noise_model)

    return noise_model


def build_1q_depolarizing_noise_model():
    """Single-qubit depolarizing errors only."""

    noise_model = NoiseModel(basis_gates=BASIS_GATES)

    error = depolarizing_error(DEPOLARIZING_1Q, 1)

    noise_model.add_all_qubit_quantum_error(
        error,
        ONE_QUBIT_GATES
    )

    return noise_model


def build_2q_depolarizing_noise_model():
    """Two-qubit depolarizing errors only."""

    noise_model = NoiseModel(basis_gates=BASIS_GATES)

    error = depolarizing_error(DEPOLARIZING_2Q, 2)

    noise_model.add_all_qubit_quantum_error(
        error,
        TWO_QUBIT_GATES
    )

    return noise_model


def build_thermal_noise_model():
    """Thermal relaxation errors only."""

    noise_model = NoiseModel(basis_gates=BASIS_GATES)

    # Single-qubit thermal relaxation.
    thermal_1q = thermal_relaxation_error(
        T1,
        T2,
        GATE_TIME_1Q
    )

    noise_model.add_all_qubit_quantum_error(
        thermal_1q,
        ONE_QUBIT_GATES
    )

    # Two-qubit thermal relaxation.
    thermal_2q = thermal_relaxation_error(
        T1,
        T2,
        GATE_TIME_2Q
    ).expand(
        thermal_relaxation_error(
            T1,
            T2,
            GATE_TIME_2Q
        )
    )

    noise_model.add_all_qubit_quantum_error(
        thermal_2q,
        TWO_QUBIT_GATES
    )

    return noise_model


# --------------------------------
# Combined noise model
# --------------------------------

def build_combined_noise_model():
    """All noise sources combined."""

    noise_model = NoiseModel(basis_gates=BASIS_GATES)

    # Single-qubit depolarizing + thermal errors.
    thermal_1q = thermal_relaxation_error(
        T1,
        T2,
        GATE_TIME_1Q
    )

    for gate in ONE_QUBIT_GATES:
        dep_error = depolarizing_error(
            DEPOLARIZING_1Q,
            1
        )

        combined_error = dep_error.compose(thermal_1q)

        noise_model.add_all_qubit_quantum_error(
            combined_error,
            [gate]
        )

    # Two-qubit depolarizing + thermal errors.
    dep_2q = depolarizing_error(
        DEPOLARIZING_2Q,
        2
    )

    thermal_2q = thermal_relaxation_error(
        T1,
        T2,
        GATE_TIME_2Q
    ).expand(
        thermal_relaxation_error(
            T1,
            T2,
            GATE_TIME_2Q
        )
    )

    combined_2q = dep_2q.compose(thermal_2q)

    noise_model.add_all_qubit_quantum_error(
        combined_2q,
        TWO_QUBIT_GATES
    )

    add_readout_error(noise_model)

    return noise_model
