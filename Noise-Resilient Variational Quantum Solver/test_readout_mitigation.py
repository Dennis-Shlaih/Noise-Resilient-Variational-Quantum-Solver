
import numpy as np

from readout_mitigation import (
    build_readout_calibration_matrix,
    mitigate_counts,
)


def test_analytic_readout_mitigation():
    # Two qubits, each with a 20% symmetric readout error.
    p0 = 0.20
    p1 = 0.20

    # True state is always |00>.
    # Observed probabilities:
    # P(00) = 0.8 * 0.8 = 0.64
    # P(01) = 0.8 * 0.2 = 0.16
    # P(10) = 0.2 * 0.8 = 0.16
    # P(11) = 0.2 * 0.2 = 0.04

    counts = {
        "00": 6400,
        "01": 1600,
        "10": 1600,
        "11": 400,
    }

    mitigated = mitigate_counts(
        counts,
        num_qubits=2,
        p0=p0,
        p1=p1,
    )

    print("Observed probability of 00: 0.640000")
    print(
        "Mitigated probability of 00: "
        f"{mitigated['00']:.6f}"
    )

    assert np.isclose(mitigated["00"], 1.0)
    assert np.isclose(mitigated["01"], 0.0)
    assert np.isclose(mitigated["10"], 0.0)
    assert np.isclose(mitigated["11"], 0.0)

    print("Analytical readout mitigation test passed!")


if __name__ == "__main__":
    test_analytic_readout_mitigation()
