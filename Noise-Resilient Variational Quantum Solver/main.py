
import matplotlib.pyplot as plt

from qiskit import transpile
from qiskit.quantum_info import Pauli, DensityMatrix
from qiskit_aer import AerSimulator

from ansatz import create_ansatz
from cost_function import compute_expectation
from optimizer import optimize_vqa
from noise_models import build_combined_noise_model


# Configuration
NUM_QUBITS = 2
DEPTH = 1

INITIAL_PARAMS = [0.1] * (NUM_QUBITS * DEPTH)

OBSERVABLE = Pauli("ZZ")


# -----------------------------
# Ideal Simulation
# -----------------------------

print("\nRunning Ideal Simulation")

ideal_cost_fn = lambda p: -compute_expectation(
    p,
    create_ansatz,
    OBSERVABLE,
    num_qubits=NUM_QUBITS,
    reps=DEPTH
)

ideal_result, ideal_history = optimize_vqa(
    ideal_cost_fn,
    INITIAL_PARAMS
)


# -----------------------------
# Noisy Simulation
# -----------------------------

print("\nRunning Noisy Simulation")

noise_model = build_combined_noise_model()

sim = AerSimulator(
    method="density_matrix",
    noise_model=noise_model
)


def compute_noisy_expectation(params):

    qc = create_ansatz(
        params,
        num_qubits=NUM_QUBITS,
        reps=DEPTH
    )

    qc.save_density_matrix()

    tqc = transpile(qc, sim)

    result = sim.run(tqc).result()

    final_dm = result.data(0)["density_matrix"]

    dm = DensityMatrix(final_dm)

    expectation = dm.expectation_value(OBSERVABLE).real

    return -float(expectation)


noisy_result, noisy_history = optimize_vqa(
    compute_noisy_expectation,
    INITIAL_PARAMS
)


# -----------------------------
# Plot Convergence
# -----------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    ideal_history,
    label="Ideal Simulation"
)

plt.plot(
    noisy_history,
    label="Noisy Simulation",
    linestyle="--"
)

plt.xlabel("Objective Evaluation")
plt.ylabel("Cost (Negative Expectation)")
plt.title("Cost Function Convergence (Ideal vs Noisy)")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/convergence.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# -----------------------------
# Final Results
# -----------------------------

print("\nFinal Results")

print("Ideal Parameters:", ideal_result.x)
print("Ideal Final Cost:", ideal_result.fun)
print("Ideal Evaluations:", ideal_result.nfev)

print("\nNoisy Parameters:", noisy_result.x)
print("Noisy Final Cost:", noisy_result.fun)
print("Noisy Evaluations:", noisy_result.nfev)
