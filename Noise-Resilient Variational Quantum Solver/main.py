
import os
import matplotlib.pyplot as plt

from qiskit import transpile
from qiskit.quantum_info import DensityMatrix

from qiskit_aer import AerSimulator

from ansatz import create_qaoa_ansatz
from cost_function import compute_expectation
from optimizer import optimize_vqa
from noise_models import build_combined_noise_model

from maxcut import (
    NUM_QUBITS,
    EDGES,
    MAX_CUT_VALUE,
    build_maxcut_hamiltonian
)


# QAOA configuration
DEPTH = 1

INITIAL_GAMMAS = [0.1] * DEPTH
INITIAL_BETAS = [0.1] * DEPTH

INITIAL_PARAMS = INITIAL_GAMMAS + INITIAL_BETAS

HAMILTONIAN = build_maxcut_hamiltonian()


def build_ansatz(params):
    gammas = params[:DEPTH]
    betas = params[DEPTH:]

    return create_qaoa_ansatz(
        gammas,
        betas,
        num_qubits=NUM_QUBITS,
        edges=EDGES
    )


# -------------------------------
# Ideal Simulation
# -------------------------------

print("\nRunning Ideal MaxCut Simulation")

def ideal_cost_fn(params):
    qc = build_ansatz(params)

    from qiskit.quantum_info import Statevector

    state = Statevector.from_instruction(qc)
    expected_cut = state.expectation_value(HAMILTONIAN).real

    return -float(expected_cut)


ideal_result, ideal_history = optimize_vqa(
    ideal_cost_fn,
    INITIAL_PARAMS
)


# -------------------------------
# Noisy Simulation
# -------------------------------

print("\nRunning Noisy MaxCut Simulation")

noise_model = build_combined_noise_model()

sim = AerSimulator(
    method="density_matrix",
    noise_model=noise_model
)


def noisy_cost_fn(params):
    qc = build_ansatz(params)

    qc.save_density_matrix()

    tqc = transpile(qc, sim)

    result = sim.run(tqc).result()

    final_dm = result.data(0)["density_matrix"]
    dm = DensityMatrix(final_dm)

    expected_cut = dm.expectation_value(HAMILTONIAN).real

    return -float(expected_cut)


noisy_result, noisy_history = optimize_vqa(
    noisy_cost_fn,
    INITIAL_PARAMS
)


# -------------------------------
# Results
# -------------------------------

ideal_cut = -ideal_result.fun
noisy_cut = -noisy_result.fun

ideal_ratio = ideal_cut / MAX_CUT_VALUE
noisy_ratio = noisy_cut / MAX_CUT_VALUE

print("\nFinal MaxCut Results")

print(f"Known Optimal Cut: {MAX_CUT_VALUE}")

print("\nIdeal Simulation")
print(f"Expected Cut Value: {ideal_cut:.6f}")
print(f"Approximation Ratio: {ideal_ratio:.6f}")
print(f"Optimal Parameters: {ideal_result.x}")
print(f"Function Evaluations: {ideal_result.nfev}")

print("\nNoisy Simulation")
print(f"Expected Cut Value: {noisy_cut:.6f}")
print(f"Approximation Ratio: {noisy_ratio:.6f}")
print(f"Optimal Parameters: {noisy_result.x}")
print(f"Function Evaluations: {noisy_result.nfev}")


# -------------------------------
# Convergence Plot
# -------------------------------

os.makedirs("results", exist_ok=True)

plt.figure(figsize=(9, 5))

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
plt.ylabel("Negative Expected Cut Value")
plt.title("QAOA MaxCut Convergence: Ideal vs Noisy")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/maxcut_convergence.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()
