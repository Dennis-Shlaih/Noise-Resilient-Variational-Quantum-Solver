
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

from damage_metrics import calculate_damage_metrics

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
# Damage Metrics
# -------------------------------

print("\nCalculating Damage Metrics")

# The objective functions return negative expected cut values
# because COBYLA minimizes. Convert them back to positive values
# for the damage calculations.

def ideal_evaluator(params):
    return -ideal_cost_fn(params)


def noisy_evaluator(params):
    return -noisy_cost_fn(params)


damage_results = calculate_damage_metrics(
    ideal_evaluator=ideal_evaluator,
    noisy_evaluator=noisy_evaluator,
    ideal_params=ideal_result.x,
    noisy_params=noisy_result.x,
    max_cut_value=MAX_CUT_VALUE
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


print("\nDamage Metrics")

print("\nEstimate Bias")
print(
    "At Ideal Parameters: "
    f"{damage_results['estimate_bias_at_ideal_params']:.6f}"
)
print(
    "At Noisy Parameters: "
    f"{damage_results['estimate_bias_at_noisy_params']:.6f}"
)

print("\nParameter Damage")
print(
    "Ideal Cut at Ideal Parameters: "
    f"{damage_results['ideal_cut_at_ideal_params']:.6f}"
)
print(
    "Ideal Cut at Noisy Parameters: "
    f"{damage_results['ideal_cut_at_noisy_params']:.6f}"
)
print(
    "Absolute Parameter Damage: "
    f"{damage_results['parameter_damage']:.6f}"
)
print(
    "Normalized Parameter Damage: "
    f"{damage_results['normalized_parameter_damage']:.6f}"
)

print(
    "Signed Bias at Noisy Parameters: "
    f"{damage_results['signed_bias_at_noisy_params']:.6f}"
)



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
