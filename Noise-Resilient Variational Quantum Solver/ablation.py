
import csv
import json
import os

import numpy as np
from scipy.optimize import minimize
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Statevector
from ansatz import create_qaoa_ansatz
from maxcut import (
    EDGES,
    NUM_QUBITS,
    MAX_CUT_VALUE,
    build_maxcut_hamiltonian,
)
from noise_models import (
    BASIS_GATES,
    READOUT_P0,
    READOUT_P1,
    build_readout_noise_model,
    build_1q_depolarizing_noise_model,
    build_2q_depolarizing_noise_model,
    build_thermal_noise_model,
)

from readout_mitigation import mitigated_expected_cut


# Experiment configuration
SHOTS = 8192
INITIAL_PARAMS = np.array([0.1, 0.1])
RANDOM_SEED = 42
FINAL_EVALUATION_BATCHES = 10

OPTIMIZER_OPTIONS = {
    "maxiter": 200,
    "rhobeg": 0.5,
    "tol": 1e-4,
}

RESULTS_DIR = "results"
CSV_PATH = os.path.join(RESULTS_DIR, "ablation_results.csv")

HAMILTONIAN = build_maxcut_hamiltonian()


def build_circuit(params):
    """Build the p=1 QAOA circuit for the given [gamma, beta]."""
    gamma, beta = params

    return create_qaoa_ansatz(
        gammas=[float(gamma)],
        betas=[float(beta)],
        num_qubits=NUM_QUBITS,
        edges=EDGES,
    )


def exact_cut_value(params):
    """Calculate the exact expected cut using statevector simulation."""
    circuit = build_circuit(params)
    state = Statevector.from_instruction(circuit)

    return float(np.real(state.expectation_value(HAMILTONIAN)))


def cut_value_from_bitstring(bitstring):
    """
    Calculate the MaxCut value for one measured bitstring.

    Qiskit displays classical bitstrings with the highest-indexed
    classical bit on the left. Reverse the string so index 0
    corresponds to qubit 0.
    """
    bits = bitstring.replace(" ", "")[::-1]

    cut_value = 0
    for u, v in EDGES:
        if bits[u] != bits[v]:
            cut_value += 1

    return cut_value


def expected_cut_from_counts(counts):
    """Calculate the sample mean MaxCut value from measurement counts."""
    total_shots = sum(counts.values())

    if total_shots == 0:
        raise ValueError("No measurement shots were returned.")

    total_cut_value = sum(
        count * cut_value_from_bitstring(bitstring)
        for bitstring, count in counts.items()
    )

    return total_cut_value / total_shots


def make_noisy_evaluator(noise_model, seed, mitigate_readout=False):
    """
    Create a shot-based noisy evaluator.

    Each objective evaluation uses a different simulator seed.
    This avoids reusing the exact same measurement sample at every
    optimizer evaluation.
    """
    simulator = AerSimulator(noise_model=noise_model)
    evaluation_count = 0

    def evaluate(params):
        nonlocal evaluation_count

        circuit = build_circuit(params)
        circuit.measure_all()

        compiled_circuit = transpile(
            circuit,
            basis_gates=BASIS_GATES,
            optimization_level=1,
        )

        current_seed = seed + evaluation_count
        evaluation_count += 1

        result = simulator.run(
            compiled_circuit,
            shots=SHOTS,
            seed_simulator=current_seed,
        ).result()

        counts = result.get_counts()
        if mitigate_readout:
            return mitigated_expected_cut(
                counts,
                edges=EDGES,
                num_qubits=NUM_QUBITS,
                p0=READOUT_P0,
                p1=READOUT_P1,
            )

        return expected_cut_from_counts(counts)
    return evaluate

def optimize_evaluator(evaluator):
    """Optimize an evaluator that returns a positive expected cut."""
    evaluations = []

    def objective(params):
        cut_value = evaluator(params)
        evaluations.append(cut_value)
        return -cut_value

    result = minimize(
        objective,
        INITIAL_PARAMS.copy(),
        method="COBYLA",
        options=OPTIMIZER_OPTIONS,
    )

    return {
        "params": result.x,
        "cut_value": -float(result.fun),
        "function_evaluations": result.nfev,
        "optimizer_result": result,
    }



def run_ablation_condition(name, noisy_evaluator, ideal_params):
    """Optimize one noisy condition and evaluate its optimum repeatedly."""
    print(f"\nRunning {name}...")

    optimization = optimize_evaluator(noisy_evaluator)
    noisy_params = optimization["params"]

    # Independently evaluate the optimized parameters multiple times.
    final_samples = np.array([
        noisy_evaluator(noisy_params)
        for _ in range(FINAL_EVALUATION_BATCHES)
    ])

    mean_noisy_cut = float(np.mean(final_samples))
    std_noisy_cut = float(np.std(final_samples, ddof=1))

    # Evaluate both parameter sets using the exact ideal objective.
    ideal_cut_at_ideal_params = exact_cut_value(ideal_params)
    ideal_cut_at_noisy_params = exact_cut_value(noisy_params)

    # Estimate bias using the repeated-sample mean.
    estimate_bias = abs(
        mean_noisy_cut - ideal_cut_at_noisy_params
    )

    # Parameter damage isolates the effect of changing parameters.
    parameter_damage = (
        ideal_cut_at_ideal_params - ideal_cut_at_noisy_params
    )

    normalized_parameter_damage = (
        parameter_damage / MAX_CUT_VALUE
    )

    result = {
        "condition": name,
        "expected_cut": mean_noisy_cut,
        "cut_std": std_noisy_cut,
        "approximation_ratio": mean_noisy_cut / MAX_CUT_VALUE,
        "optimal_params": json.dumps(
            [float(value) for value in noisy_params]
        ),
        "function_evaluations": optimization["function_evaluations"],
        "final_evaluation_batches": FINAL_EVALUATION_BATCHES,
        "estimate_bias": estimate_bias,
        "parameter_damage": parameter_damage,
        "normalized_parameter_damage": normalized_parameter_damage,
    }

    print(f"Expected cut (mean): {mean_noisy_cut:.6f}")
    print(f"Expected cut (std):  {std_noisy_cut:.6f}")
    print(f"Approximation ratio: {result['approximation_ratio']:.6f}")
    print(f"Optimal parameters: {noisy_params}")
    print(f"Function evaluations: {result['function_evaluations']}")
    print(f"Final evaluation batches: {FINAL_EVALUATION_BATCHES}")
    print(f"Estimate bias: {estimate_bias:.6f}")
    print(f"Parameter damage: {parameter_damage:.6f}")

    return result



def save_results(results):
    """Save all ablation results to a CSV file."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    fieldnames = [
        "condition",
        "expected_cut",
        "cut_std",
        "approximation_ratio",
        "optimal_params",
        "function_evaluations",
        "final_evaluation_batches",
        "estimate_bias",
        "parameter_damage",
        "normalized_parameter_damage",
    ]

    with open(CSV_PATH, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {CSV_PATH}")


def main():
    print("=" * 60)
    print("NOISE ABLATION EXPERIMENT")
    print("=" * 60)

    print(f"Graph: K4")
    print(f"Qubits: {NUM_QUBITS}")
    print(f"Known optimal cut: {MAX_CUT_VALUE}")
    print(f"Shots per noisy evaluation: {SHOTS}")
    print(f"Random seed: {RANDOM_SEED}")

    # First obtain the ideal reference solution.
    print("\nOptimizing ideal reference...")

    ideal_optimization = optimize_evaluator(exact_cut_value)
    ideal_params = ideal_optimization["params"]
    ideal_cut = ideal_optimization["cut_value"]

    print(f"Ideal expected cut: {ideal_cut:.6f}")
    print(f"Ideal approximation ratio: {ideal_cut / MAX_CUT_VALUE:.6f}")
    print(f"Ideal optimal parameters: {ideal_params}")
    print(
        "Ideal function evaluations: "
        f"{ideal_optimization['function_evaluations']}"
    )

    # Construct the four isolated noise conditions.
    noise_conditions = [
        ("Readout-only", build_readout_noise_model(), False),
        ("Readout-only (mitigated)", build_readout_noise_model(), True),
        ("1Q depolarizing-only", build_1q_depolarizing_noise_model(), False),
        ("2Q depolarizing-only", build_2q_depolarizing_noise_model(), False),
        ("Thermal-only", build_thermal_noise_model(), False),
    ]

    results = [
        {
            "condition": "Ideal",
            "expected_cut": ideal_cut,
            "approximation_ratio": ideal_cut / MAX_CUT_VALUE,
            "optimal_params": json.dumps(
                [float(value) for value in ideal_params]
            ),
            "function_evaluations": ideal_optimization["function_evaluations"],
            "estimate_bias": 0.0,
            "parameter_damage": 0.0,
            "normalized_parameter_damage": 0.0,
            "cut_std": 0.0,
            "final_evaluation_batches": 0,
        }
    ]

    for index, (name, noise_model, use_mitigation) in enumerate(noise_conditions):
        evaluator = make_noisy_evaluator(
            noise_model,
            seed=RANDOM_SEED + (index * 100_000),
            mitigate_readout=use_mitigation,
        )

        condition_result = run_ablation_condition(
            name,
            evaluator,
            ideal_params,
        )
        results.append(condition_result)
        save_results(results)

    print("\n" + "=" * 60)
    print("ABLATION SUMMARY")
    print("=" * 60)

    for result in results:
        print(
            f"{result['condition']:24s} "
            f"Cut: {result['expected_cut']:.6f} "
            f"+/- {result['cut_std']:.6f}  "
            f"Ratio: {result['approximation_ratio']:.6f}"
        )


if __name__ == "__main__":
    main()
