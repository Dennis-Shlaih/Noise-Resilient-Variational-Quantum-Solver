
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


# --------------------------------
# Experiment configuration
# --------------------------------

SHOTS = 8192
NUM_SEEDS = 20
INITIAL_PARAMS = np.array([0.1, 0.1])
RANDOM_SEED = 42

# Optimization and final evaluation use separate seed ranges.
FINAL_SEED_OFFSET = 50_000

BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 2026

OPTIMIZER_OPTIONS = {
    "maxiter": 200,
    "rhobeg": 0.5,
    "tol": 1e-4,
}

RESULTS_DIR = "results"

RAW_RESULTS_PATH = os.path.join(
    RESULTS_DIR,
    "multi_seed_results.csv",
)

SUMMARY_PATH = os.path.join(
    RESULTS_DIR,
    "multi_seed_summary.csv",
)

COMPARISONS_PATH = os.path.join(
    RESULTS_DIR,
    "multi_seed_comparisons.csv",
)

HAMILTONIAN = build_maxcut_hamiltonian()


# --------------------------------
# Circuit and ideal evaluation
# --------------------------------

def build_circuit(params):
    """Build the p=1 QAOA circuit for [gamma, beta]."""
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


# --------------------------------
# Measurement evaluation
# --------------------------------

def cut_value_from_bitstring(bitstring):
    """Calculate the MaxCut value of one measured bitstring."""
    bits = bitstring.replace(" ", "")[::-1]

    return sum(
        1
        for u, v in EDGES
        if bits[u] != bits[v]
    )


def expected_cut_from_counts(counts):
    """Calculate the sample mean MaxCut value from counts."""
    total_shots = sum(counts.values())

    if total_shots <= 0:
        raise ValueError("No measurement shots were returned.")

    total_cut_value = sum(
        count * cut_value_from_bitstring(bitstring)
        for bitstring, count in counts.items()
    )

    return total_cut_value / total_shots


def make_noisy_evaluator(
    noise_model,
    seed,
    mitigate_readout=False,
):
    """
    Create a shot-based noisy evaluator.

    Each call uses a different simulator seed, starting from
    the supplied seed and incrementing after each evaluation.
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


# --------------------------------
# Optimization
# --------------------------------

def optimize_evaluator(evaluator):
    """Maximize an evaluator that returns a positive expected cut."""

    def objective(params):
        return -evaluator(params)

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


# --------------------------------
# One experimental repetition
# --------------------------------

def run_condition(
    condition_name,
    noise_model,
    mitigate_readout,
    run_seed,
    ideal_params,
    ideal_cut,
):
    """
    Optimize one noise condition and independently evaluate
    its optimized parameters using a fresh simulator seed.
    """
    optimization_evaluator = make_noisy_evaluator(
        noise_model,
        seed=run_seed,
        mitigate_readout=mitigate_readout,
    )

    optimization = optimize_evaluator(optimization_evaluator)
    noisy_params = optimization["params"]

    # Use a separate seed for the final evaluation so that
    # optimization samples are not reused.
    final_evaluator = make_noisy_evaluator(
        noise_model,
        seed=run_seed + FINAL_SEED_OFFSET,
        mitigate_readout=mitigate_readout,
    )

    final_noisy_cut = float(final_evaluator(noisy_params))

    # Evaluate the noisy optimum under the exact ideal objective.
    ideal_cut_at_noisy_params = exact_cut_value(noisy_params)

    # Estimate bias at the noisy-optimized parameters.
    estimate_bias = abs(
        final_noisy_cut - ideal_cut_at_noisy_params
    )

    # Parameter damage isolates the loss caused by parameter changes.
    parameter_damage = (
        ideal_cut - ideal_cut_at_noisy_params
    )

    normalized_parameter_damage = (
        parameter_damage / MAX_CUT_VALUE
    )

    return {
        "condition": condition_name,
        "seed": run_seed,
        "expected_cut": final_noisy_cut,
        "approximation_ratio": final_noisy_cut / MAX_CUT_VALUE,
        "optimal_params": json.dumps(
            [float(value) for value in noisy_params]
        ),
        "function_evaluations": optimization["function_evaluations"],
        "estimate_bias": estimate_bias,
        "parameter_damage": parameter_damage,
        "normalized_parameter_damage": normalized_parameter_damage,
        "ideal_cut_at_noisy_params": ideal_cut_at_noisy_params,
        "shots": SHOTS,
    }


# --------------------------------
# Bootstrap statistics
# --------------------------------

def bootstrap_mean_ci(
    values,
    rng,
    num_bootstrap=BOOTSTRAP_SAMPLES,
):
    """
    Calculate a percentile bootstrap 95% confidence interval
    for the mean of the supplied replicate-level values.
    """
    values = np.asarray(values, dtype=float)

    if values.size == 0:
        raise ValueError("Cannot bootstrap an empty sample.")

    bootstrap_means = np.empty(num_bootstrap)

    for i in range(num_bootstrap):
        sample = rng.choice(
            values,
            size=len(values),
            replace=True,
        )
        bootstrap_means[i] = np.mean(sample)

    lower, upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5],
    )

    return float(lower), float(upper)


def summarize_results(results):
    """Calculate means, standard deviations, and bootstrap CIs."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    metrics = [
        "expected_cut",
        "approximation_ratio",
        "estimate_bias",
        "parameter_damage",
        "normalized_parameter_damage",
        "function_evaluations",
    ]

    summary = []

    conditions = list(dict.fromkeys(
        result["condition"] for result in results
    ))

    for condition in conditions:
        condition_rows = [
            result
            for result in results
            if result["condition"] == condition
        ]

        row = {
            "condition": condition,
            "num_repetitions": len(condition_rows),
        }

        for metric in metrics:
            values = np.array(
                [result[metric] for result in condition_rows],
                dtype=float,
            )

            ci_low, ci_high = bootstrap_mean_ci(
                values,
                rng,
            )

            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(
                np.std(values, ddof=1)
            )
            row[f"{metric}_ci95_low"] = ci_low
            row[f"{metric}_ci95_high"] = ci_high

        summary.append(row)

    return summary


# --------------------------------
# Paired comparisons
# --------------------------------

def summarize_paired_comparisons(results):
    """
    Compare mitigated readout against raw readout using
    matched repetition indices.

    Differences are calculated as:
        mitigated value - raw value
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED + 1)

    raw_by_seed = {
        row["seed"]: row
        for row in results
        if row["condition"] == "Readout-only"
    }

    mitigated_by_seed = {
        row["seed"]: row
        for row in results
        if row["condition"] == "Readout-only (mitigated)"
    }

    common_seeds = sorted(
        set(raw_by_seed) & set(mitigated_by_seed)
    )

    if not common_seeds:
        raise ValueError("No matched readout repetitions were found.")

    metrics = [
        "expected_cut",
        "approximation_ratio",
        "estimate_bias",
        "parameter_damage",
    ]

    comparisons = []

    for metric in metrics:
        differences = np.array([
            mitigated_by_seed[seed][metric]
            - raw_by_seed[seed][metric]
            for seed in common_seeds
        ])

        ci_low, ci_high = bootstrap_mean_ci(
            differences,
            rng,
        )

        comparisons.append({
            "comparison": "Mitigated - raw readout",
            "metric": metric,
            "num_pairs": len(differences),
            "mean_paired_difference": float(
                np.mean(differences)
            ),
            "std_paired_difference": float(
                np.std(differences, ddof=1)
            ),
            "ci95_low": ci_low,
            "ci95_high": ci_high,
        })

    return comparisons


# --------------------------------
# CSV output
# --------------------------------

def save_csv(path, rows):
    """Save a list of dictionaries to CSV."""
    if not rows:
        raise ValueError(f"No rows to save to {path}.")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    with open(path, "w", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


# --------------------------------
# Main experiment
# --------------------------------

def main():
    print("=" * 65)
    print("20-SEED NOISE ABLATION EXPERIMENT")
    print("=" * 65)

    print(f"Graph: K4")
    print(f"Qubits: {NUM_QUBITS}")
    print(f"Known optimal cut: {MAX_CUT_VALUE}")
    print(f"Repetitions: {NUM_SEEDS}")
    print(f"Shots per evaluation: {SHOTS}")
    print(f"Bootstrap samples: {BOOTSTRAP_SAMPLES}")

    # Obtain one deterministic ideal reference solution.
    print("\nOptimizing ideal reference...")

    ideal_optimization = optimize_evaluator(exact_cut_value)
    ideal_params = ideal_optimization["params"]
    ideal_cut = ideal_optimization["cut_value"]

    print(f"Ideal expected cut: {ideal_cut:.6f}")
    print(f"Ideal approximation ratio: {ideal_cut / MAX_CUT_VALUE:.6f}")
    print(f"Ideal optimal parameters: {ideal_params}")

    # Keep condition order fixed for reproducibility.
    noise_conditions = [
        (
            "Readout-only",
            build_readout_noise_model(),
            False,
        ),
        (
            "Readout-only (mitigated)",
            build_readout_noise_model(),
            True,
        ),
        (
            "1Q depolarizing-only",
            build_1q_depolarizing_noise_model(),
            False,
        ),
        (
            "2Q depolarizing-only",
            build_2q_depolarizing_noise_model(),
            False,
        ),
        (
            "Thermal-only",
            build_thermal_noise_model(),
            False,
        ),
    ]

    all_results = []

    for repetition in range(NUM_SEEDS):
        # Every condition in a repetition starts from the same
        # master seed. This pairs conditions by repetition.
        run_seed = RANDOM_SEED + repetition * 100_000

        print("\n" + "-" * 65)
        print(
            f"REPETITION {repetition + 1}/{NUM_SEEDS} "
            f"(seed={run_seed})"
        )
        print("-" * 65)

        for name, noise_model, use_mitigation in noise_conditions:
            print(f"\nRunning {name}...")

            result = run_condition(
                condition_name=name,
                noise_model=noise_model,
                mitigate_readout=use_mitigation,
                run_seed=run_seed,
                ideal_params=ideal_params,
                ideal_cut=ideal_cut,
            )

            all_results.append(result)
            save_csv(RAW_RESULTS_PATH, all_results)

            print(
                f"Cut: {result['expected_cut']:.6f} | "
                f"Ratio: {result['approximation_ratio']:.6f} | "
                f"Bias: {result['estimate_bias']:.6f} | "
                f"Parameter damage: {result['parameter_damage']:.6f} | "
                f"Evaluations: {result['function_evaluations']}"
            )

    # Calculate statistics only after all repetitions finish.
    print("\nCalculating bootstrap confidence intervals...")

    summary = summarize_results(all_results)
    comparisons = summarize_paired_comparisons(all_results)

    save_csv(RAW_RESULTS_PATH, all_results)
    save_csv(SUMMARY_PATH, summary)
    save_csv(COMPARISONS_PATH, comparisons)

    # Display concise results.
    print("\n" + "=" * 85)
    print("MULTI-SEED SUMMARY")
    print("=" * 85)

    for row in summary:
        print(f"\n{row['condition']}")
        print(
            f"  Expected cut: {row['expected_cut_mean']:.6f} "
            f"+/- {row['expected_cut_std']:.6f}"
        )
        print(
            f"  95% CI: "
            f"[{row['expected_cut_ci95_low']:.6f}, "
            f"{row['expected_cut_ci95_high']:.6f}]"
        )
        print(
            f"  Approximation ratio: "
            f"{row['approximation_ratio_mean']:.6f}"
        )
        print(
            f"  Estimate bias: {row['estimate_bias_mean']:.6f}"
        )
        print(
            f"  Parameter damage: "
            f"{row['parameter_damage_mean']:.6f}"
        )

    print("\n" + "=" * 85)
    print("PAIRED READOUT MITIGATION COMPARISONS")
    print("=" * 85)

    for row in comparisons:
        print(
            f"{row['metric']}: "
            f"{row['mean_paired_difference']:+.6f} "
            f"(95% CI: "
            f"[{row['ci95_low']:+.6f}, "
            f"{row['ci95_high']:+.6f}])"
        )

    print("\nMulti-seed experiment complete.")


if __name__ == "__main__":
    main()
