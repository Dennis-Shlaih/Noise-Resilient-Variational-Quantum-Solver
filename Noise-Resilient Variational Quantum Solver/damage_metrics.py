def compute_estimate_bias(ideal_evaluator, noisy_evaluator, params):
    """
    Calculate the absolute difference between ideal and noisy
    expected cut values at identical parameters.
    """
    ideal_value = float(ideal_evaluator(params))
    noisy_value = float(noisy_evaluator(params))

    return abs(noisy_value - ideal_value)


def compute_parameter_damage(
    ideal_evaluator,
    ideal_params,
    noisy_params,
    max_cut_value
):
    """
    Evaluate both parameter sets using the ideal objective.

    Positive damage means the noisy optimizer's parameters
    perform worse under ideal conditions.
    """
    if max_cut_value <= 0:
        raise ValueError("max_cut_value must be positive")

    ideal_cut = float(ideal_evaluator(ideal_params))
    noisy_params_ideal_cut = float(ideal_evaluator(noisy_params))

    damage = ideal_cut - noisy_params_ideal_cut
    normalized_damage = damage / max_cut_value

    return {
        "ideal_cut": ideal_cut,
        "noisy_params_ideal_cut": noisy_params_ideal_cut,
        "parameter_damage": damage,
        "normalized_parameter_damage": normalized_damage
    }


def calculate_damage_metrics(
    ideal_evaluator,
    noisy_evaluator,
    ideal_params,
    noisy_params,
    max_cut_value
):
    """
    Calculate estimate bias at both optimizer solutions
    and parameter damage.
    """

    # Evaluate each parameter set under both conditions.
    ideal_at_ideal = float(ideal_evaluator(ideal_params))
    noisy_at_ideal = float(noisy_evaluator(ideal_params))

    ideal_at_noisy = float(ideal_evaluator(noisy_params))
    noisy_at_noisy = float(noisy_evaluator(noisy_params))

    bias_at_ideal = abs(noisy_at_ideal - ideal_at_ideal)
    bias_at_noisy = abs(noisy_at_noisy - ideal_at_noisy)

    parameter_damage = ideal_at_ideal - ideal_at_noisy
    signed_bias_at_noisy = noisy_at_noisy - ideal_at_noisy

    return {
        "ideal_cut_at_ideal_params": ideal_at_ideal,
        "noisy_cut_at_ideal_params": noisy_at_ideal,
        "ideal_cut_at_noisy_params": ideal_at_noisy,
        "noisy_cut_at_noisy_params": noisy_at_noisy,
        "estimate_bias_at_ideal_params": bias_at_ideal,
        "estimate_bias_at_noisy_params": bias_at_noisy,
        "signed_bias_at_noisy_params": signed_bias_at_noisy,
        "parameter_damage": parameter_damage,
        "normalized_parameter_damage": parameter_damage / max_cut_value
    }
