
from noise_models import (
    build_readout_noise_model,
    build_1q_depolarizing_noise_model,
    build_2q_depolarizing_noise_model,
    build_thermal_noise_model,
    build_combined_noise_model
)


models = {
    "Readout-only": build_readout_noise_model(),
    "1Q depolarizing-only": build_1q_depolarizing_noise_model(),
    "2Q depolarizing-only": build_2q_depolarizing_noise_model(),
    "Thermal-only": build_thermal_noise_model(),
    "Combined": build_combined_noise_model()
}


for name, model in models.items():
    print(f"\n{name}")
    print("Noisy gates:", model.noise_instructions)
    print("Basis gates:", model.basis_gates)
