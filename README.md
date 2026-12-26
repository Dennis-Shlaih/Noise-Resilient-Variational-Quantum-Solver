# Noise-Resilient Variational Quantum Solver (NR-VQS)
 
A Qiskit study of how quantum noise affects variational optimization, using a four-qubit QAOA MaxCut problem.
 
It asks two questions:
 
1. How much does noise distort the **measured result**?
2. How much does noise degrade the **parameters the optimizer selects**?
 
## Summary
 
| Reference point | Expected cut | Approximation ratio |
|---|---:|---:|
| Optimal cut | 4.00 | 1.000 |
| Best achievable by ideal $p=1$ QAOA on $K_4$ | ≈ 3.70 | ≈ 0.924 |
| Uniform random guessing | 3.00 | 0.750 |
 
- **Readout mitigation works well here.** It raised the mean expected cut from 3.44 to 3.68, close to the ideal $p=1$ value of about 3.70.
- **Depolarizing noise was the most harmful.** Under 1Q and 2Q depolarizing noise, mean expected cuts (3.11 and 3.06) were only slightly above random guessing.
- **A distorted estimate does not always mean bad parameters.** 1Q depolarizing noise had the largest estimate bias, but 2Q depolarizing noise had the largest parameter damage.
 
These results apply to this circuit, problem and set of noise settings. They are not a general ranking of noise sources.
 
## Problem Setup
 
The graph is the complete graph $K_4$ (four vertices, six edges). The MaxCut objective is
 
$$
C(x)=\sum_{(u,v)\in E}\mathbf{1}[x_u\neq x_v]
$$
 
and the optimal cut value is 4. The approximation ratio is the expected cut divided by 4.
 
The QAOA circuit has depth $p=1$, with two variational parameters, $\gamma$ and $\beta$.
 
## Noise Conditions
 
Each condition is applied on its own, to isolate its effect.
 
| Condition | What it models |
|---|---|
| Readout-only | Measurement errors |
| Readout-only (mitigated) | Measurement errors with matrix-based correction |
| 1Q depolarizing-only | Depolarizing errors on single-qubit gates |
| 2Q depolarizing-only | Depolarizing errors on two-qubit gates |
| Thermal-only | Thermal relaxation |
 
`noise_models.py` also provides a combined model, which is not part of the results below.
 
## Metrics
 
**Expected cut:** the average MaxCut value over the measured bitstrings.
 
**Estimate bias:** how far the noisy estimate is from the ideal one at the same parameters.
 
$$
B(\theta)=|C_{\text{noisy}}(\theta)-C_{\text{ideal}}(\theta)|
$$
 
**Parameter damage:** how much ideal performance is lost by using the parameters found under noise.
 
$$
D=C_{\text{ideal}}(\theta_{\text{ideal}})-C_{\text{ideal}}(\theta_{\text{noisy}})
$$
 
**Uncertainty:** each condition is repeated 20 times. 95% percentile confidence intervals come from 10,000 bootstrap samples. Final evaluations use 8,192 shots.
 
## Results
 
### Expected cut
 
| Condition | Mean | 95% CI | Approximation ratio |
|---|---:|---:|---:|
| Readout-only (mitigated) | 3.6817 | 3.6741 – 3.6886 | 0.9204 |
| Thermal-only | 3.6207 | 3.6161 – 3.6253 | 0.9052 |
| Readout-only | 3.4388 | 3.4345 – 3.4430 | 0.8597 |
| 1Q depolarizing-only | 3.1149 | 3.1026 – 3.1253 | 0.7787 |
| 2Q depolarizing-only | 3.0621 | 3.0536 – 3.0706 | 0.7655 |
 
### Estimate bias and parameter damage
 
| Condition | Mean estimate bias | Mean parameter damage |
|---|---:|---:|
| Readout-only | 0.2457 | 0.0130 |
| Readout-only (mitigated) | 0.0101 | 0.0163 |
| 1Q depolarizing-only | 0.4737 | 0.1089 |
| 2Q depolarizing-only | 0.3844 | 0.2932 |
| Thermal-only | 0.0682 | 0.0086 |
 
![MaxCut convergence](Noise-Resilient-Variational-Quantum-Solver/results/maxcut_convergence.png)
 
## Discussion
 
**Readout error** shifts the measured distribution after the circuit has run, so it can be corrected in post-processing. Mitigation cut mean estimate bias from 0.2457 to 0.0101. It did not clearly change parameter damage: the paired 95% bootstrap interval for the difference included zero.
 
**Depolarizing noise** pushes the output toward a uniform distribution, which has an expected cut of 3. This likely flattens the optimization landscape, making good parameters harder to tell apart from poor ones when shot noise is present. That would be consistent with the larger parameter damage, especially for two-qubit errors.
 
**Thermal relaxation** had a small effect at the settings tested, with low bias and the lowest mean parameter damage. The damage values for thermal and both readout conditions are all small and close together, so their order should not be read as meaningful.
 
## Readout Error Mitigation
 
`readout_mitigation.py` uses a calibration matrix. For one qubit,
 
$$
A=\begin{bmatrix}1-p_0 & p_1\\ p_0 & 1-p_1\end{bmatrix}
$$
 
where $p_0$ is the probability of reading a 0 as 1, and $p_1$ of reading a 1 as 0. For $n$ qubits, $A_n=A^{\otimes n}$, and the corrected distribution is found by solving
 
$$
A_n\,p_{\text{corrected}}=p_{\text{observed}}
$$
 
As an analytical check, take a true state of `00` with a 20% symmetric readout error on each qubit. The observed probability of `00` is 0.64, and mitigation recovers 1.0.
 
## Getting Started
 
```bash
git clone https://github.com/Dennis-Shlaih/Noise-Resilient-Variational-Quantum-Solver-.git
cd Noise-Resilient-Variational-Quantum-Solver-
pip install -r requirements.txt
```
 
The project uses Qiskit, Qiskit Aer, NumPy, SciPy and Matplotlib.
 
| Command | What it does | Output in `results/` |
|---|---|---|
| `python main.py` | Ideal and noisy optimization comparison | Convergence plots |
| `python ablation.py` | Isolated noise conditions | `ablation_results.csv` |
| `python multi_seed.py` | 20-repetition experiment | `multi_seed_results.csv`, `multi_seed_summary.csv`, `multi_seed_comparisons.csv` |
| `python test_readout_mitigation.py` | Analytical mitigation test | |
| `python test_noise_models.py` | Noise model validation | |
 
## Project Structure
 
```text
├── ansatz.py
├── cost_function.py
├── optimizer.py
├── main.py
├── maxcut.py
├── noise.py
├── noise_models.py
├── damage_metrics.py
├── ablation.py
├── multi_seed.py
├── readout_mitigation.py
├── test_noise_models.py
├── test_readout_mitigation.py
├── requirements.txt
└── results/
```
 
## Limitations
 
- One small problem ($K_4$) at one circuit depth ($p=1$).
- Simulated noise, not calibrated to a specific device.
- Mitigation assumes the readout error probabilities are known exactly, which is a best case.
- Confidence intervals cover run-to-run variation under these settings, not uncertainty in the noise model itself.
 
## Future Work
 
- Larger graphs and deeper circuits
- Results for the combined noise model
- Additional mitigation techniques
- Comparison with real quantum hardware
 
