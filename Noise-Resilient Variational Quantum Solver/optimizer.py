
from scipy.optimize import minimize


def optimize_vqa(
    cost_fn,
    initial_params,
    method="COBYLA",
    options=None
):
    """
    Optimize variational circuit parameters.

    Records every objective evaluation without
    executing the cost function a second time.
    """

    history = []

    def tracked_cost_fn(params):

        cost = float(cost_fn(params))

        history.append(cost)

        print(
            f"Evaluation {len(history)} | "
            f"Cost: {cost:.6f}"
        )

        return cost

    result = minimize(
        tracked_cost_fn,
        initial_params,
        method=method,
        options=options
    )

    return result, history


if __name__ == "__main__":
    def example_cost(params):
        return (params[0] - 1.0) ** 2

    initial = [0.1]

    result, history = optimize_vqa(
        example_cost,
        initial
    )

    print("\nBest Parameters:", result.x)
    print("Final Cost:", result.fun)
    print("Function Evaluations:", result.nfev)
    print("History Length:", len(history))
