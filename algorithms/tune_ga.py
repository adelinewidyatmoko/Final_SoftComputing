import optuna
from geneticsAlgorithm import run_ga

import geneticsAlgorithm as ga_module

optuna.logging.set_verbosity(optuna.logging.WARNING)


def optuna_tune(hospitals, territories, suppliers, n_trials=50):

    def objective(trial):
        pop_size  = trial.suggest_int("population_size", 50, 300)
        elite     = trial.suggest_int("elite_size", 2, 20)
        mut_swap  = trial.suggest_float("mutation_swap", 0.05, 0.5)
        mut_inv   = trial.suggest_float("mutation_inversion", 0.02, 0.3)
        tourn_k   = trial.suggest_int("tournament_k", 2, 8)
        gen_limit = trial.suggest_int("generation_limit", 50, 200)
        penalty   = trial.suggest_float("priority_penalty", 50.0, 500.0)

        # Override globals di ga_module langsung
        ga_module.POPULATION_SIZE    = pop_size
        ga_module.ELITE_SIZE         = elite
        ga_module.MUTATION_SWAP      = mut_swap
        ga_module.MUTATION_INVERSION = mut_inv
        ga_module.TOURNAMENT_K       = tourn_k
        ga_module.PRIORITY_PENALTY   = penalty
        ga_module.GENERATIONS        = gen_limit

        total_fitness = 0.0
        for _, sup in suppliers.iterrows():
            sname    = sup["name"]
            idx_list = territories.get(sname, [])
            if not idx_list:
                continue
            _, best_fit, _, _, _ = run_ga(
                idx_list, hospitals,
                sup["latitude"], sup["longitude"], sname
            )
            total_fitness += best_fit

        return total_fitness

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print("\n  Best params found by Optuna:")
    for k, v in study.best_params.items():
        print(f"    {k}: {v}")
    print(f"  Best value: {study.best_value:.2f}")

    return study.best_params