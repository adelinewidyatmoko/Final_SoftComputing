

def main(): 
    from tune_ga import optuna_tune
    import geneticsAlgorithm as ga_module

    print("Tuning parameters dengan Optuna...")
    best_params = optuna_tune(hospitals, territories, suppliers, n_trials=50)
    
    ga_module.POPULATION_SIZE    = best_params["population_size"]
    ga_module.ELITE_SIZE         = best_params["elite_size"]
    ga_module.MUTATION_SWAP      = best_params["mutation_swap"]
    ga_module.MUTATION_INVERSION = best_params["mutation_inversion"]
    ga_module.TOURNAMENT_K       = best_params["tournament_k"]
    ga_module.PRIORITY_PENALTY   = best_params["priority_penalty"]
    ga_module.GENERATIONS        = best_params["generation_limit"]

if "__main__" == __name__: 
    main()