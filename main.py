from classes.market_simulation import MarketSim
from classes.market_ensemble import MarketEnsemble

def main():
    run_tests = False
    run_ensemble = False
    run_single = False
    run_two_dimensional_agent_analysis = False
    run_one_dimensional_agent_analysis = True
    run_comparison_simulations = False
    run_competitive_analysis = False
    
    if run_ensemble:
        ensemble = MarketEnsemble(
            yaml_file="simulation_setup.yaml", 
            n_simulations=20,
            use_multiprocessing=True,
            n_processes=None
        )
        ensemble.run_simulation()
        #ensemble.plot_results()
        ensemble.get_ensemble_results()
    elif run_single:
        sim = MarketSim(yaml_file="simulation_setup.yaml")
        sim.run_simulation()
        sim.plot_revenue()
        sim.print_results()
    elif run_tests:
        from tests.wind_forecast_correctness import test_wind_forecast_correctness
        test_wind_forecast_correctness()

    elif run_two_dimensional_agent_analysis:
        from scripts.two_dimensional_agent_analysis import run_two_dimensional_agent_analysis
        run_two_dimensional_agent_analysis()

    elif run_one_dimensional_agent_analysis:
        from scripts.one_dimensional_agent_analysis import run_one_dimensional_agent_analysis
        run_one_dimensional_agent_analysis()

    elif run_comparison_simulations:
        from scripts.comparison_simulations import run_comparison_simulations
        run_comparison_simulations()

    elif run_competitive_analysis:
        from scripts.competitive_analysis import run_competitive_analysis
        run_competitive_analysis()


if __name__ == "__main__":
    main()