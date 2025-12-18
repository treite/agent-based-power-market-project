import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from copy import deepcopy
import yaml
from pathlib import Path
from multiprocessing import Pool, cpu_count
import time
from tqdm import tqdm
from classes.market_simulation import MarketSim


def _run_single_simulation(args):
    """Helper function for multiprocessing - runs a single simulation"""
    yaml_file, original_seed, simulation_index = args
    
    # Set numpy random seed for this process
    np.random.seed(original_seed + simulation_index)
    
    # Create and configure simulation
    sim = MarketSim(yaml_file=yaml_file)
    sim.simulation_config["random_seed"] = original_seed + simulation_index
    sim.simulation_config["verbose"] = False  # Disable verbose output
    sim.simulation_config["max_plots"] = 0    # Disable plots
    
    # Run the simulation
    sim.run_simulation()
    
    return sim


class MarketEnsemble:
    """Ensemble wrapper class that runs multiple market simulations"""
    
    def __init__(self, yaml_file=None, n_simulations=50, use_multiprocessing=True, n_processes=None):
        self.yaml_file = yaml_file
        self.n_simulations = n_simulations
        self.use_multiprocessing = use_multiprocessing
        self.n_processes = n_processes or min(cpu_count(), n_simulations)  # Don't use more processes than simulations
        self.simulations = []
        self.config = self._load_yaml(yaml_file)
        
    def _load_yaml(self, config_path):
        """Load YAML configuration file"""
        path = Path(__file__).parent.parent / config_path
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ValueError("Top-level YAML content must be a mapping (dict)")
        return data
    
    def run_simulation(self):
        """Run ensemble of simulations with different random seeds"""
        original_seed = self.config.get("simulation", {}).get("random_seed", 19)
        
        if self.use_multiprocessing:
            print(f"Running ensemble of {self.n_simulations} simulations using {self.n_processes} processes...")
            start_time = time.time()
            
            # Clear any previous simulations
            self.simulations = []
            
            # Prepare arguments for multiprocessing
            args_list = [(self.yaml_file, original_seed, i) for i in range(self.n_simulations)]
            
            # Run simulations in parallel with progress bar
            with Pool(processes=self.n_processes) as pool:
                # Use imap for progress tracking
                with tqdm(total=self.n_simulations, desc="Simulations", unit="sim") as pbar:
                    self.simulations = []
                    for result in pool.imap(_run_single_simulation, args_list):
                        self.simulations.append(result)
                        pbar.update(1)
            
            end_time = time.time()
            print(f"\nEnsemble simulation completed: {self.n_simulations} runs finished in {end_time - start_time:.1f} seconds")
            print(f"Average time per simulation: {(end_time - start_time) / self.n_simulations:.2f} seconds")
            print(f"Speedup factor: ~{self.n_processes:.1f}x (using {self.n_processes} processes)")
        
        else:
            # Sequential execution (original method)
            print(f"Running ensemble of {self.n_simulations} simulations sequentially...")
            start_time = time.time()
            
            # Clear any previous simulations
            self.simulations = []
            
            # Use tqdm progress bar for sequential execution
            with tqdm(total=self.n_simulations, desc="Simulations", unit="sim") as pbar:
                for i in range(self.n_simulations):
                    # Create simulation with unique random seed
                    sim = MarketSim(yaml_file=self.yaml_file)
                    
                    # Modify the random seed for this simulation
                    sim.simulation_config["random_seed"] = original_seed + i
                    sim.simulation_config["verbose"] = False  # Disable verbose output for ensemble
                    sim.simulation_config["max_plots"] = 0    # Disable plots for ensemble runs
                    
                    # Set numpy random seed for reproducibility
                    np.random.seed(original_seed + i)
                    
                    # Run the simulation
                    sim.run_simulation()
                    
                    # Store the completed simulation
                    self.simulations.append(sim)
                    
                    # Update progress bar
                    pbar.update(1)
            
            end_time = time.time()
            print(f"\nEnsemble simulation completed: {self.n_simulations} runs finished in {end_time - start_time:.1f} seconds")
            print(f"Average time per simulation: {(end_time - start_time) / self.n_simulations:.2f} seconds")
    
    def plot_results(self):
        """Plot ensemble results with individual runs and averages"""
        if not self.simulations:
            print("No simulations found. Run ensemble.run_simulation() first.")
            return
        
        # Get wind agents from first simulation to understand structure
        wind_agents = [agent for agent in self.simulations[0].agents if agent.type == "wind"]
        
        if not wind_agents:
            print("No wind agents found for ensemble plotting.")
            return
        
        plt.figure(figsize=(14, 10))
        
        # Define colors for each wind agent
        colors = ['blue', 'red', 'green']
        agent_colors = {agent.name: colors[i % len(colors)] for i, agent in enumerate(wind_agents)}
        
        # Track ensemble data for averaging
        ensemble_data = {agent.name: [] for agent in wind_agents}
        
        # Plot individual ensemble runs (thin, weak colors)
        for sim_idx, sim in enumerate(self.simulations):
            for agent in [a for a in sim.agents if a.type == "wind"]:
                days, cumulative_revenue = agent.get_cumulative_revenue_series()
                
                if len(days) > 0:
                    # Convert days to datetime for better x-axis formatting
                    day_dates = [pd.to_datetime(day) for day in days]
                    
                    # Store data for averaging
                    ensemble_data[agent.name].append(cumulative_revenue)
                    
                    # Plot thin line for individual run
                    base_color = agent_colors[agent.name]
                    plt.plot(day_dates, cumulative_revenue, '-', 
                            linewidth=0.5, alpha=0.15, color=base_color)
        
        # Calculate and plot ensemble averages (thick, visible lines)
        for agent_name, revenue_series in ensemble_data.items():
            if revenue_series:
                # Convert to numpy array for easier averaging
                revenue_array = np.array(revenue_series)
                average_revenue = np.mean(revenue_array, axis=0)
                
                # Get days from first simulation (all should have same days)
                first_sim_agent = next(a for a in self.simulations[0].agents if a.name == agent_name)
                days, _ = first_sim_agent.get_cumulative_revenue_series()
                day_dates = [pd.to_datetime(day) for day in days]
                
                # Get risk tolerance for this agent
                agent_risk = next(a.risk_tolerance for a in wind_agents if a.name == agent_name)
                risk_label = f" (Risk: {agent_risk})"
                
                # Calculate average total revenue across ensemble
                avg_total_revenue = np.mean([sim_revenue[-1] for sim_revenue in revenue_series])
                
                # Plot thick average line
                plt.plot(day_dates, average_revenue, '-', 
                        linewidth=3, color=agent_colors[agent_name],
                        label=f'{agent_name}{risk_label} (Avg: {avg_total_revenue:,.0f} €)', 
                        alpha=0.9)
        
        # Formatting
        plt.title(f'Ensemble Revenue Analysis ({self.n_simulations} simulations)', fontsize=16)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Cumulative Revenue (€)', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=11)
        
        # Format y-axis to show currency
        plt.ticklabel_format(style='plain', axis='y')
        
        # Rotate x-axis labels for better readability
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        # Print ensemble summary statistics
        self._print_ensemble_statistics()

    def _print_ensemble_statistics(self):
        """Print detailed ensemble statistics"""
        print(f"\n=== Ensemble Analysis Summary ({self.n_simulations} simulations) ===")
        
        wind_agents = [agent for agent in self.simulations[0].agents if agent.type == "wind"]
        
        for agent_template in wind_agents:
            agent_name = agent_template.name
            
            # Collect total revenues across all simulations
            total_revenues = []
            for sim in self.simulations:
                agent = next(a for a in sim.agents if a.name == agent_name)
                total_revenues.append(agent.get_total_revenue())
            
            # Calculate statistics
            mean_revenue = np.mean(total_revenues)
            std_revenue = np.std(total_revenues)
            min_revenue = np.min(total_revenues)
            max_revenue = np.max(total_revenues)
            
            print(f"\n{agent_name}:")
            print(f"  Mean Revenue:    {mean_revenue:>12,.0f} €")
            print(f"  Std Deviation:   {std_revenue:>12,.0f} €")
            print(f"  Min Revenue:     {min_revenue:>12,.0f} €") 
            print(f"  Max Revenue:     {max_revenue:>12,.0f} €")
            print(f"  CV (Std/Mean):   {std_revenue/mean_revenue:>12.3f}")
        
        print()
    
    def get_ensemble_results(self):
        """Return structured ensemble results for further analysis"""
        if not self.simulations:
            return None
        
        results = {}
        wind_agents = [agent for agent in self.simulations[0].agents if agent.type == "wind"]
        
        for agent_template in wind_agents:
            agent_name = agent_template.name
            
            # Collect all revenue series
            revenue_series = []
            total_revenues = []
            observed_strategies = []
            
            for sim in self.simulations:
                agent = next(a for a in sim.agents if a.name == agent_name)
                days, cumulative_revenue = agent.get_cumulative_revenue_series()
                revenue_series.append(cumulative_revenue)
                total_revenues.append(agent.get_total_revenue())
                observed_strategies.append(agent.get_observed_strategy())
            
            results[agent_name] = {
                'revenue_series': revenue_series,
                'total_revenues': total_revenues,
                'days': days,
                'mean_total': np.mean(total_revenues),
                'std_total': np.std(total_revenues),
                'min_total': np.min(total_revenues),
                'max_total': np.max(total_revenues),
                'true_strategy': np.mean(observed_strategies)
            }
        
        return results