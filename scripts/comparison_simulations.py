
import yaml
from pathlib import Path

def plot_single_agent_revenues(revenues, observed_strategies, attempted_strategies):
    """Plot bar chart of single agent revenues with strategy labels."""
    import matplotlib.pyplot as plt
    import numpy as np

    n = len(revenues)
    x = np.arange(n)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(x, revenues, color='steelblue', edgecolor='black')

    # Build labels showing both attempted and observed strategies
    labels = []
    for i in range(n):
        obs = observed_strategies[i]
        att = attempted_strategies[i]
        labels.append(f"Attempted: {att:.2f}\nObserved: {obs:.2f}")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Average Total Revenue (€)')
    ax.set_xlabel('Agent Strategy')
    ax.set_title('Single Agent Revenue by Strategy')

    # Add value labels on bars
    for bar, rev in zip(bars, revenues):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01 * max(revenues),
                f'{rev:.0f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.show()

def _get_risk_tolerance_from_yaml(yaml_path: str, agent_name: str) -> float:
    """Extract risk_tolerance for a specific agent from YAML config."""
    path = Path(__file__).parent.parent / yaml_path
    with open(path, 'r') as f:
        config = yaml.safe_load(f)
    for agent in config.get('agents', []):
        if agent.get('name') == agent_name:
            return float(agent.get('risk_tolerance', 1.0))
    return 1.0

def plot_two_agent_revenues(scenario_results):
    """Plot grouped bar chart for two-agent scenarios.
    
    Args:
        scenario_results: List of dicts, each containing:
            - 'scenario': scenario name (e.g., 'test5')
            - 'agent1_revenue': revenue for WindFarm1
            - 'agent2_revenue': revenue for WindFarm2
            - 'agent1_risk': risk tolerance for WindFarm1
            - 'agent2_risk': risk tolerance for WindFarm2
    """
    import matplotlib.pyplot as plt
    import numpy as np

    # Color mapping: neutral (0.5) = blue, passive (0.0) = green, aggressive (2.0) = red
    def get_color(risk_tolerance):
        if risk_tolerance == 0.0:
            return 'green'
        elif risk_tolerance == 0.5:
            return 'blue'
        elif risk_tolerance == 2.0:
            return 'red'
        else:
            return 'gray'

    def get_label(risk_tolerance):
        if risk_tolerance == 0.0:
            return 'Passive (0.0)'
        elif risk_tolerance == 0.5:
            return 'Neutral (0.5)'
        elif risk_tolerance == 2.0:
            return 'Aggressive (2.0)'
        else:
            return f'Strategy ({risk_tolerance})'

    n_scenarios = len(scenario_results)
    x = np.arange(n_scenarios)
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 7))

    # Plot bars for each agent
    for i, res in enumerate(scenario_results):
        color1 = get_color(res['agent1_risk'])
        color2 = get_color(res['agent2_risk'])
        
        bar1 = ax.bar(x[i] - width/2, res['agent1_revenue'], width, color=color1, edgecolor='black')
        bar2 = ax.bar(x[i] + width/2, res['agent2_revenue'], width, color=color2, edgecolor='black')
        
        # Add value labels
        ax.text(x[i] - width/2, res['agent1_revenue'] + 100, f"{res['agent1_revenue']:.0f}", 
                ha='center', va='bottom', fontsize=8)
        ax.text(x[i] + width/2, res['agent2_revenue'] + 100, f"{res['agent2_revenue']:.0f}", 
                ha='center', va='bottom', fontsize=8)

    # X-axis labels showing the scenario
    scenario_labels = []
    for res in scenario_results:
        label1 = get_label(res['agent1_risk'])
        label2 = get_label(res['agent2_risk'])
        scenario_labels.append(f"{label1}\nvs\n{label2}")

    ax.set_xticks(x)
    ax.set_xticklabels(scenario_labels, fontsize=9)
    ax.set_ylabel('Average Total Revenue (€)')
    ax.set_xlabel('Scenario')
    ax.set_title('Two-Agent Revenue Comparison')

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='blue', edgecolor='black', label='Neutral (0.5)'),
        Patch(facecolor='green', edgecolor='black', label='Passive (0.0)'),
        Patch(facecolor='red', edgecolor='black', label='Aggressive (2.0)')
    ]
    ax.legend(handles=legend_elements, loc='upper right')

    plt.tight_layout()
    plt.show()

def run_comparison_simulations():
    """This script is intended to run different test situations found in the folder testing_yamls
    
    The following scenarios will be run:
    - test1.yaml : One wind agent with strategy 1.0
    - test2.yaml : One wind agent with strategy fixed at whatever makes it bid on average the same amount as actual production
    - test3.yaml : One very pessimistic wind agent with strategy 0.0
    - test4.yaml : One very aggressive wind agent with strategy 2.0

    Then follows some scenarios with two agents:
    - test5.yaml : Two wind agents who both have the same strategy
    - test6.yaml : Two wind agents where one is neutral and one is aggressive
    - test7.yaml : Two wind agents where one is neutral and one is pessimistic
    - test8.yaml : Two wind agents where one is aggressive and one is pessimistic
    
    From each run, which will be an ensemble run of 10 simulations, we collect the average total revenue per agent. This will be
    plotted in two plots, one for single agent runs and one for two agent runs.

    The first plot simply shows the total revenue vs strategy for the single agent runs.

    The second plot is a bar chart with four groups of bars. Each group has two bars, where the bar is blue if the agent is neutral,
    green if it is passive and red if it is aggressive.
    """
    

    # Single agent scenarios
    single_agent_revenues = []
    single_agent_strategies = []
    attempted_strategies = []

    for test_yaml in []:
        from classes.market_ensemble import MarketEnsemble
        yaml_path = f"scripts/testing_yamls/{test_yaml}"
        ensemble = MarketEnsemble(
            yaml_file=yaml_path, 
            n_simulations=10,
            use_multiprocessing=True,
            n_processes=None
        )
        ensemble.run_simulation()
        true_strategies = ensemble.get_ensemble_results().get("WindFarm1", {}).get("true_strategy", [])
        avg_revenue = ensemble.get_ensemble_results().get("WindFarm1", {}).get("mean_total", [])
        
        # Get attempted strategy (risk_tolerance) from YAML
        attempted_strategy = _get_risk_tolerance_from_yaml(yaml_path, "WindFarm1")
        
        single_agent_revenues.append(avg_revenue)
        single_agent_strategies.append(true_strategies)
        attempted_strategies.append(attempted_strategy)

    # Plot the results
    #plot_single_agent_revenues(single_agent_revenues, single_agent_strategies, attempted_strategies)

    # Two-agent scenarios
    two_agent_results = []
    two_agent_yamls = [
        ("test5.yaml", "Both neutral"),
        ("test6.yaml", "Neutral vs Aggressive"),
        ("test7.yaml", "Neutral vs Passive"),
        ("test8.yaml", "Aggressive vs Passive"),
    ]

    for test_yaml, scenario_name in two_agent_yamls:
        from classes.market_ensemble import MarketEnsemble
        yaml_path = f"scripts/testing_yamls/{test_yaml}"
        ensemble = MarketEnsemble(
            yaml_file=yaml_path, 
            n_simulations=10,
            use_multiprocessing=True,
            n_processes=None
        )
        ensemble.run_simulation()
        
        results = ensemble.get_ensemble_results()
        agent1_revenue = results.get("WindFarm1", {}).get("mean_total", 0)
        agent2_revenue = results.get("WindFarm2", {}).get("mean_total", 0)
        agent1_risk = _get_risk_tolerance_from_yaml(yaml_path, "WindFarm1")
        agent2_risk = _get_risk_tolerance_from_yaml(yaml_path, "WindFarm2")
        
        two_agent_results.append({
            'scenario': scenario_name,
            'agent1_revenue': agent1_revenue,
            'agent2_revenue': agent2_revenue,
            'agent1_risk': agent1_risk,
            'agent2_risk': agent2_risk,
        })

    # Plot two-agent results
    plot_two_agent_revenues(two_agent_results)