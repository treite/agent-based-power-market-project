import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scripts.two_dimensional_agent_analysis import generate_full_interaction_matrices


def extract_slice_from_matrices(diff_matrix, avg_profit_matrix, strategy_values, 
                                  fixed_agent: str = "A", fixed_index: int = 0):
    """
    Extract a 1D slice from the 2D matrices by fixing one agent's strategy.
    
    From diff_matrix we have: diff = rev_A - rev_B
    From avg_profit_matrix we have: avg = (rev_A + rev_B) / 2
    
    Therefore:
        rev_A = avg + diff/2
        rev_B = avg - diff/2
    
    Args:
        diff_matrix: 2D array where diff_matrix[i,j] = rev_A(strat_i, strat_j) - rev_B(strat_i, strat_j)
                     Rows = Agent A strategy, Cols = Agent B strategy
        avg_profit_matrix: 2D array where avg[i,j] = (rev_A + rev_B) / 2
        strategy_values: 1D array of strategy values used
        fixed_agent: "A" or "B" - which agent to fix
        fixed_index: index into strategy_values for the fixed agent's strategy
        
    Returns:
        dict with:
            - 'swept_values': array of swept agent's strategy values
            - 'fixed_value': the fixed agent's strategy value
            - 'fixed_agent': "A" or "B"
            - 'wind_a_revenues': array of Wind A revenues
            - 'wind_b_revenues': array of Wind B revenues
    """
    diff = np.array(diff_matrix)
    avg = np.array(avg_profit_matrix)
    
    if fixed_agent.upper() == "A":
        # Fix row (Agent A), sweep columns (Agent B)
        diff_slice = diff[fixed_index, :]
        avg_slice = avg[fixed_index, :]
    else:
        # Fix column (Agent B), sweep rows (Agent A)
        diff_slice = diff[:, fixed_index]
        avg_slice = avg[:, fixed_index]
    
    # Reconstruct individual revenues
    # diff = A - B, avg = (A + B) / 2
    # => A = avg + diff/2, B = avg - diff/2
    wind_a_revenues = avg_slice + diff_slice / 2
    wind_b_revenues = avg_slice - diff_slice / 2
    
    return {
        'swept_values': strategy_values,
        'fixed_value': strategy_values[fixed_index],
        'fixed_agent': fixed_agent.upper(),
        'wind_a_revenues': wind_a_revenues,
        'wind_b_revenues': wind_b_revenues,
    }


def plot_competitive_slice(results):
    """Plot wind agent revenues vs swept agent's strategy.
    
    Args:
        results: dict from extract_slice_from_matrices
    """
    swept_values = results['swept_values']
    wind_a_revenues = results['wind_a_revenues']
    wind_b_revenues = results['wind_b_revenues']
    fixed_value = results['fixed_value']
    fixed_agent = results['fixed_agent']
    
    swept_agent = "B" if fixed_agent == "A" else "A"

    fig, ax = plt.subplots(figsize=(10, 6))

    # Prettier colors: teal for A, coral/salmon for B
    ax.plot(swept_values, wind_a_revenues, '-', color='#009688', linewidth=2,
            label='Wind A Revenue')
    ax.plot(swept_values, wind_b_revenues, '-', color='#E91E63', linewidth=2,
            label='Wind B Revenue')

    # Add vertical line at fixed agent's strategy value if it's within range
    if swept_values.min() <= fixed_value <= swept_values.max():
        ax.axvline(x=fixed_value, color='gray', linestyle='--', alpha=0.5,
                   label=f'{fixed_agent} fixed at {fixed_value:.2f}')

    ax.set_xlabel(f'Wind {swept_agent} Strategy', fontsize=20)
    ax.set_ylabel('Revenue (€)', fontsize=20)
    ax.set_title(f'Competitive Analysis: Wind {fixed_agent} Fixed at {fixed_value:.2f}', fontsize=22)
    ax.legend(loc='best', fontsize=18)
    ax.tick_params(axis='both', labelsize=18)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_multiple_slices(results_list, agent_to_plot: str = "both"):
    """Plot comparison of multiple competitive scenarios.
    
    Args:
        results_list: list of dicts from extract_slice_from_matrices
        agent_to_plot: "swept", "fixed", or "both"
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(results_list)))

    for i, results in enumerate(results_list):
        swept_values = results['swept_values']
        wind_a_revenues = results['wind_a_revenues']
        wind_b_revenues = results['wind_b_revenues']
        fixed_value = results['fixed_value']
        fixed_agent = results['fixed_agent']
        
        swept_revenues = wind_b_revenues if fixed_agent == "A" else wind_a_revenues
        fixed_revenues = wind_a_revenues if fixed_agent == "A" else wind_b_revenues
        
        if agent_to_plot == "swept":
            ax.plot(swept_values, swept_revenues, '-', color=colors[i], linewidth=2,
                    label=f'{fixed_agent} fixed at {fixed_value:.2f}')
        elif agent_to_plot == "fixed":
            ax.plot(swept_values, fixed_revenues, '-', color=colors[i], linewidth=2,
                    label=f'{fixed_agent} fixed at {fixed_value:.2f}')
        else:  # both
            ax.plot(swept_values, swept_revenues, '-', color=colors[i], linewidth=2,
                    label=f'Swept ({fixed_agent}={fixed_value:.2f})')
            ax.plot(swept_values, fixed_revenues, '--', color=colors[i], linewidth=2,
                    label=f'Fixed ({fixed_agent}={fixed_value:.2f})')

    ax.set_xlabel('Swept Agent Strategy', fontsize=20)
    ax.set_ylabel('Revenue (€)', fontsize=20)
    
    title = {
        "swept": "Swept Agent Revenue for Different Fixed Strategies",
        "fixed": "Fixed Agent Revenue vs Competitor Strategy",
        "both": "Both Agents Revenue Comparison"
    }
    ax.set_title(title.get(agent_to_plot, "Competitive Analysis"), fontsize=22)
    ax.legend(loc='best', fontsize=18)
    ax.tick_params(axis='both', labelsize=18)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def run_competitive_analysis():
    """Main entry point for competitive analysis using existing 2D matrices."""
    
    # Use the same parameters as in two_dimensional_agent_analysis
    min_strat, max_strat, steps = 0.0, 2.0, 21
    ensemble = True
    n_simulations = 10
    
    # Fetch matrices using the same code as run_two_dimensional_agent_analysis
    diff, avg_profit = generate_full_interaction_matrices(
        force_recompute=False,
        strategy_steps=steps,
        min_strat=min_strat,
        max_strat=max_strat,
        ensemble=ensemble,
        n_simulations=n_simulations
    )
    
    diff = np.array(diff)
    avg_profit = np.array(avg_profit)
    
    # Fix the (0,0) corner - when both agents have zero strategy, results are unreliable
    # Interpolate using average of neighbors [0,1] and [1,0]
    diff[0, 0] = (diff[0, 1] + diff[1, 0]) / 2
    avg_profit[0, 0] = (avg_profit[0, 1] + avg_profit[1, 0]) / 2
    
    strategy_values = np.linspace(min_strat, max_strat, steps)
    
    # Define which fixed strategy indices to analyze
    # Pick indices corresponding to strategies: 0.0, 0.5, 1.0, 1.5, 2.0
    # With steps=21 and range 0-2, index i corresponds to strategy i * 0.1
    fixed_indices = [0, 5, 10, 15, 20]  # 0.0, 0.5, 1.0, 1.5, 2.0
    
    results_list = []
    for idx in fixed_indices:
        results = extract_slice_from_matrices(
            diff, avg_profit, strategy_values,
            fixed_agent="A",
            fixed_index=idx
        )
        results_list.append(results)
        
        # Debug output
        print(f"\n=== Fixed A at {strategy_values[idx]:.2f} ===")
        print(f"Wind A revenues (first 5): {results['wind_a_revenues'][:5]}")
        print(f"Wind B revenues (first 5): {results['wind_b_revenues'][:5]}")
        
        # Plot individual slice
        plot_competitive_slice(results)
    
    # Plot comparisons
    plot_multiple_slices(results_list, agent_to_plot="swept")
    plot_multiple_slices(results_list, agent_to_plot="fixed")
    plot_multiple_slices(results_list, agent_to_plot="both")
