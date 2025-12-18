import numpy as np
import yaml
from pathlib import Path
from classes.market_simulation import MarketSim
from classes.market_ensemble import MarketEnsemble
import pandas as pd

def _build_temp_yaml(strat1: float, strat2: float, start_date: str, duration_days: int, standard_capacity = 150, demand_mw: float = 300.0) -> Path:
    """Create a temporary YAML config for a simulation with two wind agents.
    Returns path to the temp yaml file.
    """
    tmp_dir = Path(__file__).resolve().parents[1] / "data" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_yaml = tmp_dir / f"two_dimensional_sim_{strat1:.3f}_{strat2:.3f}.yaml"

    config = {
        "simulation": {
            "start_date": start_date,
            "duration_days": duration_days,
            "max_plots": 0,
            "verbose": False,
            "constant_demand_mw": float(demand_mw),
        },
        "agents": [
            {
                "type": "wind",
                "name": f"Wind_A_{strat1:.2f}",
                "installed_capacity_mw": standard_capacity,
                "strategy": 1,
                "risk_tolerance": float(strat1),
            },
            {
                "type": "wind",
                "name": f"Wind_B_{strat2:.2f}",
                "installed_capacity_mw": standard_capacity,
                "strategy": 1,
                "risk_tolerance": float(strat2),
            },
            {
                "type": "hydro",
                "name": "Hydro_Slack",
                "installed_capacity_mw": int(standard_capacity * 2),
                "strategy": "baseline",
                "risk_tolerance": 1,
            },
        ],
    }

    with tmp_yaml.open("w") as f:
        yaml.safe_dump(config, f)
    return tmp_yaml

def _run_sim_for_strategies(strat1: float, strat2: float, start_date: str, duration_days: int, demand_mw: float = 300.0, ensemble: bool = False, n_simulations: int = 10) -> float:
    """Run a single MarketSim (or ensemble) for the given wind strategies and return a scalar metric.
    Metric: Agent A total revenue minus Agent B total revenue.
    If ensemble=True, runs multiple simulations and returns the mean.
    """
    cfg_path = _build_temp_yaml(strat1, strat2, start_date, duration_days, demand_mw=demand_mw)

    if ensemble:
        # Run ensemble and average results
        ens = MarketEnsemble(yaml_file=str(cfg_path), n_simulations=n_simulations, use_multiprocessing=True)
        ens.run_simulation()

        totals = []
        for sim in ens.simulations:
            total = 0.0
            for i, a in enumerate(sim.agents):
                if getattr(a, "type", None) == "wind":
                    if i == 0:
                        total += a.get_total_revenue()
                    else:
                        total -= a.get_total_revenue()
            totals.append(total)
        return float(np.mean(totals))
    else:
        sim = MarketSim(yaml_file=str(cfg_path))
        sim.run_simulation()

        # Agent A - Agent B total revenue
        total = 0.0
        for i, a in enumerate(sim.agents):
            if getattr(a, "type", None) == "wind":
                if i == 0:
                    total += a.get_total_revenue()
                else:
                    total -= a.get_total_revenue()
        return total

def _run_sim_for_strategies_full(strat1: float, strat2: float, start_date: str, duration_days: int, demand_mw: float = 300.0, ensemble: bool = False, n_simulations: int = 10) -> tuple[float, float]:
    """Run simulation and return both difference and sum of revenues.
    Returns: (difference, average_profit) where:
        - difference = Agent A revenue - Agent B revenue
        - average_profit = (Agent A revenue + Agent B revenue) / 2
    """
    cfg_path = _build_temp_yaml(strat1, strat2, start_date, duration_days, demand_mw=demand_mw)

    if ensemble:
        ens = MarketEnsemble(yaml_file=str(cfg_path), n_simulations=n_simulations, use_multiprocessing=True)
        ens.run_simulation()

        diffs = []
        avgs = []
        for sim in ens.simulations:
            rev_a, rev_b = 0.0, 0.0
            for i, a in enumerate(sim.agents):
                if getattr(a, "type", None) == "wind":
                    if i == 0:
                        rev_a = a.get_total_revenue()
                    else:
                        rev_b = a.get_total_revenue()
            diffs.append(rev_a - rev_b)
            avgs.append((rev_a + rev_b) / 2)
        return float(np.mean(diffs)), float(np.mean(avgs))
    else:
        sim = MarketSim(yaml_file=str(cfg_path))
        sim.run_simulation()

        rev_a, rev_b = 0.0, 0.0
        for i, a in enumerate(sim.agents):
            if getattr(a, "type", None) == "wind":
                if i == 0:
                    rev_a = a.get_total_revenue()
                else:
                    rev_b = a.get_total_revenue()
        return rev_a - rev_b, (rev_a + rev_b) / 2

def generate_interaction_matrix(start_date = "2025-03-20", duration = 30, min_strat = 0.2, max_strat = 2.0, strategy_steps = 10, demand_mw: float = 300.0, checkpoint_path: Path | None = None, force_recompute: bool = False, ensemble: bool = False, n_simulations: int = 10):
    """Build a matrix by sweeping two wind risk_tolerance values and running MarketSim.
    Each cell contains the sum of wind agents' total revenue for that pair.
    If ensemble=True, each cell is the mean of n_simulations runs to reduce noise.
    """
    # Resolve default checkpoint path if not provided
    if checkpoint_path is None:
        ckpt_dir = Path(__file__).resolve().parents[1] / "data" / "cache" / "analysis"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ens_suffix = f"_ens{n_simulations}" if ensemble else ""
        checkpoint_path = ckpt_dir / f"matrix_{start_date}_{duration}_{strategy_steps}_{int(demand_mw)}{ens_suffix}.pkl"

    # Try loading from checkpoint
    if (not force_recompute) and checkpoint_path.exists():
        try:
            return pd.read_pickle(checkpoint_path)
        except Exception:
            pass

    strategy_values = np.linspace(min_strat, max_strat, strategy_steps)
    interaction_matrix = []

    for strat1 in strategy_values:
        row = []
        for strat2 in strategy_values:
            interaction_value = _run_sim_for_strategies(float(strat1), float(strat2), start_date, duration, demand_mw=demand_mw, ensemble=ensemble, n_simulations=n_simulations)
            row.append(interaction_value)
            print(f"Completed strat1={strat1:.2f}, strat2={strat2:.2f} => value={interaction_value:.2f}")
        interaction_matrix.append(row)

    # Save checkpoint
    try:
        pd.to_pickle(interaction_matrix, checkpoint_path)
    except Exception:
        pass
    return interaction_matrix

def plot_heatmap(data, min_strat=0.2, max_strat=2.0):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    import matplotlib.ticker as ticker

    data = np.array(data)
    n = data.shape[0]  # number of strategy steps

    # Compute the actual risk tolerance values used
    strategy_values = np.linspace(min_strat, max_strat, n)

    # Agent colors for the gradient - magenta → white → teal
    agent_a_color = '#009688'  # rich teal (Agent A winning)
    agent_b_color = '#E91E63'  # vibrant magenta/pink (Agent B winning)
    neutral_color = '#FFFFFF'  # white for neutral/balanced

    # Gradient: Agent B favored → neutral → Agent A favored
    cmap = LinearSegmentedColormap.from_list('agent_gradient', [agent_b_color, neutral_color, agent_a_color])

    fig, ax = plt.subplots(figsize=(9, 7))

    # Symmetric scaling: white fixed at zero, limits = ±max(|min|, |max|)
    dmin, dmax = float(np.min(data)), float(np.max(data))
    abs_max = max(abs(dmin), abs(dmax))
    im = ax.imshow(data, cmap=cmap, interpolation='nearest', vmin=-abs_max, vmax=abs_max)

    # Colorbar with minimal ticks: just min, zero, max
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_ticks([-abs_max, 0, abs_max])
    cbar.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.0f'))

    # Add descriptive labels at colorbar ends
    cbar.ax.text(0.5, 1.02, 'Agent A favored', transform=cbar.ax.transAxes,
                 ha='center', va='bottom', fontsize=9, fontweight='bold')
    cbar.ax.text(0.5, -0.02, 'Agent B favored', transform=cbar.ax.transAxes,
                 ha='center', va='top', fontsize=9, fontweight='bold')
    cbar.set_label('Revenue difference (Agent A − Agent B)', rotation=90, labelpad=15)

    ax.set_title('Strategy Interaction Heatmap')
    ax.set_xlabel('Agent A Risk Tolerance')
    ax.set_ylabel('Agent B Risk Tolerance')

    # Set axis ticks to show risk tolerance values
    ax.set_xticks(range(n))
    ax.set_xticklabels([f'{v:.1f}' for v in strategy_values])
    ax.set_yticks(range(n))
    ax.set_yticklabels([f'{v:.1f}' for v in strategy_values])

    plt.tight_layout()
    plt.show()

def generate_full_interaction_matrices(start_date="2024-10-01", duration=300, min_strat=0.2, max_strat=2.0, strategy_steps=10, demand_mw: float = 300.0, checkpoint_path: Path | None = None, force_recompute: bool = False, ensemble: bool = False, n_simulations: int = 10):
    """Build two matrices: difference (A-B) and average profit ((A+B)/2).
    Returns: (diff_matrix, avg_profit_matrix)
    """
    if checkpoint_path is None:
        ckpt_dir = Path(__file__).resolve().parents[1] / "data" / "cache" / "analysis"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ens_suffix = f"_ens{n_simulations}" if ensemble else ""
        checkpoint_path = ckpt_dir / f"full_matrix_{start_date}_{duration}_{strategy_steps}_{int(demand_mw)}{ens_suffix}.pkl"

    if (not force_recompute) and checkpoint_path.exists():
        try:
            data = pd.read_pickle(checkpoint_path)
            return data['diff'], data['avg_profit']
        except Exception:
            pass

    strategy_values = np.linspace(min_strat, max_strat, strategy_steps)
    diff_matrix = []
    avg_profit_matrix = []

    for strat1 in strategy_values:
        diff_row = []
        avg_row = []
        for strat2 in strategy_values:
            diff_val, avg_val = _run_sim_for_strategies_full(
                float(strat1), float(strat2), start_date, duration,
                demand_mw=demand_mw, ensemble=ensemble, n_simulations=n_simulations
            )
            diff_row.append(diff_val)
            avg_row.append(avg_val)
            print(f"Completed strat1={strat1:.2f}, strat2={strat2:.2f} => diff={diff_val:.2f}, avg_profit={avg_val:.2f}")
        diff_matrix.append(diff_row)
        avg_profit_matrix.append(avg_row)

    try:
        pd.to_pickle({'diff': diff_matrix, 'avg_profit': avg_profit_matrix}, checkpoint_path)
    except Exception:
        pass
    return diff_matrix, avg_profit_matrix

def plot_profit_surface(diff_data, avg_profit_data, min_strat=0.2, max_strat=2.0):
    """3D surface plot: X/Y are risk tolerances, Z is average profit, color is who's winning."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    from mpl_toolkits.mplot3d import Axes3D

    diff_data = np.array(diff_data)
    avg_profit_data = np.array(avg_profit_data)
    
    # Handling an outlier
    avg_profit_data[0,0] = (avg_profit_data[1,0] + avg_profit_data[0,1]) / 2
    
    n = diff_data.shape[0]

    strategy_values = np.linspace(min_strat, max_strat, n)
    X, Y = np.meshgrid(strategy_values, strategy_values)

    # Colors: magenta → white → teal (same as heatmap)
    agent_a_color = '#009688'
    agent_b_color = '#E91E63'
    neutral_color = '#FFFFFF'
    cmap = LinearSegmentedColormap.from_list('agent_gradient', [agent_b_color, neutral_color, agent_a_color])

    # Normalize diff_data for coloring (symmetric around zero)
    abs_max = max(abs(np.min(diff_data)), abs(np.max(diff_data)))
    norm_diff = (diff_data + abs_max) / (2 * abs_max)  # 0 to 1, with 0.5 = neutral

    # Map to colors
    colors = cmap(norm_diff)

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    # Plot surface with facecolors based on who's winning
    surf = ax.plot_surface(X, Y, avg_profit_data, facecolors=colors, 
                           rstride=1, cstride=1, antialiased=True, shade=False)

    ax.set_xlabel('Agent A Strategy', fontsize=16, labelpad=10)
    ax.set_ylabel('Agent B Strategy', fontsize=16, labelpad=10)
    ax.set_zlabel('Average Profit (€)', fontsize=16, labelpad=10)
    ax.set_title('Strategy Profit Surface\n(Height = avg profit, Color = who profits more)', fontsize=20)
    ax.tick_params(axis='both', labelsize=14)

    # Add a colorbar for the difference
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=-abs_max, vmax=abs_max))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.5, aspect=10, pad=0.1)
    cbar.set_label('Revenue difference (Agent A − Agent B)', fontsize=14)
    cbar.ax.tick_params(labelsize=12)
    cbar.ax.text(0.5, 1.04, 'Agent A favored', transform=cbar.ax.transAxes,
                 ha='center', va='bottom', fontsize=12, fontweight='bold')
    cbar.ax.text(0.5, -0.02, 'Agent B favored', transform=cbar.ax.transAxes,
                 ha='center', va='top', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.show()

def run_two_dimensional_agent_analysis():
    min_strat, max_strat, steps = 0.0, 2.0, 21
    ensemble = True  # Set to True to average over multiple simulations per cell
    n_simulations = 10  # Number of simulations per cell when ensemble=True
    if False:
        matrix = generate_interaction_matrix(
            force_recompute=False, 
            strategy_steps=steps, 
            min_strat=min_strat, 
            max_strat=max_strat,
            ensemble=ensemble,
            n_simulations=n_simulations
        )
        plot_heatmap(matrix, min_strat=min_strat, max_strat=max_strat)

    # 3D profit surface
    diff, avg_profit = generate_full_interaction_matrices(
        force_recompute=False,
        strategy_steps=steps,
        min_strat=min_strat,
        max_strat=max_strat,
        ensemble=ensemble,
        n_simulations=n_simulations
    )
    plot_profit_surface(diff, avg_profit, min_strat=min_strat, max_strat=max_strat)