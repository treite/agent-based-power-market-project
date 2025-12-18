import numpy as np
import yaml
from pathlib import Path
from classes.market_simulation import MarketSim
from classes.market_ensemble import MarketEnsemble
import pandas as pd


def _build_single_agent_yaml(risk_tolerance: float, start_date: str, duration_days: int, 
                              wind_capacity: float = 150, hydro_capacity: float = 300, 
                              demand_mw: float = 300.0) -> Path:
    """Create a temporary YAML config for a simulation with one wind agent and one hydro agent.
    Returns path to the temp yaml file.
    """
    tmp_dir = Path(__file__).resolve().parents[1] / "data" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_yaml = tmp_dir / f"one_dimensional_sim_{risk_tolerance:.3f}.yaml"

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
                "name": "WindAgent",
                "installed_capacity_mw": wind_capacity,
                "strategy": 1,
                "risk_tolerance": float(risk_tolerance),
            },
            {
                "type": "hydro",
                "name": "HydroAgent",
                "installed_capacity_mw": hydro_capacity,
                "strategy": "baseline",
                "risk_tolerance": 1,
            },
        ],
    }

    with tmp_yaml.open("w") as f:
        yaml.safe_dump(config, f)
    return tmp_yaml


def _run_single_agent_sim(risk_tolerance: float, start_date: str, duration_days: int,
                          demand_mw: float = 300.0, ensemble: bool = False, 
                          n_simulations: int = 10) -> tuple[float, float, float, float, float, float]:
    """Run simulation for a single wind agent with given risk tolerance.
    Returns: (wind_revenue, hydro_revenue, wind_da_revenue, wind_bal_revenue, hydro_da_revenue, hydro_bal_revenue)
    """
    cfg_path = _build_single_agent_yaml(risk_tolerance, start_date, duration_days, demand_mw=demand_mw)

    def get_da_revenue(agent):
        return sum(np.sum(revenue) for revenue in agent.DA_revenue.values())
    
    def get_balancing_revenue(agent):
        return sum(np.sum(revenue) for revenue in agent.balancing_revenue.values())

    if ensemble:
        ens = MarketEnsemble(yaml_file=str(cfg_path), n_simulations=n_simulations, use_multiprocessing=True)
        ens.run_simulation()

        wind_revenues, hydro_revenues = [], []
        wind_da, wind_bal, hydro_da, hydro_bal = [], [], [], []
        for sim in ens.simulations:
            for agent in sim.agents:
                if getattr(agent, "type", None) == "wind":
                    wind_revenues.append(agent.get_total_revenue())
                    wind_da.append(get_da_revenue(agent))
                    wind_bal.append(get_balancing_revenue(agent))
                elif getattr(agent, "type", None) == "hydro":
                    hydro_revenues.append(agent.get_total_revenue())
                    hydro_da.append(get_da_revenue(agent))
                    hydro_bal.append(get_balancing_revenue(agent))
        return (float(np.mean(wind_revenues)), float(np.mean(hydro_revenues)),
                float(np.mean(wind_da)), float(np.mean(wind_bal)),
                float(np.mean(hydro_da)), float(np.mean(hydro_bal)))
    else:
        sim = MarketSim(yaml_file=str(cfg_path))
        sim.run_simulation()

        wind_rev, hydro_rev = 0.0, 0.0
        wind_da_rev, wind_bal_rev, hydro_da_rev, hydro_bal_rev = 0.0, 0.0, 0.0, 0.0
        for agent in sim.agents:
            if getattr(agent, "type", None) == "wind":
                wind_rev = agent.get_total_revenue()
                wind_da_rev = get_da_revenue(agent)
                wind_bal_rev = get_balancing_revenue(agent)
            elif getattr(agent, "type", None) == "hydro":
                hydro_rev = agent.get_total_revenue()
                hydro_da_rev = get_da_revenue(agent)
                hydro_bal_rev = get_balancing_revenue(agent)
        return wind_rev, hydro_rev, wind_da_rev, wind_bal_rev, hydro_da_rev, hydro_bal_rev


def generate_one_dimensional_results(start_date: str = "2023-01-05", duration: int = 1000,
                                      min_risk: float = 0.01, max_risk: float = 2.0, 
                                      risk_steps: int = 25, demand_mw: float = 150.0,
                                      checkpoint_path: Path | None = None, 
                                      force_recompute: bool = False,
                                      ensemble: bool = False, n_simulations: int = 10,
                                      risk_values: np.ndarray | None = None):
    """Sweep risk tolerance values for a single wind agent and record revenues.
    
    Args:
        risk_values: Optional custom array of risk values. If provided, min_risk/max_risk/risk_steps are ignored.
    
    Returns: dict with keys:
        - 'risk_values': array of risk tolerance values
        - 'wind_revenues': array of wind agent total revenues
        - 'hydro_revenues': array of hydro agent total revenues
        - 'wind_da_revenues': array of wind agent DA revenues
        - 'wind_bal_revenues': array of wind agent balancing revenues
        - 'hydro_da_revenues': array of hydro agent DA revenues
        - 'hydro_bal_revenues': array of hydro agent balancing revenues
    """
    # Use custom risk_values if provided, otherwise generate linearly spaced
    if risk_values is None:
        risk_values = np.linspace(min_risk, max_risk, risk_steps)
    
    # Resolve default checkpoint path
    if checkpoint_path is None:
        ckpt_dir = Path(__file__).resolve().parents[1] / "data" / "cache" / "analysis"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ens_suffix = f"_ens{n_simulations}" if ensemble else ""
        # Include hash of risk_values for custom arrays
        risk_hash = hash(tuple(risk_values)) % 10000
        checkpoint_path = ckpt_dir / f"one_dim_v2_{start_date}_{duration}_{len(risk_values)}_{int(demand_mw)}_{risk_hash}{ens_suffix}.pkl"

    # Try loading from checkpoint
    if (not force_recompute) and checkpoint_path.exists():
        try:
            return pd.read_pickle(checkpoint_path)
        except Exception:
            pass

    wind_revenues = []
    hydro_revenues = []
    wind_da_revenues = []
    wind_bal_revenues = []
    hydro_da_revenues = []
    hydro_bal_revenues = []

    for risk_tol in risk_values:
        wind_rev, hydro_rev, wind_da, wind_bal, hydro_da, hydro_bal = _run_single_agent_sim(
            float(risk_tol), start_date, duration, 
            demand_mw=demand_mw, ensemble=ensemble, n_simulations=n_simulations
        )
        wind_revenues.append(wind_rev)
        hydro_revenues.append(hydro_rev)
        wind_da_revenues.append(wind_da)
        wind_bal_revenues.append(wind_bal)
        hydro_da_revenues.append(hydro_da)
        hydro_bal_revenues.append(hydro_bal)
        print(f"Completed risk_tolerance={risk_tol:.2f} => wind={wind_rev:.2f}, hydro={hydro_rev:.2f}")

    results = {
        'risk_values': risk_values,
        'wind_revenues': np.array(wind_revenues),
        'hydro_revenues': np.array(hydro_revenues),
        'wind_da_revenues': np.array(wind_da_revenues),
        'wind_bal_revenues': np.array(wind_bal_revenues),
        'hydro_da_revenues': np.array(hydro_da_revenues),
        'hydro_bal_revenues': np.array(hydro_bal_revenues),
    }

    # Save checkpoint
    try:
        pd.to_pickle(results, checkpoint_path)
    except Exception:
        pass

    return results


def plot_one_dimensional_results(results, show_total: bool = True):
    """Plot wind and hydro revenues vs risk tolerance.
    
    Args:
        results: dict from generate_one_dimensional_results
        show_total: if True, also plot total revenue (wind + hydro)
    """
    import matplotlib.pyplot as plt

    risk_values = results['risk_values']
    wind_revenues = results['wind_revenues']
    hydro_revenues = results['hydro_revenues']

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(risk_values, wind_revenues, '-', color='#4CAF50', linewidth=2, 
            label='Wind Agent Revenue')
    ax.plot(risk_values, hydro_revenues, '-', color='#2196F3', linewidth=2, 
            label='Hydro Agent Revenue')
    
    if show_total:
        total_revenues = wind_revenues + hydro_revenues
        ax.plot(risk_values, total_revenues, '--', color='#9C27B0', linewidth=2, 
                label='Total Revenue', alpha=0.7)

    ax.set_xlabel('Wind Strategy', fontsize=16)
    ax.set_ylabel('Revenue (€)', fontsize=16)
    ax.set_title('Revenue vs Wind Strategy', fontsize=18)
    ax.legend(loc='best', fontsize=14)
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_revenue_share(results):
    """Plot the share of total revenue going to wind vs hydro."""
    import matplotlib.pyplot as plt

    risk_values = results['risk_values']
    wind_revenues = results['wind_revenues']
    hydro_revenues = results['hydro_revenues']
    total = wind_revenues + hydro_revenues

    wind_share = wind_revenues / total * 100
    hydro_share = hydro_revenues / total * 100

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.stackplot(risk_values, wind_share, hydro_share, 
                 labels=['Wind Agent', 'Hydro Agent'],
                 colors=['#4CAF50', '#2196F3'], alpha=0.8)

    ax.set_xlabel('Wind Strategy', fontsize=12)
    ax.set_ylabel('Revenue Share (%)', fontsize=12)
    ax.set_title('Revenue Distribution vs Wind Strategy', fontsize=14)
    ax.legend(loc='upper right')
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.show()


def plot_da_revenue(results):
    """Plot DA (Day-Ahead) revenues only for wind and hydro."""
    import matplotlib.pyplot as plt

    risk_values = results['risk_values']
    wind_da = results['wind_da_revenues']
    hydro_da = results['hydro_da_revenues']

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(risk_values, wind_da, '-', color='#4CAF50', linewidth=2, 
            label='Wind Agent DA Revenue')
    ax.plot(risk_values, hydro_da, '-', color='#2196F3', linewidth=2, 
            label='Hydro Agent DA Revenue')

    ax.set_xlabel('Wind Strategy', fontsize=16)
    ax.set_ylabel('DA Revenue (€)', fontsize=16)
    ax.set_title('Day-Ahead Revenue vs Wind Strategy', fontsize=18)
    ax.legend(loc='best', fontsize=14)
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_balancing_revenue(results):
    """Plot Balancing revenues only for wind and hydro."""
    import matplotlib.pyplot as plt

    risk_values = results['risk_values']
    wind_bal = results['wind_bal_revenues']
    hydro_bal = results['hydro_bal_revenues']

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(risk_values, wind_bal, '-', color='#4CAF50', linewidth=2, 
            label='Wind Agent Balancing Revenue')
    ax.plot(risk_values, hydro_bal, '-', color='#2196F3', linewidth=2, 
            label='Hydro Agent Balancing Revenue')

    ax.set_xlabel('Wind Strategy', fontsize=16)
    ax.set_ylabel('Balancing Revenue (€)', fontsize=16)
    ax.set_title('Balancing Revenue vs Wind Strategy', fontsize=18)
    ax.legend(loc='best', fontsize=14)
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_wind_revenue_breakdown(results):
    """Plot wind agent total, DA, and balancing revenues in one plot."""
    import matplotlib.pyplot as plt

    risk_values = results['risk_values']
    wind_total = results['wind_revenues']
    wind_da = results['wind_da_revenues']
    wind_bal = results['wind_bal_revenues']

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(risk_values, wind_total, '-', color='#4CAF50', linewidth=2, 
            label='Total Revenue')
    ax.plot(risk_values, wind_da, '-', color='#2196F3', linewidth=2, 
            label='DA Revenue')
    ax.plot(risk_values, wind_bal, '-', color='#FF9800', linewidth=2, 
            label='Balancing Revenue')

    ax.set_xlabel('Wind Strategy', fontsize=16)
    ax.set_ylabel('Revenue (€)', fontsize=16)
    ax.set_title('Wind Agent Revenue Breakdown', fontsize=18)
    ax.legend(loc='best', fontsize=14)
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def run_one_dimensional_agent_analysis():
    """Main entry point for one-dimensional analysis."""
    ensemble = True
    n_simulations = 10

    results = generate_one_dimensional_results(
        force_recompute=True,
        ensemble=ensemble,
        n_simulations=n_simulations
    )

    plot_one_dimensional_results(results)
    plot_da_revenue(results)
    plot_balancing_revenue(results)
    plot_wind_revenue_breakdown(results)