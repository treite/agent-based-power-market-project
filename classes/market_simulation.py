import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from classes.agents.windplant import WindPlant
from classes.agents.hydroplant import HydroPlant
from classes.market_state import MarketState


class MarketSim:
    """Market simulation class"""

    def __init__(self, yaml_file=None):
        self.config = self._load_yaml(yaml_file)
        self.simulation_config = self.config.get("simulation", {})
        self.agents = self._init_agents(self.config.get("agents", []))
        self.session = None  # Store session for reuse across simulation


    ### External functions ###
    def run_simulation(self):
        """ The market simulation main loop aims to first generate the day ahead prices, and then 
            let each agent buy themselves into balance in the balancing market.
            Step 1: First, create a market state that the agents can observe to make their decisions.
            Step 2: Each agent has to make its bids based on the market state and their own strategies.
            Step 3: A clearing algorithm determines the day ahead prices, and the agents are notified about their commitments.
            Step 4: Balancing prices are formed based on day ahead bids and market state.
            Step 5: Agent gets paid for their day ahead commitments.
            Step 6: Each agent has to settle its imbalances in the balancing market.
        """
        plot_counter = 0
        max_plots = self.simulation_config.get("max_plots", 3)
        
        for day in range(self.simulation_config.get("duration_days", 1)):
            day = pd.to_datetime(self.simulation_config.get("start_date")) + pd.Timedelta(days=day)
            daystring = day.strftime("%Y-%m-%d")
            if daystring == "2025-04-07":
                pass

            # Step 1: Create market state for the day
            state = MarketState(day, config=self.simulation_config, plot=False, session=self.session)
            # Capture session from MarketState for reuse
            if hasattr(state, 'session') and state.session is not None:
                self.session = state.session

            # Step 2: Each agent makes its bids
            agent_bids = self._get_DA_bids_for_day(self.agents, state, day)

            # Step 3: DA market clearing
            demand_mw = self.simulation_config.get("constant_demand_mw", 300)
            DA_prices = self._clear_DA_market(state, agent_bids, self.agents, day=day.strftime("%Y-%m-%d"), demand_mw=demand_mw)
            
            # Step 4: Generate balancing prices
            balancing_up_prices, balancing_down_prices = self._generate_balancing_prices(state, self.agents)
            
            if verbose := self.simulation_config.get("verbose", False):
                print(f"Day Ahead Prices for {day.strftime('%Y-%m-%d')}: {DA_prices}")
                
                # Only show plots for the first max_plots days (0 means no plots)
                if plot_counter < max_plots and max_plots > 0:
                    self._plot_market_prices(DA_prices, balancing_up_prices, balancing_down_prices, day.strftime("%Y-%m-%d"), state)
                    plot_counter += 1
                elif plot_counter == max_plots and max_plots > 0:
                    print(f"Plot limit reached ({max_plots} plots shown). Set 'max_plots' in config to change this limit.")
                    plot_counter += 1  # Increment to avoid printing this message multiple times

            # Step 5: Agent gets paid for their day ahead commitments
            for agent in self.agents:
                DA_revenue = DA_prices * agent.DA_schedule.get(day.strftime("%Y-%m-%d"), np.zeros(96))
                agent.DA_revenue[day.strftime("%Y-%m-%d")] = DA_revenue

            # Step 6: Settle imbalances in balancing market
            self._do_balancing(self.agents, state, (balancing_up_prices, balancing_down_prices))

    def plot_revenue(self):
        """Plot cumulative revenue for wind agents over the simulation period"""
        # Filter wind agents
        wind_agents = [agent for agent in self.agents if agent.type == "wind"]
        
        if not wind_agents:
            print("No wind agents found for revenue plotting.")
            return
        
        plt.figure(figsize=(12, 8))
        
        # Plot cumulative revenue for each wind agent
        for agent in wind_agents:
            days, cumulative_revenue = agent.get_cumulative_revenue_series()
            
            if len(days) > 0:
                # Convert days to datetime for better x-axis formatting
                day_dates = [pd.to_datetime(day) for day in days]
                
                # Create label with risk profile information
                risk_label = f" (Risk: {agent.risk_tolerance})"
                
                # Plot the cumulative revenue line
                plt.plot(day_dates, cumulative_revenue, 'o-', linewidth=2, markersize=0, 
                        label=f'{agent.name}{risk_label} (Total: {agent.get_total_revenue():,.0f} €)', alpha=0.8)
        
        # Formatting
        plt.title('Cumulative Revenue by Wind Agent', fontsize=14)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Cumulative Revenue (€)', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        
        # Format y-axis to show currency
        plt.ticklabel_format(style='plain', axis='y')
        
        # Rotate x-axis labels for better readability
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        # Print summary statistics
        print("\n=== Wind Agent Revenue Summary ===")
        for agent in wind_agents:
            total_revenue = agent.get_total_revenue()
            avg_daily = total_revenue / len(agent.DA_revenue) if len(agent.DA_revenue) > 0 else 0
            print(f"{agent.name}: Total = {total_revenue:,.0f} €, Daily Average = {avg_daily:,.0f} €")
        print()

    def print_results(self):
            print("\n=== Simulation Configuration Summary ===")
            print(f"Name:            {self.simulation_config.get('name', 'simulation')}")
            print(f"Start date:      {self.simulation_config.get('start_date', 'N/A')}")
            print(f"Duration (days): {self.simulation_config.get('duration_days', 'N/A')}")
            print("\nAgents:")
            for a in self.agents:
                print(f"  - {a}")
            print()


    ### Internal functions ###
    def _load_yaml(self, config_path):
        path = Path(__file__).parent.parent / config_path
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ValueError("Top-level YAML content must be a mapping (dict)")
        return data

    def _init_agents(self, agent_config):
        agents = []
        for a_conf in agent_config:
            atype = str(a_conf.get("type", "")).lower()
            if atype == "wind":
                agents.append(WindPlant(config=a_conf))
            elif atype == "hydro":
                agents.append(HydroPlant(config=a_conf))
            else:
                raise ValueError(f"Unknown agent type: {a_conf.get('type')}")
        return agents

    def _get_DA_bids_for_day(self, agents, state, day):
        """ Collect bids from all agents for the day ahead market.
            Each bid is represented as a dictionary. The keys are prices, and the values are quantities the agent is willing to sell at that price.
            The final bid will be a dictionary of any length the agent needs in order to reflect its pricing strategy.
        """
        bids = {}
        for agent in agents:
            bid = agent.make_DA_bid(state, day)
            bids[agent.name] = bid
        return bids

    def _clear_DA_market(self, market_state, agent_bids, agents, day, demand_mw=300):
        """
        Clear the day-ahead market by processing bids and creating optimal dispatch.
        
        Args:
            agent_bids: Dictionary with agent names as keys and bid curves (price->quantity dicts) as values
            agents: List of agent objects
            demand_mw: Flat demand in MW (default 150 MW)
        
        Returns:
            DA_prices: Array of 24 hourly clearing prices
        """
        verbose = self.simulation_config.get("verbose", False)
        
        # Initialize results
        num_timesteps = 96
        DA_prices = np.zeros(num_timesteps)
        
        # Create agent lookup by name
        agent_lookup = {agent.name: agent for agent in agents}
        
        # Process each hour independently
        for hour in range(num_timesteps):
            if verbose and hour == 0:
                print(f"\n[Market Clearing] Processing hour {hour} (showing first hour only)")
            # Convert bidding curves to incremental offers to avoid double-counting capacity
            all_offers = []
            
            for agent_name, bid_curve in agent_bids.items():
                # Convert cumulative bid curve to incremental offers
                sorted_bids = sorted(bid_curve[hour].items(), key=lambda x: x[0])  # Sort by price
                
                prev_quantity = 0
                for price, cumulative_quantity in sorted_bids:
                    if cumulative_quantity > prev_quantity:
                        # This is the incremental capacity offered at this price
                        incremental_quantity = cumulative_quantity - prev_quantity
                        all_offers.append((price, incremental_quantity, agent_name))
                        prev_quantity = cumulative_quantity
                    # If cumulative_quantity <= prev_quantity, skip (invalid bid curve)
            
            # Sort offers by price (cheapest first)
            all_offers.sort(key=lambda x: x[0])
            
            # Group offers by price to handle ties fairly
            price_groups = {}
            for price, quantity, agent_name in all_offers:
                if price not in price_groups:
                    price_groups[price] = []
                price_groups[price].append((quantity, agent_name))
            
            # Clear the market: process price groups in order
            cumulative_supply = 0
            clearing_price = 0
            agent_dispatch = {}  # Track how much each agent supplies
            
            for price in sorted(price_groups.keys()):
                if cumulative_supply >= demand_mw:
                    # Demand already met
                    break
                
                offers_at_price = price_groups[price]
                total_available_at_price = sum(quantity for quantity, _ in offers_at_price)
                remaining_demand = demand_mw - cumulative_supply
                
                if total_available_at_price <= remaining_demand:
                    # Accept all offers at this price level
                    for quantity, agent_name in offers_at_price:
                        if agent_name not in agent_dispatch:
                            agent_dispatch[agent_name] = 0
                        agent_dispatch[agent_name] += quantity
                        cumulative_supply += quantity
                        clearing_price = price
                        
                        if verbose and hour == 0:
                            print(f"  {agent_name}: {quantity:.2f} MW @ {price:.2f} €/MWh (incremental)")
                
                else:
                    # Proportional allocation for tied bids at marginal price
                    allocation_ratio = remaining_demand / total_available_at_price
                    
                    if verbose and hour == 0:
                        print(f"  Proportional allocation at {price:.2f} €/MWh (ratio: {allocation_ratio:.3f})")
                    
                    for quantity, agent_name in offers_at_price:
                        allocated_quantity = quantity * allocation_ratio
                        if agent_name not in agent_dispatch:
                            agent_dispatch[agent_name] = 0
                        agent_dispatch[agent_name] += allocated_quantity
                        cumulative_supply += allocated_quantity
                        clearing_price = price
                        
                        if verbose and hour == 0:
                            print(f"    {agent_name}: {allocated_quantity:.2f} MW @ {price:.2f} €/MWh (proportional from {quantity:.2f} MW incremental)")
                    
                    # Demand should now be exactly met. We set it equal to demand to avoid floating point issues.
                    cumulative_supply = demand_mw

                    break
            
            # Handle case where supply doesn't meet demand
            if cumulative_supply < demand_mw:
                if verbose:
                    print(f"  WARNING: Hour {hour} - Insufficient supply! Got {cumulative_supply:.2f} MW, need {demand_mw} MW")
                # Set a high scarcity price
                clearing_price = 3000  # Value of lost load
            
            # Store the clearing price for this hour
            DA_prices[hour] = clearing_price
            
            # Notify agents of their commitments for this hour
            day_string = day  # Placeholder - should be passed from run_simulation
            for agent_name, dispatched in agent_dispatch.items():
                agent = agent_lookup[agent_name]
                # Initialize schedule if needed
                if not hasattr(agent, 'DA_schedule'):
                    agent.DA_schedule = {}
                if day_string not in agent.DA_schedule:
                    agent.DA_schedule[day_string] = np.zeros(num_timesteps)
                
                # Record the commitment
                agent.DA_schedule[day_string][hour] = dispatched
            
            if verbose and hour == 0:
                print(f"  Clearing price: {clearing_price:.2f} €/MWh")
                print(f"  Total supply: {cumulative_supply:.2f} MW")

            # Ensure all agents have a DA_schedule entry for this day/hour (zero if not dispatched)
            for agent in agents:
                if not hasattr(agent, 'DA_schedule'):
                    agent.DA_schedule = {}
                if day_string not in agent.DA_schedule:
                    agent.DA_schedule[day_string] = np.zeros(num_timesteps)
                # If agent wasn't dispatched this hour, their value is already 0 from initialization
        
        if verbose:
            print(f"\n[Market Clearing] Average DA price: {np.mean(DA_prices):.2f} €/MWh")
            print(f"[Market Clearing] Price range: {np.min(DA_prices):.2f} - {np.max(DA_prices):.2f} €/MWh")
        
        market_state.DA_prices = DA_prices
        return DA_prices

    def _plot_market_prices(self, DA_prices, balancing_up_prices, balancing_down_prices, day_str, market_state):
        """Plot the Day Ahead prices, balancing up prices, balancing down prices and wind production for visualization"""
        # Convert 96 15-minute intervals to hourly averages for cleaner visualization
        hourly_da_prices = []
        hourly_up_prices = []
        hourly_down_prices = []
        for hour in range(24):
            start_idx = hour * 4
            end_idx = start_idx + 4
            hourly_da_prices.append(np.mean(DA_prices[start_idx:end_idx]))
            hourly_up_prices.append(np.mean(balancing_up_prices[start_idx:end_idx]))
            hourly_down_prices.append(np.mean(balancing_down_prices[start_idx:end_idx]))
        
        # Get actual wind production and forecast based on normalized data * total installed capacity
        # Calculate total wind capacity from agents
        total_wind_capacity = sum(agent.installed_capacity_mw for agent in self.agents if agent.type == "wind")
        
        # Get normalized wind forecast and convert to actual production
        wind_real = market_state.real_data.get("wind_real", np.zeros(96))
        # Normalize by max wind and multiply by total capacity
        wind_production_mw = (wind_real / market_state.max_wind) * total_wind_capacity
        
        # Get wind forecast from prior day (same logic as wind agents use)
        day_obj = pd.to_datetime(day_str)
        forecast_day_string = (day_obj - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        wind_forecast_data = market_state.forecast_data.get("wind_forecast", {}).get(forecast_day_string, {})
        wind_forecast_expected = wind_forecast_data.get("expected", np.zeros(96))
        # Normalize and convert to MW
        wind_forecast_mw = (wind_forecast_expected / market_state.max_wind) * total_wind_capacity
        
        # Convert both actual and forecast to hourly averages
        hourly_wind_actual = []
        hourly_wind_forecast = []
        for hour in range(24):
            start_idx = hour * 4
            end_idx = start_idx + 4
            
            # Actual wind production
            if len(wind_production_mw) >= end_idx:
                hourly_avg_actual = np.mean(wind_production_mw[start_idx:end_idx])
            else:
                hourly_avg_actual = 0
            hourly_wind_actual.append(hourly_avg_actual)
            
            # Forecast wind production
            if len(wind_forecast_mw) >= end_idx:
                hourly_avg_forecast = np.mean(wind_forecast_mw[start_idx:end_idx])
            else:
                hourly_avg_forecast = 0
            hourly_wind_forecast.append(hourly_avg_forecast)
        
        # Create the plot with dual y-axes
        hours = np.arange(24)
        fig, ax1 = plt.subplots(figsize=(14, 8))
        
        # Plot prices on left y-axis
        ax1.set_xlabel('Hour of Day', fontsize=12)
        ax1.set_ylabel('Price (€/MWh)', fontsize=12)
        
        # Plot all three price series
        line1 = ax1.plot(hours, hourly_da_prices, 'o-', linewidth=3, markersize=6, color='blue', 
                        label='Day Ahead Prices', alpha=0.8)
        line2 = ax1.plot(hours, hourly_up_prices, '^-', linewidth=2, markersize=5, color='red', 
                        label='Balancing Up Prices', alpha=0.7)
        line3 = ax1.plot(hours, hourly_down_prices, 'v-', linewidth=2, markersize=5, color='darkred', 
                        label='Balancing Down Prices', alpha=0.7)
        
        # Fill between up and down prices to show balancing band
        ax1.fill_between(hours, hourly_down_prices, hourly_up_prices, alpha=0.2, color='gray', 
                        label='Balancing Price Band')
        
        ax1.tick_params(axis='y')
        
        # Create second y-axis for wind production
        ax2 = ax1.twinx()
        color_wind_actual = 'green'
        color_wind_forecast = 'darkgreen'
        ax2.set_ylabel('Wind Production (MW)', color=color_wind_actual, fontsize=12)
        
        # Plot both actual and forecast wind production
        line4 = ax2.plot(hours, hourly_wind_actual, 's-', linewidth=2, markersize=4, 
                        color=color_wind_actual, label='Actual Wind Production', alpha=0.8)
        line5 = ax2.plot(hours, hourly_wind_forecast, 'o--', linewidth=1.5, markersize=3, 
                        color=color_wind_forecast, label='Forecast Wind Production', alpha=0.6)
        ax2.tick_params(axis='y', labelcolor=color_wind_actual)
        
        # Set title and grid
        ax1.set_title(f'Market Prices & Wind Production - {day_str}', fontsize=14, pad=20)
        ax1.grid(True, alpha=0.3)
        
        # Set x-axis to show all 24 hours
        ax1.set_xlim(0, 23)
        ax1.set_xticks(range(0, 24, 2))  # Show every 2 hours
        
        # Set y-axis to always include zero for prices
        all_prices = hourly_da_prices + hourly_up_prices + hourly_down_prices
        min_price = min(all_prices)
        max_price = max(all_prices)
        # Ensure y-axis starts at 0 or below if there are negative prices
        y_min = min(0, min_price * 1.1)  # 10% margin below minimum if negative
        y_max = max_price * 1.1  # 10% margin above maximum
        ax1.set_ylim(y_min, y_max)
        
        # Combine legends
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=9)
        
        # Add statistics as text
        min_da = np.min(hourly_da_prices)
        max_da = np.max(hourly_da_prices)
        avg_da = np.mean(hourly_da_prices)
        min_up = np.min(hourly_up_prices)
        max_up = np.max(hourly_up_prices)
        avg_up = np.mean(hourly_up_prices)
        min_down = np.min(hourly_down_prices)
        max_down = np.max(hourly_down_prices)
        avg_down = np.mean(hourly_down_prices)
        avg_wind_actual = np.mean(hourly_wind_actual)
        avg_wind_forecast = np.mean(hourly_wind_forecast)
        
        plt.tight_layout()
        plt.show()

    def _generate_balancing_prices(self, market_state, agents):
        """ Function that generates balancing prices based on a few different principles.
            1. The balancing prices want to nudge the power system in the balance improving direction.
            2. Price formation has to be endogenous to the market state and the bids from the agents.
            3. If more energy is available from the wind than what was forecast, we can assume a surplus situation and vice versa. All agents, regardless of
            their initial strategy, will probably have more available than anticipated.
            4. When there is surplus, the prices should be lower than the day ahead prices to encourage consumption, and vice versa for deficit situations.
            5. If the bid share of wind power compared to installed capacity is lower than the share of actual production compared to installed capacity,
               it means that the wind power producers should have more available than they have bid into the market, indicating a surplus situation.
            6. Extreme events should be occuring every once in a while, with very high or very low balancing prices to reflect scarcity or excess.
            7. More difficult forecasting conditions should lead to higher premiums and higher volatility in balancing prices.

            Steps to calculate balancing prices:
            Step 1: Find total installed wind capacity from agents. np array of 96 values.
            Step 2: Find what the agents have collectively bid into the day ahead market. np array of 96 values.
            Step 3: Calculate the share of bid wind power compared to installed capacity. np array of 96 values.
            Step 4: Find actual wind production from market state. np array of 96 values.
            Step 5: Calculate the share of actual wind power compared to installed capacity.
            Step 6: Find the difference between the two shares to determine surplus/deficit.
            Step 7: Obtain a metric for the spread of the ensembles in the forecast.
            Step 8: Calculate a mean for later use in balancing price formation. The mean should be nudged by both the surplus/deficit and the forecast spread.
            Step 9: Calculate a std deviation for later use in balancing price formation. The std should be nudged by the forecast spread.
            Step 10: Draw balancing premiums from a normal distribution, with a mean and std deviation calculated above.
            Step 11: Add to the premiums an array with few but extreme values to ensure some extreme balancing prices.
            Step 12: Apply the balancing premiums to the day ahead prices to get the final balancing prices.
        """
        # Step 1: Total installed wind capacity of agents
        total_wind_capacity = np.full(96, sum(agent.installed_capacity_mw for agent in agents if agent.type == "wind"))
        
        # Step 2: Total bid wind power in DA market
        total_bid_wind_power = np.zeros(96)
        for agent in agents:
            if agent.type == "wind":
                day_string = (market_state.date).strftime("%Y-%m-%d")
                if hasattr(agent, 'DA_schedule') and day_string in agent.DA_schedule:
                    total_bid_wind_power += agent.DA_schedule[day_string]

        # Step 3: Share of bid wind power compared to installed capacity
        share_bid_wind_power = total_bid_wind_power / total_wind_capacity

        # Step 4: Actual wind production from market state
        wind_real = market_state.real_data.get("wind_real", (np.zeros(96), None))
        

        # Step 5: Share of actual production compared to installed capacity
        installed_capacity = market_state.max_wind
        share_actual_wind_power = wind_real / installed_capacity

        # Step 6: Difference between the two shares
        share_difference = share_actual_wind_power - share_bid_wind_power
        avg_value_shares = (share_actual_wind_power + share_bid_wind_power) / 2
        scaled_difference = share_difference / (avg_value_shares + 1e-6)
        
        # Step 7: Spread of ensembles in forecast
        daily_ensembles = []
        for day in range(7):
            day_string = (market_state.date - pd.Timedelta(days=day+1)).strftime("%Y-%m-%d")
            ensembles = market_state.forecast_data["wind_forecast"].get(day_string, {}).get("ensembles", [])
            daily_ensembles.append(ensembles)
        
        spread_scores = []
        for day in range(7):
            ensembles = daily_ensembles[day]
            average_curve = np.mean(ensembles, axis=0)
            avg_distance_from_curve = np.mean(np.abs(ensembles - average_curve), axis=0)
            spread_score = np.mean(avg_distance_from_curve) / (np.mean(average_curve))
            spread_scores.append(spread_score)
        forecast_spread_metric = np.mean(spread_scores)

        # Step 8: Calculate mean for balancing premium
        """ Each time step, a draw from a random normal distribution is made to determine the balancing premium. Therefore we need a full array of means.
            If scaled_difference is positive (actual > bid), we are in surplus and the mean should be negative to nudge prices down, and vice versa.
            If forecast spread is high, the mean effect should be amplified.

        """
        balancing_mean = -0.2 * scaled_difference * (1 + forecast_spread_metric) * market_state.DA_prices
        
        # Step 9: Calculate std deviation for balancing premium
        balancing_std = np.abs(0.4 * (1 + forecast_spread_metric) * market_state.DA_prices)
        balancing_std = np.abs(2*(1 + forecast_spread_metric))

        # Step 10: Draw balancing premiums from normal distribution
        balancing_premiums = np.random.normal(loc=balancing_mean, scale=balancing_std)

        # Step 11: Add extreme values
        extreme_values_per_day = market_state.config.get("extreme_values_per_day", 0.04)
        
        prob_per_step = extreme_values_per_day / 96
        extreme_highs = np.zeros(96)
        extreme_lows = np.zeros(96)
        
        for i in range(96):
            if np.random.random() < prob_per_step:
                extreme_highs[i] = 5000
        
            if np.random.random() < prob_per_step:
                extreme_lows[i] = -5000
        
        balancing_premiums = balancing_premiums + extreme_highs + extreme_lows


        # Step 12: Apply balancing premiums to DA prices
        balancing_up = np.where(balancing_premiums < 0.05 * market_state.DA_prices, 
                       market_state.DA_prices, 
                       market_state.DA_prices + balancing_premiums)
        balancing_down = np.where(balancing_premiums > -0.05 * market_state.DA_prices,
                         market_state.DA_prices,
                         market_state.DA_prices + balancing_premiums)
        
        return balancing_up, balancing_down
    
    def _do_balancing(self, agents, market_state, balancing_prices):
        """ In this stage, agents have to use the balancing market to ensure they meet their commitments.
        That means that if they are short, they have to buy energy in the balancing up market, and if they are long,
        they have to sell energy in the balancing down market.
        
        Wind agents: actual production is based on wind data
        Hydro agent: actual production is whatever is needed after wind agents have settled (fills the gap)
        """
        day = market_state.date.strftime("%Y-%m-%d")
        
        # Get total demand
        demand_mw = self.simulation_config.get("constant_demand_mw", 300)
        
        # First, calculate wind agents' actual production and balancing
        total_wind_actual_production = np.zeros(96)
        
        for agent in agents:
            if agent.type == "wind":
                DA_schedule = agent.DA_schedule.get(day, np.zeros(96))
                actual_production = agent.installed_capacity_mw * (market_state.real_data.get("wind_real", np.zeros(96)) / market_state.max_wind)
                total_wind_actual_production += actual_production
                
                surplus = actual_production - DA_schedule
                extra_profit = np.where(surplus > 0, surplus * balancing_prices[0], 0)
                extra_loss = np.where(surplus < 0, -surplus * balancing_prices[1], 0)
                balancing_revenue = extra_profit - extra_loss
                agent.balancing_revenue[day] = balancing_revenue

                # Log the actual observed strategy for that day
                bid_production = agent.DA_bid_production.get(day, np.zeros(96))
                share_strategy = bid_production / (actual_production + 1e-7)
                observed_strategy = np.sum(share_strategy) / 96
                agent.true_strategy[day] = observed_strategy
        
        # Now handle hydro agent - actual production is demand minus total wind actual production
        for agent in agents:
            if agent.type == "hydro":
                DA_schedule = agent.DA_schedule.get(day, np.zeros(96))
                # Hydro produces whatever is needed to meet demand after wind
                actual_production = demand_mw - total_wind_actual_production
                # Cap at installed capacity and ensure non-negative
                actual_production = np.clip(actual_production, 0, agent.installed_capacity_mw)
                
                surplus = actual_production - DA_schedule
                extra_profit = np.where(surplus > 0, surplus * balancing_prices[0], 0)
                extra_loss = np.where(surplus < 0, -surplus * balancing_prices[1], 0)
                balancing_revenue = extra_profit - extra_loss
                agent.balancing_revenue[day] = balancing_revenue

    