import pandas as pd
import numpy as np

class WindPlant:
    def __init__(self, config):
        """ Wind agent initialized from configuration dictionary
        """
        self.type = "wind"
        self.name = config.get("name", "WindPlant")
        self.installed_capacity_mw = config.get("installed_capacity_mw", 0.0)
        self.strategy = config.get("strategy")
        self.risk_tolerance = config.get("risk_tolerance")

        self.DA_bid_production = {}
        self.DA_revenue = {}
        self.balancing_revenue = {}
        self.true_strategy = {}

    def __str__(self):
        return f"Wind  - name={self.name},  cap={self.installed_capacity_mw} MW, risk_tolerance={self.risk_tolerance})"
    
    def make_DA_bid(self, market_state, day):
        """ Create a bidding curve for the day ahead market.
            Step 1: Fetch expected wind generation for the day from market_state.
            Step 2: Process the forecast data to an expected generation profile.
            Step 3: Based on the agent's DA strategy, create a bidding curve.
        """

        # Step 1: Fetch expected wind generation for the day
        day_string = (day - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        forecast_profile = market_state.forecast_data["wind_forecast"][day_string].get("expected", [])

        # Step 2: Process the forecast data to an expected generation profile.
        forecast_max = market_state.max_wind
        normalized_profile = forecast_profile / forecast_max
        expected_generation_mw = normalized_profile * self.installed_capacity_mw

        self.DA_bid_production[(day).strftime("%Y-%m-%d")] = np.minimum(
            normalized_profile * self.risk_tolerance * self.installed_capacity_mw,
            self.installed_capacity_mw
        )

        # Step 3: Based on the agent's DA strategy, create a bidding curve.
        bid_curve = {}
        min_price = -5000
        breakeven_price = 0
        max_price = 5000
        for period in range(96):
            expected_gen = expected_generation_mw[period]
            bid_curve[period] = {}
            bid_curve[period][min_price] = 0
            bid_curve[period][breakeven_price] = min(expected_gen*self.risk_tolerance, self.installed_capacity_mw)
            bid_curve[period][max_price] = self.installed_capacity_mw
        return bid_curve
    
    def get_daily_revenue(self, day_str):
        """Get total revenue for a specific day"""
        da_revenue = self.DA_revenue.get(day_str, np.zeros(96))
        balancing_revenue = self.balancing_revenue.get(day_str, np.zeros(96))
        return np.sum(da_revenue) + np.sum(balancing_revenue)
    
    def get_total_revenue(self):
        """Get total revenue across all simulated days"""
        total_da = sum(np.sum(revenue) for revenue in self.DA_revenue.values())
        total_balancing = sum(np.sum(revenue) for revenue in self.balancing_revenue.values())
        return total_da + total_balancing
    
    def get_cumulative_revenue_series(self):
        """Get cumulative revenue series for plotting"""
        # Get all days and sort them
        all_days = sorted(set(list(self.DA_revenue.keys()) + list(self.balancing_revenue.keys())))
        
        cumulative_revenue = []
        running_total = 0
        
        for day in all_days:
            daily_revenue = self.get_daily_revenue(day)
            running_total += daily_revenue
            cumulative_revenue.append(running_total)
        
        return all_days, cumulative_revenue
    
    def get_observed_strategy(self):
        """ Get the average observed strategy over the simulation period """
        daily_strategies = list(self.true_strategy.values())
        return np.mean(daily_strategies)