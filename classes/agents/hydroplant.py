import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

class HydroPlant:
    def __init__(self, config=None):
        """Hydro agent initialized from configuration dictionary
        """
        self.type = "hydro"
        self.name = config.get("name", "HydroPlant")
        self.installed_capacity_mw = config.get("installed_capacity_mw", 0.0)
        self.strategy = config.get("strategy")
        self.risk_tolerance = config.get("risk_tolerance")

        self.DA_revenue = {}
        self.balancing_revenue = {}

    def __str__(self):
        return f"Hydro - name={self.name}, cap={self.installed_capacity_mw} MW, risk_tolerance={self.risk_tolerance})"

    def make_DA_bid(self, market_state, day, number_of_points=100):
        """ Create a bidding curve for the day ahead market.
            Step 1: Estimate water value based on ror_data.
            Step 2: Process the forecast data to an expected generation profile.
            Step 3: Based on the agent's DA strategy, create a bidding curve.
        """

        # Step 1: Estimate water value based on ror_data.
        day_string = (day - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        ror_profile = market_state.forecast_data["ror_forecast"][day_string]["expected"]
        ror_normal = market_state.real_data["ror_real"]
        deviation = (ror_profile - ror_normal)/ror_normal
        water_value = 50 + (deviation.mean()) * 100

        # Step 2: Generate curve to put in bidding table.
        max_cap = water_value
        min_cap = water_value - 60
        n_points_between = [min_cap + i * (max_cap - min_cap) / (number_of_points - 1) for i in range(number_of_points)]
        bidding_amounts = [
            self.installed_capacity_mw * ((price-min_cap)/(water_value - min_cap))**2 
            for price in n_points_between
        ]

        # (price-min_cap)/water_value = 0 when price = min_cap
        # (price-min_cap)/water_value should = 1 when price = water_value. Though that does not happen now.
        # 

        # Debugging plot
        verbose = market_state.config.get("verbose", False)
        if False:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(n_points_between, bidding_amounts, 'o-', linewidth=2, markersize=8, label='Bid Curve')
            ax.set_xlabel('Price Points (€/MWh)', fontsize=12)
            ax.set_ylabel('Bidding Amounts (MW)', fontsize=12)
            ax.set_title(f'{self.name} - Day Ahead Bid Curve\nWater Value: {water_value:.2f} €/MWh', fontsize=14)
            ax.grid(True, alpha=0.3)
            ax.legend()
            
            # Add annotations for first and last points
            ax.annotate(f'Min: {n_points_between[0]:.2f}€\n{bidding_amounts[0]:.2f}MW', 
                       xy=(n_points_between[0], bidding_amounts[0]),
                       xytext=(10, 10), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
                       fontsize=9)
            ax.annotate(f'Max: {n_points_between[-1]:.2f}€\n{bidding_amounts[-1]:.2f}MW', 
                       xy=(n_points_between[-1], bidding_amounts[-1]),
                       xytext=(-80, -30), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
                       fontsize=9)
            
            plt.tight_layout()
            plt.show()

        # Create the price->quantity mapping (same for all periods since water value is constant)
        single_period_bid = {price: amount for price, amount in zip(n_points_between, bidding_amounts)}
        
        # Replicate this bid curve for all 96 15-minute intervals (matching wind agent format)
        bid_curve = {}
        for period in range(96):
            bid_curve[period] = single_period_bid.copy()

        # Calculate and print the sum of all bidding amounts across all periods
        max_bidding_amount = max(bidding_amounts)
        if False:
            max_price = n_points_between[bidding_amounts.index(max_bidding_amount)]
            print(f"Total sum of all bidding amounts: {max_bidding_amount:.2f} MW at price {max_price:.2f} €/MWh")
        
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