import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from classes.datastorage import ForecastStore
from scripts.get_data_from_volue import (
    get_wind_forecast,
    get_ror_forecast,
    get_wind_real,
    get_ror_real,
)
from scripts.volue_insight.volue_insight_credentials import client_id, client_secret
import volue_insight_timeseries


class MarketState:
    """Class representing the market state for a given simulation day.
    """

    def __init__(self, date: pd.Timestamp, config: dict | None = None, plot: bool = False, session=None):
        self.config = config or {}
        self.date = date
        self.plot = plot
        self.verbose = self.config.get("verbose", False)
        self.session = session  # Store passed session for reuse
        date_str = self.date.strftime("%Y-%m-%d")
        if date_str == "2025-05-24":
            pass

        ### Data retrieval
        self.data_storage = ForecastStore()

        # Forecasts
        self.forecast_data = self._get_forecast_data()

        # Real data
        self.real_data = self._get_real_data()
        
        

        if self.plot:
            self.visualize_forecasts()

        self.min_wind, self.max_wind = self._get_min_max()
        
        self.DA_prices = []

    def _get_min_max(self):
        """Scan through all wind forecast ensembles across all days to find global min and max values."""
        min_value = float('inf')
        max_value = float('-inf')
        
        # Iterate through all wind forecasts
        for forecast_date, wind_data in self.forecast_data.get("wind_forecast", {}).items():
            # Get ensembles (list of arrays)
            ensembles = wind_data.get("ensembles", [])
            
            # Scan through each ensemble member
            for ensemble in ensembles:
                if ensemble is not None and len(ensemble) > 0:
                    ensemble_min = np.min(ensemble)
                    ensemble_max = np.max(ensemble)
                    
                    min_value = min(min_value, ensemble_min)
                    max_value = max(max_value, ensemble_max)
        
        # Handle edge case where no data was found
        if min_value == float('inf') or max_value == float('-inf'):
            if self.verbose:
                print("[MarketState] Warning: No wind forecast data found for min/max calculation. Using defaults (0, 1000)")
            return 0.0, 1000.0
        
        if self.verbose:
            print(f"[MarketState] Wind forecast min/max across all ensembles: {min_value:.2f} - {max_value:.2f}")
        
        return min_value, max_value

    def _get_real_data(self):
        real_data = {}
        real_data["wind_real"] = self._get_real_wind_data(self.date)
        real_data["ror_real"] = self._get_real_ror_data(self.date)

        return real_data

    def _get_forecast_data(self):
        forecast_data = {}
        forecast_data["wind_forecast"] = {}
        forecast_data["ror_forecast"] = {}
        for day in range(1, 8):
            forecast_date = self.date - pd.Timedelta(days=day)
            string_date = forecast_date.strftime("%Y-%m-%d")
            if string_date == "2025-05-23":
                pass
            wind_data = self._get_wind_data(forecast_date)
            ror_data = self._get_ror_data(forecast_date)
            forecast_data["wind_forecast"][string_date] = wind_data
            forecast_data["ror_forecast"][string_date] = ror_data

        return forecast_data

    # ---- helpers for clipping to the current simulation day (24h) ----
    def _day_window(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Return [start, end) window for the current simulation day in UTC."""
        start = self.date.normalize()
        # ensure tz-aware UTC
        if start.tzinfo is None:
            start = start.tz_localize("UTC")
        else:
            start = start.tz_convert("UTC")
        end = start + pd.Timedelta(hours=24)
        return start, end

    def _compute_mask(self, start_ts: pd.Timestamp, length: int, freq: pd.Timedelta,
                       window: tuple[pd.Timestamp, pd.Timestamp]) -> np.ndarray:
        """Build a boolean mask for indices falling within [window_start, window_end)."""
        w_start, w_end = window
        # normalize and ensure tz-aware UTC for start_ts
        if start_ts.tzinfo is None:
            s = start_ts.tz_localize("UTC")
            
        else:
            s = start_ts.tz_convert("UTC")
        # Build a time index matching the horizon
        rng = pd.date_range(start=s, periods=length, freq=freq, tz="UTC")
        mask = (rng >= w_start) & (rng < w_end)
        return mask

    def _clip_expected(self, arr: np.ndarray, start_ts: pd.Timestamp, freq: pd.Timedelta) -> np.ndarray:
        window = self._day_window()
        mask = self._compute_mask(start_ts, len(arr), freq, window)
        return arr[mask]

    def _clip_ensembles(self, arr_list, start_ts: pd.Timestamp, freq: pd.Timedelta):
        if arr_list is None:
            return None
        # Compute mask once and apply to all members
        length = len(arr_list[0]) if len(arr_list) > 0 else 0
        window = self._day_window()
        mask = self._compute_mask(start_ts, length, freq, window)
        clipped = []
        for arr in arr_list:
            a = np.asarray(arr)
            clipped.append(a[mask])
        return clipped

    # ---- real (measured) data loaders ----
    def _get_real_wind_data(self, date, force_refresh: bool = False):
        """Fetch measured wind via data module, then clip to 24h array for the day."""
        series, returned_session = get_wind_real(date, force_refresh=force_refresh, verbose=self.verbose, session=self.session)
        # Store session if we got one back
        if returned_session is not None:
            self.session = returned_session
        
        if series is None:
            pass

        start, end = self._day_window()
        idx = series.index
        idx = idx.tz_localize('UTC') if getattr(idx, 'tz', None) is None else idx.tz_convert('UTC')
        series.index = idx
        day_series = series.loc[(series.index >= start) & (series.index < end)]
        return day_series.to_numpy(dtype='float64')

    def _get_real_ror_data(self, date, force_refresh: bool = False,
                           curve_name: str = "pro no2 hydro ror mwh/h cet h r"):
        """Fetch measured ROR via data module, then clip to 24h array for the day."""
        obj, returned_session = get_ror_real(date, force_refresh=force_refresh, curve_name=curve_name, verbose=self.verbose, session=self.session)
        # Store session if we got one back
        if returned_session is not None:
            self.session = returned_session
            
        # Ensure Series
        if isinstance(obj, pd.DataFrame):
            series = obj.iloc[:, 0] if obj.shape[1] >= 1 else pd.Series(dtype='float64')
        else:
            series = obj
        start, end = self._day_window()
        idx = series.index
        idx = idx.tz_localize('UTC') if getattr(idx, 'tz', None) is None else idx.tz_convert('UTC')
        series.index = idx
        day_series = series.loc[(series.index >= start) & (series.index < end)]
        return day_series.to_numpy(dtype='float64')

    def _get_wind_data(self, forecast_date):
        if self.data_storage.have_wind(forecast_date):
            if self.verbose:
                print(f"[MarketState] Wind forecast {forecast_date.date()} loaded from local storage")
            ensembles = self.data_storage.load_wind_ensembles(forecast_date)
            expected = self.data_storage.load_wind_expected(forecast_date)
            # Prefer stored metadata if available
            meta = self.data_storage.load_wind_meta(forecast_date)
            if meta and meta.get("start"):
                start_ts = pd.to_datetime(meta["start"], utc=True)
                secs = meta.get("freq_seconds", 15 * 60) or (15 * 60)
                freq = pd.Timedelta(seconds=int(secs))
            else:
                start_ts = forecast_date
                freq = pd.Timedelta(minutes=15)
            expected_clip = self._clip_expected(np.asarray(expected), start_ts, freq)
            ensembles_clip = self._clip_ensembles(ensembles, start_ts, freq)
            return {"ensembles": ensembles_clip, "expected": expected_clip}
        # Not found locally -> fetch and store
        if self.verbose:
            print(f"[MarketState] Wind forecast {forecast_date.date()} not found locally -> calling API")
        wind_forecast_df = get_wind_forecast(forecast_date, verbose=self.verbose, session=self.session)
        self.data_storage.save_wind_forecast(forecast_date, wind_forecast_df)

        ensembles = self.data_storage.load_wind_ensembles(forecast_date)  # Could be optimized to avoid double read
        expected = self.data_storage.load_wind_expected(forecast_date)
        # Clip after loading (prefer metadata)
        meta = self.data_storage.load_wind_meta(forecast_date)
        if meta and meta.get("start"):
            start_ts = pd.to_datetime(meta["start"], utc=True)
            secs = meta.get("freq_seconds", 15 * 60) or (15 * 60)
            freq = pd.Timedelta(seconds=int(secs))
        else:
            start_ts = forecast_date
            freq = pd.Timedelta(minutes=15)
        expected_clip = self._clip_expected(np.asarray(expected), start_ts, freq)
        ensembles_clip = self._clip_ensembles(ensembles, start_ts, freq)

        return {"ensembles": ensembles_clip, "expected": expected_clip}

    def _get_ror_data(self, forecast_date):
        if self.data_storage.have_ror(forecast_date):
            if self.verbose:
                print(f"[MarketState] ROR forecast {forecast_date.date()} loaded from local storage")
            expected = self.data_storage.load_ror_expected(forecast_date)
            meta = self.data_storage.load_ror_meta(forecast_date)
            if meta and meta.get("start"):
                start_ts = pd.to_datetime(meta["start"], utc=True)
                secs = meta.get("freq_seconds", 3600) or 3600
                freq = pd.Timedelta(seconds=int(secs))
            else:
                # Default: hourly
                start_ts = forecast_date
                freq = pd.Timedelta(hours=1)
            expected_clip = self._clip_expected(np.asarray(expected), start_ts, freq)
            return {"expected": expected_clip}
        # Not found locally -> fetch and store
        if self.verbose:
            print(f"[MarketState] ROR forecast {forecast_date.date()} not found locally -> calling API")
        ror_forecast_series = get_ror_forecast(forecast_date, verbose=self.verbose, session=self.session)
        self.data_storage.save_ror_forecast(forecast_date, ror_forecast_series)

        expected = self.data_storage.load_ror_expected(forecast_date)
        meta = self.data_storage.load_ror_meta(forecast_date)
        if meta and meta.get("start"):
            start_ts = pd.to_datetime(meta["start"], utc=True)
            secs = meta.get("freq_seconds", 3600) or 3600
            freq = pd.Timedelta(seconds=int(secs))
        else:
            start_ts = forecast_date
            freq = pd.Timedelta(hours=1)
        expected_clip = self._clip_expected(np.asarray(expected), start_ts, freq)
        return {"expected": expected_clip}

    def visualize_forecasts(self, show: bool = True, save_path: str | None = None):
        """Plot wind and ROR forecasts colored by how early they were made, and overlay actuals.

        - Color encodes recency: older forecasts are lighter, newer are darker.
        - Actual observed values are plotted in a thick, clear color (black).
        - Handles missing data gracefully by skipping unavailable series.
        """
        # Prepare figure
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=False)
        wind_ax, ror_ax = axes

        # Build sorted forecast dates (oldest first)
        wind_forecasts = self.forecast_data.get("wind_forecast", {})
        ror_forecasts = self.forecast_data.get("ror_forecast", {})
        wind_dates = sorted(wind_forecasts.keys())
        ror_dates = sorted(ror_forecasts.keys())

        # Colormap across number of forecasts
        def get_colors(n):
            cmap = plt.cm.viridis
            if n <= 1:
                return [cmap(0.9)]
            # Older => lighter (low alpha), newer => darker
            return [cmap(0.2 + 0.6 * (i / (n - 1))) for i in range(n)]

        wind_colors = get_colors(len(wind_dates))
        ror_colors = get_colors(len(ror_dates))

        # Helper: x-axis as hourly timestamps for the simulation day, based on length
        day_start, day_end = self._day_window()
        def make_time_index(n_points: int):
            if n_points <= 1:
                return pd.DatetimeIndex([day_start])
            total_minutes = 24 * 60
            step_minutes = max(int(round(total_minutes / n_points)), 1)
            # Use a date_range with computed frequency in minutes
            return pd.date_range(start=day_start, periods=n_points, freq=f"{step_minutes}min", tz="UTC")

        # Plot wind forecasts (expected only)
        for i, fdate in enumerate(wind_dates):
            data = wind_forecasts.get(fdate) or {}
            y = data.get("expected")
            if y is None:
                continue
            y = np.asarray(y).astype(float)
            if y.size == 0:
                continue
            # 2D safety: take first column
            if y.ndim > 1:
                y = y[:, 0]
            x = make_time_index(len(y))
            label = f"forecast ({(self.date - fdate).days}d ago)"
            wind_ax.plot(x, y, color=wind_colors[i], linewidth=1.4, label=label)

        # Plot wind actuals
        wind_actual = np.asarray(self.real_data.get("wind_real"))
        if wind_actual.size > 0:
            if wind_actual.ndim > 1:
                wind_actual = wind_actual[:, 0]
            x_act = make_time_index(len(wind_actual))
            wind_ax.plot(x_act, wind_actual, color="black", linewidth=2.2, label="actual")
        wind_ax.set_title("Wind (MWh/h)")
        wind_ax.set_ylabel("Power")
        wind_ax.set_xlabel("Time")
        ymin, ymax = wind_ax.get_ylim()
        wind_ax.set_ylim(bottom=0, top=max(ymax, 1))
        wind_ax.legend(loc="upper left", fontsize=8, frameon=False)

        # Plot ROR forecasts (expected)
        for i, fdate in enumerate(ror_dates):
            data = ror_forecasts.get(fdate) or {}
            y = data.get("expected")
            if y is None:
                continue
            y = np.asarray(y).astype(float)
            if y.size == 0:
                continue
            if y.ndim > 1:
                y = y[:, 0]
            x = make_time_index(len(y))
            label = f"forecast ({(self.date - fdate).days}d ago)"
            ror_ax.plot(x, y, color=ror_colors[i], linewidth=1.4, label=label)

        # Plot ROR actuals
        ror_actual = np.asarray(self.real_data.get("ror_real"))
        if ror_actual.size > 0:
            if ror_actual.ndim > 1:
                ror_actual = ror_actual[:, 0]
            x_act = make_time_index(len(ror_actual))
            ror_ax.plot(x_act, ror_actual, color="black", linewidth=2.2, label="actual")
        ror_ax.set_title("Run-of-river (MWh/h)")
        ror_ax.set_ylabel("Power")
        ror_ax.set_xlabel("Time")
        ymin, ymax = ror_ax.get_ylim()
        ror_ax.set_ylim(bottom=0, top=max(ymax, 1))
        ror_ax.legend(loc="upper left", fontsize=8, frameon=False)

        fig.autofmt_xdate()
        fig.tight_layout()

        if save_path:
            try:
                fig.savefig(save_path, dpi=150)
            except Exception:
                pass
        if show:
            plt.show()
        plt.close(fig)
