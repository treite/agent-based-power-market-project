import numpy as np
import pandas as pd
import volue_insight_timeseries
from scripts.volue_insight.volue_insight_credentials import client_id, client_secret
import json
import os
from pathlib import Path
from datetime import datetime, timezone

class DataCache:
    def __init__(self, base_path="data/datamodule_bank"):
        self.base_path = Path(__file__).parent.parent / base_path
        self.cache_index_file = self.base_path / "cache_index.json"
        self.cache_index = self._load_cache_index()
        
        # Ensure base directory exists
        self.base_path.mkdir(parents=True, exist_ok=True)
        
        # Data type configurations
        self.data_types = {
            "wind_forecast": "pro no2 wnd ec00 mwh/h cet min15 f",
            "wind_actual": "pro no2 wnd mwh/h cet min15 a",
            "ror_forecast": "pro no2 hydro ror mwh/h cet h f",
            "ror_normal": "pro no2 hydro ror mwh/h cet h n"
        }
    
    def _load_cache_index(self):
        """Load the cache index from JSON file"""
        if self.cache_index_file.exists():
            with open(self.cache_index_file, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_cache_index(self):
        """Save the cache index to JSON file"""
        with open(self.cache_index_file, 'w') as f:
            json.dump(self.cache_index, f, indent=2)
    
    def _get_file_path(self, data_type, date):
        """Get the file path for a specific data type and date"""
        date_str = date.strftime("%Y-%m-%d")
        data_dir = self.base_path / data_type
        data_dir.mkdir(exist_ok=True)
        return data_dir / f"{date_str}.csv"
    
    def _is_cached(self, data_type, date):
        """Check if data exists in cache for given type and date"""
        date_str = date.strftime("%Y-%m-%d")
        return (data_type in self.cache_index and 
                date_str in self.cache_index[data_type])
    
    def _mark_cached(self, data_type, date):
        """Mark data as cached for given type and date"""
        date_str = date.strftime("%Y-%m-%d")
        if data_type not in self.cache_index:
            self.cache_index[data_type] = {}
        self.cache_index[data_type][date_str] = {
            "cached_at": datetime.now(timezone.utc).isoformat(),
            "file_path": str(self._get_file_path(data_type, date))
        }
        self._save_cache_index()
    
    def _validate_data(self, df, data_type):
        """
        Validate that the data contains meaningful content before caching.
        
        Args:
            df (pd.DataFrame or pd.Series): The data to validate
            data_type (str): Type of data being validated
            
        Returns:
            bool: True if data is valid, False otherwise
        """
        try:
            # Check if data is None or empty
            if df is None or (hasattr(df, 'empty') and df.empty):
                print(f"Validation failed: Data is empty for {data_type}")
                return False
            
            # Convert Series to DataFrame for uniform processing
            if isinstance(df, pd.Series):
                df = df.to_frame()
            
            # Check if all values are NaN
            if df.isna().all().all():
                print(f"Validation failed: All values are NaN for {data_type}")
                return False
            
            # Check minimum data points
            min_points = 10  # Minimum number of data points
            if len(df) < min_points:
                print(f"Validation failed: Too few data points ({len(df)} < {min_points}) for {data_type}")
                return False
            
            # Check for reasonable data values (not all zeros or all identical)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                for col in numeric_cols:
                    col_data = df[col].dropna()
                    if len(col_data) > 0:
                        # Check if all values are identical (could indicate empty/invalid data)
                        if col_data.nunique() <= 1:
                            print(f"Validation failed: All values identical in column {col} for {data_type}")
                            return False
                        
                        # Check for reasonable range (not all tiny values near zero)
                        if col_data.abs().max() < 1e-6:
                            print(f"Validation failed: All values too small in column {col} for {data_type}")
                            return False
            
            print(f"Validation passed: Data is valid for {data_type}")
            return True
            
        except Exception as e:
            print(f"Validation error for {data_type}: {e}")
            return False

    def _save_curve_data(self, curve_object, file_path, issue_date):
        """Convert curve object to DataFrame and save as CSV with validation"""
        try:
            # Ensure issue_date is in UTC for API call
            issue_date_utc = issue_date.tz_convert('UTC') if issue_date.tz is not None else issue_date.tz_localize('UTC')
            issue_date_str = issue_date_utc.strftime('%Y-%m-%dT%H:%M')
            ts = curve_object.get_instance(issue_date=issue_date_str)
            
            # Convert time series to DataFrame
            # Assuming ts has timestamps and values that can be converted to DataFrame
            if hasattr(ts, 'to_pandas'):
                df = ts.to_pandas()
            elif hasattr(ts, 'data'):
                df = pd.DataFrame(ts.data)
            else:
                # Try to convert directly
                df = pd.DataFrame(ts)
            
            # Validate data before saving
            data_type = file_path.parent.name  # Extract data type from path
            if not self._validate_data(df, data_type):
                print(f"Data validation failed for {file_path}, not caching")
                return False
            
            # Convert DataFrame index to UTC before saving
            if hasattr(df, 'index') and isinstance(df.index, pd.DatetimeIndex):
                if df.index.tz is not None:
                    df.index = df.index.tz_convert('UTC')
                else:
                    df.index = df.index.tz_localize('UTC')
            
            df.to_csv(file_path, index=True)
            return True
        except Exception as e:
            print(f"Error saving curve data to {file_path}: {e}")
            return False
    
    def _load_cached_data(self, data_type, date):
        """Load cached data from CSV file"""
        file_path = self._get_file_path(data_type, date)
        if file_path.exists():
            return pd.read_csv(file_path, index_col=0)
        return None
    
    def get_missing_dates(self, data_type, start_date, consecutive_days):
        """Determine which dates need to be fetched from API"""
        missing_dates = []
        current_date = start_date
        
        for i in range(consecutive_days):
            if not self._is_cached(data_type, current_date):
                missing_dates.append(current_date)
            current_date += pd.Timedelta(days=1)  # Use pandas Timedelta instead
        
        return missing_dates
    
    def fetch_and_cache_data(self, data_type, dates_to_fetch):
        """Fetch data from API and cache it"""
        if not dates_to_fetch:
            return {}
        
        # Create session once for all requests
        session = volue_insight_timeseries.Session(client_id=client_id, client_secret=client_secret)
        curve_name = self.data_types.get(data_type)
        
        if not curve_name:
            raise ValueError(f"Unknown data type: {data_type}")
        
        fetched_data = {}
        
        # Check if this is a data type that supports range retrieval
        if data_type in ["wind_actual", "ror_normal"]:
            # For wind_actual and ror_normal, fetch all missing dates in one call
            try:
                print(f"Fetching {data_type} for date range: {dates_to_fetch[0].strftime('%Y-%m-%d')} to {dates_to_fetch[-1].strftime('%Y-%m-%d')}")
                
                # Calculate the full date range and ensure UTC
                start_date = min(dates_to_fetch)
                end_date = max(dates_to_fetch) + pd.Timedelta(days=1)  # Include the end date
                
                # Ensure dates are in UTC for API call
                start_date_utc = start_date.tz_convert('UTC') if start_date.tz is not None else start_date.tz_localize('UTC')
                end_date_utc = end_date.tz_convert('UTC') if end_date.tz is not None else end_date.tz_localize('UTC')
                
                # Format dates for API call (Z suffix indicates UTC)
                data_from = start_date_utc.strftime('%Y-%m-%dT00:00Z')
                data_to = end_date_utc.strftime('%Y-%m-%dT00:00Z')
                
                # Fetch curve object and get data for the entire range
                curve = session.get_curve(name=curve_name)
                range_data = curve.get_data(data_from=data_from, data_to=data_to)
                
                # Convert range data to DataFrame/Series if needed
                if hasattr(range_data, 'to_pandas'):
                    data = range_data.to_pandas()
                elif hasattr(range_data, 'data'):
                    data = pd.DataFrame(range_data.data)
                else:
                    # Try to convert directly - could be Series or DataFrame
                    if isinstance(range_data, (pd.Series, pd.DataFrame)):
                        data = range_data
                    else:
                        data = pd.DataFrame(range_data)
                
                # Ensure index is datetime and convert to UTC
                if not isinstance(data.index, pd.DatetimeIndex):
                    data.index = pd.to_datetime(data.index)
                
                # Convert data to UTC if it has timezone info
                if data.index.tz is not None:
                    data.index = data.index.tz_convert('UTC')
                else:
                    # If no timezone info, assume it's already in UTC
                    data.index = data.index.tz_localize('UTC')
                
                # Split the data by individual dates and cache each day separately
                for date in dates_to_fetch:
                    try:
                        # Ensure our date ranges are in UTC
                        day_start = date.tz_convert('UTC') if date.tz is not None else date.tz_localize('UTC')
                        day_end = day_start + pd.Timedelta(days=1)
                        
                        day_data = data[(data.index >= day_start) & (data.index < day_end)]
                        
                        if not day_data.empty:
                            # Validate data before caching
                            if self._validate_data(day_data, data_type):
                                # Save individual day to cache (data is now in UTC)
                                file_path = self._get_file_path(data_type, date)
                                day_data.to_csv(file_path, index=True)
                                self._mark_cached(data_type, date)
                                
                                # Extract values for return - handle both Series and DataFrame
                                if isinstance(day_data, pd.Series):
                                    values = day_data.values
                                elif isinstance(day_data, pd.DataFrame):
                                    if len(day_data.columns) > 0:
                                        values = day_data.iloc[:, 0].values
                                    else:
                                        values = day_data.values.flatten()
                                else:
                                    values = day_data.values.flatten()
                                
                                # Handle different data frequencies based on data type
                                if data_type in ["ror_forecast", "ror_normal"]:
                                    # ROR data is hourly (24 values), need to upsample to 15-minute intervals (96 values)
                                    if len(values) == 24:
                                        # Create 15-minute upsampled values by repeating each hourly value 4 times
                                        values = np.repeat(values, 4)
                                    elif len(values) > 24:
                                        # If we have more than 24 values, crop to 24 first, then upsample
                                        values = values[:24]
                                        values = np.repeat(values, 4)
                                    elif len(values) < 24:
                                        # Pad with the last value if we have fewer than 24 hourly values
                                        values = np.pad(values, (0, 24 - len(values)), mode='edge')
                                        values = np.repeat(values, 4)
                                    
                                    # Ensure we have exactly 96 values after upsampling
                                    if len(values) > 96:
                                        values = values[:96]
                                    elif len(values) < 96:
                                        values = np.pad(values, (0, 96 - len(values)), mode='edge')
                                else:
                                    # Wind data is 15-minute intervals (should be 96 values)
                                    if len(values) > 96:
                                        values = values[:96]  # Crop to 96 values
                                    elif len(values) < 96:
                                        # Pad with the last value if we have fewer than 96 values
                                        values = np.pad(values, (0, 96 - len(values)), mode='edge')
                                
                                fetched_data[date] = values
                                print(f"Successfully cached {data_type} for {date.strftime('%Y-%m-%d')}")
                            else:
                                print(f"Data validation failed for {data_type} on {date.strftime('%Y-%m-%d')}, not caching")
                        else:
                            print(f"No data found for {data_type} on {date.strftime('%Y-%m-%d')}")
                            
                    except Exception as e:
                        print(f"Error processing {data_type} for {date.strftime('%Y-%m-%d')}: {e}")
                        
            except Exception as e:
                print(f"Error fetching {data_type} range data: {e}")
                # Fall back to individual date fetching
                return self._fetch_individual_dates(session, data_type, dates_to_fetch)
        
        else:
            # For wind_forecast and ror_forecast, use the original method with get_instance
            return self._fetch_individual_dates(session, data_type, dates_to_fetch)
        
        return fetched_data
    
    def _fetch_individual_dates(self, session, data_type, dates_to_fetch):
        """Fallback method for fetching individual dates using get_instance"""
        curve_name = self.data_types.get(data_type)
        fetched_data = {}
        
        for date in dates_to_fetch:
            try:
                print(f"Fetching {data_type} for {date.strftime('%Y-%m-%d')}...")
                
                # Fetch curve object for this specific date
                curve = session.get_curve(name=curve_name)
                
                # Save to cache using the date as issue_date
                file_path = self._get_file_path(data_type, date)
                if self._save_curve_data(curve, file_path, date):
                    self._mark_cached(data_type, date)
                    # Store the actual time series data instead of curve object
                    date_utc = date.tz_convert('UTC') if date.tz is not None else date.tz_localize('UTC')
                    issue_date_str = date_utc.strftime('%Y-%m-%dT%H:%M')
                    ts = curve.get_instance(issue_date=issue_date_str)
                    
                    # Convert time series to values array for processing
                    if hasattr(ts, 'to_pandas'):
                        ts_data = ts.to_pandas()
                    elif hasattr(ts, 'data'):
                        ts_data = pd.DataFrame(ts.data)
                    elif hasattr(ts, 'values'):
                        ts_data = ts.values
                    else:
                        ts_data = np.array(ts)
                    
                    # Extract values
                    if hasattr(ts_data, 'values'):
                        if hasattr(ts_data, 'iloc') and len(ts_data.shape) > 1:
                            values = ts_data.iloc[:, 0].values if ts_data.shape[1] > 0 else ts_data.values.flatten()
                        else:
                            values = ts_data.values if hasattr(ts_data, 'values') else ts_data
                    else:
                        values = ts_data
                    
                    # Ensure it's a numpy array
                    values = np.array(values)
                    
                    # Handle different data frequencies based on data type
                    if data_type in ["ror_forecast", "ror_normal"]:
                        # ROR data is hourly (24 values), need to upsample to 15-minute intervals (96 values)
                        if len(values) == 24:
                            # Create 15-minute upsampled values by repeating each hourly value 4 times
                            values = np.repeat(values, 4)
                        elif len(values) > 24:
                            # If we have more than 24 values, crop to 24 first, then upsample
                            values = values[:24]
                            values = np.repeat(values, 4)
                        elif len(values) < 24:
                            # Pad with the last value if we have fewer than 24 hourly values
                            values = np.pad(values, (0, 24 - len(values)), mode='edge')
                            values = np.repeat(values, 4)
                        
                        # Ensure we have exactly 96 values after upsampling
                        if len(values) > 96:
                            values = values[:96]
                        elif len(values) < 96:
                            values = np.pad(values, (0, 96 - len(values)), mode='edge')
                    else:
                        # Wind data is 15-minute intervals (should be 96 values)
                        if len(values) > 96:
                            values = values[:96]  # Crop to 96 values
                        elif len(values) < 96:
                            # Pad with the last value if we have fewer than 96 values
                            values = np.pad(values, (0, 96 - len(values)), mode='edge')
                    
                    fetched_data[date] = values
                    print(f"Successfully cached {data_type} for {date.strftime('%Y-%m-%d')}")
                else:
                    print(f"Failed to cache {data_type} for {date.strftime('%Y-%m-%d')}")
                    
            except Exception as e:
                print(f"Error fetching {data_type} for {date.strftime('%Y-%m-%d')}: {e}")
        
        return fetched_data

def get_data(date: pd.Timestamp, data_type: str, duration: int = 1):
    """
    Enhanced get_data function with caching and upsampling
    
    Returns data with consistent 96-value arrays (15-minute intervals):
    - Wind data: Native 15-minute resolution (96 values)
    - ROR data: Hourly resolution (24 values) upsampled to 96 values
    """
    cache = DataCache()
    
    # Use pandas Timestamp directly - no conversion needed
    start_date = date
    
    # Check what data is missing
    missing_dates = cache.get_missing_dates(data_type, start_date, duration)
    
    # Fetch missing data
    if missing_dates:
        print(f"Need to fetch {len(missing_dates)} days of {data_type} data")
        cache.fetch_and_cache_data(data_type, missing_dates)
    else:
        print(f"All {data_type} data for requested period is already cached")
    
    # Return all requested data (both cached and newly fetched)
    all_data = {}
    current_date = start_date
    
    for i in range(duration):
        if i == 42:
            pass
        cached_data = cache._load_cached_data(data_type, current_date)
        if cached_data is not None:
            # Extract only the data for the specific day and convert to numpy array
            # Filter data to only include the specific day (24 hours = 96 15-minute intervals)
            day_start = current_date
            day_end = current_date + pd.Timedelta(days=1)
            
            # Convert cached data index to UTC for consistency
            if not isinstance(cached_data.index, pd.DatetimeIndex):
                cached_data.index = pd.to_datetime(cached_data.index)
            
            if cached_data.index.tz is not None:
                cached_data.index = cached_data.index.tz_convert('UTC')
            else:
                # Assume UTC if no timezone info
                cached_data.index = cached_data.index.tz_localize('UTC')
            
            # Ensure our comparison timestamps are in UTC
            day_start = current_date.tz_convert('UTC') if current_date.tz is not None else current_date.tz_localize('UTC')
            day_end = day_start + pd.Timedelta(days=1)
            
            # Filter data for the specific day
            day_data = cached_data[
                (cached_data.index >= day_start) & 
                (cached_data.index < day_end)
            ]
            
            # Convert to numpy array (take the first column if multiple columns exist)
            if len(day_data.columns) > 0:
                values = day_data.iloc[:, 0].values  # Take first column
            else:
                values = day_data.values.flatten()
            
            # Handle different data frequencies based on data type
            if data_type in ["ror_forecast", "ror_normal"]:
                # ROR data is hourly (24 values), need to upsample to 15-minute intervals (96 values)
                if len(values) == 24:
                    # Create 15-minute upsampled values by repeating each hourly value 4 times
                    values = np.repeat(values, 4)
                elif len(values) > 24:
                    # If we have more than 24 values, crop to 24 first, then upsample
                    values = values[:24]
                    values = np.repeat(values, 4)
                elif len(values) < 24:
                    # Pad with the last value if we have fewer than 24 hourly values
                    values = np.pad(values, (0, 24 - len(values)), mode='edge')
                    values = np.repeat(values, 4)
                
                # Ensure we have exactly 96 values after upsampling
                if len(values) > 96:
                    values = values[:96]
                elif len(values) < 96:
                    values = np.pad(values, (0, 96 - len(values)), mode='edge')
            else:
                # Wind data is 15-minute intervals (should be 96 values)
                if len(values) > 96:
                    values = values[:96]  # Crop to 96 values
                elif len(values) < 96:
                    # Pad with the last value if we have fewer than 96 values
                    values = np.pad(values, (0, 96 - len(values)), mode='edge')
            
            all_data[current_date] = values
        current_date += pd.Timedelta(days=1)  # Use pandas Timedelta instead
    
    return all_data