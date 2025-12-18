from scripts.volue_insight.volue_insight_credentials import client_id, client_secret
import volue_insight_timeseries
import pandas as pd
from pathlib import Path


def _cache_dir() -> Path:
    """Return path to a writable cache directory under data/cache/volue."""
    base = Path(__file__).resolve().parents[1] / "data" / "cache" / "volue"
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_wind_forecast(forecast_date, force_refresh: bool = False, verbose: bool = False, session=None):
    date_utc = forecast_date.tz_convert('UTC') if getattr(forecast_date, 'tz', None) is not None else forecast_date.tz_localize('UTC')
    issue_date_str = date_utc.strftime('%Y-%m-%dT%H:%M')

    # Build cache file path
    safe_issue = issue_date_str.replace(':', '-')
    cache_path = _cache_dir() / f"wind_ensemble_{safe_issue}.pkl"

    # Load from cache if available
    if cache_path.exists() and not force_refresh:
        try:
            if verbose:
                print(f"[get_wind_forecast] Using cached file: {cache_path}")
            return pd.read_pickle(cache_path)
        except Exception:
            # Fall back to refetch if cache is corrupted
            pass

    # Create session if not provided
    if session is None:
        session = volue_insight_timeseries.Session(client_id=client_id, client_secret=client_secret)
    
    # Fetch from Volue Insight API
    print(f"[get_wind_forecast] Fetching wind forecast from API for {issue_date_str}")
    if verbose:
        print(f"[get_wind_forecast] Fetching from API (curve='pro no2 wnd ec00ens mwh/h cet min15 f', issue={issue_date_str}) -> caching to {cache_path}")
    curve_name = "pro no2 wnd ec00ens mwh/h cet min15 f"
    curve = session.get_curve(name=curve_name)
    tags = curve.get_tags()

    ensemble = pd.DataFrame()
    for tag in tags:
        data = curve.get_instance(issue_date=issue_date_str, tag=tag)
        ensemble = pd.concat([ensemble, data.to_pandas()], axis=1)
    ensemble.columns = tags

    # Save to cache for future runs
    try:
        ensemble.to_pickle(cache_path)
    except Exception:
        # Non-fatal if caching fails
        pass

    return ensemble

def get_ror_forecast(forecast_date, verbose: bool = False, session=None):
    # Since we don't have access to ror forecast ensembles from volue yet, and generally
    # speaking forecast of ror is probably not going to be very interesting,
    # we just use the ror from yesterday as the forecast.

    # Build the issue date string
    date_utc = forecast_date.tz_convert('UTC') if getattr(forecast_date, 'tz', None) is not None else forecast_date.tz_localize('UTC')
    issue_date_str = date_utc.strftime('%Y-%m-%dT%H:%M')

    # Build cache file path
    safe_issue = issue_date_str.replace(':', '-')
    cache_path = _cache_dir() / f"ror_forecast_{safe_issue}.pkl"

    # Load from cache if available (though this is just yesterday's ror, so maybe not needed)
    if cache_path.exists():
        try:
            if verbose:
                print(f"[get_ror_forecast] Using cached file: {cache_path}")
            return pd.read_pickle(cache_path)
        except Exception:
            pass

    # Create session if not provided
    if session is None:
        session = volue_insight_timeseries.Session(client_id=client_id, client_secret=client_secret)
    
    # Fetch yesterday's ror data as forecast
    print(f"[get_ror_forecast] Fetching ROR forecast from API for {issue_date_str}")
    if verbose:
        print(f"[get_ror_forecast] Fetching yesterday's ror as forecast -> caching to {cache_path}")
    curve_name = "pro no2 hydro ror mwh/h cet h f"
    curve = session.get_curve(name=curve_name)
    ts = None
    ror_forecast = None
    try:
        ts = curve.get_instance(issue_date=issue_date_str)
        if ts is not None:
            ror_forecast = ts.to_pandas()
    except Exception as e:
        if verbose:
            print(f"[get_ror_forecast] Primary fetch failed for {issue_date_str}: {e}")

    # If missing or None, fallback to copying the previous day's instance
    if ror_forecast is None or (hasattr(ror_forecast, 'empty') and ror_forecast.empty):
        prev_issue = (date_utc - pd.Timedelta(days=1)).strftime('%Y-%m-%dT%H:%M')
        print(f"[get_ror_forecast] Missing data for {issue_date_str}, falling back to previous issue {prev_issue}")
        try:
            ts_prev = curve.get_instance(issue_date=prev_issue)
            if ts_prev is not None:
                ror_forecast = ts_prev.to_pandas()
        except Exception as e:
            if verbose:
                print(f"[get_ror_forecast] Fallback fetch failed for {prev_issue}: {e}")
            # As a last resort, return empty DataFrame with time index equal to the intended horizon if available
            ror_forecast = pd.DataFrame()

    try:
        ror_forecast.to_pickle(cache_path)
    except Exception:
        pass
    return ror_forecast


# ---- Real data fetchers with caching ----
def _get_real_wind_data(forecast_date, force_refresh: bool = False, verbose: bool = False, session=None):
    date_utc = forecast_date.tz_convert('UTC') if getattr(forecast_date, 'tz', None) is not None else forecast_date.tz_localize('UTC')
    issue_date_str = date_utc.strftime('%Y-%m-%dT%H:%M')

    safe_issue = issue_date_str.replace(':', '-')
    cache_path = _cache_dir() / f"wind_real_{safe_issue}.pkl"

    if cache_path.exists() and not force_refresh:
        try:
            if verbose:
                print(f"[get_wind_real] Using cached file: {cache_path}")
            return pd.read_pickle(cache_path), session
        except Exception:
            pass

    # Create session if not provided
    if session is None:
        session = volue_insight_timeseries.Session(client_id=client_id, client_secret=client_secret)
    curve_name = "pro no2 wnd mwh/h cet min15 a"
    start_date = forecast_date
    end_date = start_date + pd.Timedelta(days=1)
    start_date_utc = start_date.tz_convert('UTC') if start_date.tz is not None else start_date.tz_localize('UTC')
    end_date_utc = end_date.tz_convert('UTC') if end_date.tz is not None else end_date.tz_localize('UTC')
    data_from = start_date_utc.strftime('%Y-%m-%dT00:00Z')
    data_to = end_date_utc.strftime('%Y-%m-%dT00:00Z')
    
    print(f"[get_wind_real] Fetching real wind data from API for {data_from}")
    if verbose:
        print(f"[get_wind_real] Fetching from API (curve='pro no2 wnd mwh/h cet min15 a', range={data_from} -> {data_to}) -> caching to {cache_path}")
    curve = session.get_curve(name=curve_name)
    ts = curve.get_data(data_from=data_from, data_to=data_to)
    wind_real = ts.to_pandas()

    try:
        wind_real.to_pickle(cache_path)
    except Exception:
        pass
    return wind_real, session

def _get_real_ror_data(forecast_date, force_refresh: bool = False, verbose: bool = False, session=None):
    date_utc = forecast_date.tz_convert('UTC') if getattr(forecast_date, 'tz', None) is not None else forecast_date.tz_localize('UTC')
    issue_date_str = date_utc.strftime('%Y-%m-%dT%H:%M')

    safe_issue = issue_date_str.replace(':', '-')
    cache_path = _cache_dir() / f"ror_real_{safe_issue}.pkl"

    if cache_path.exists() and not force_refresh:
        try:
            if verbose:
                print(f"[get_ror_real] Using cached file: {cache_path}")
            return pd.read_pickle(cache_path), session
        except Exception:
            pass

    # Create session if not provided
    if session is None:
        session = volue_insight_timeseries.Session(client_id=client_id, client_secret=client_secret)
    curve_name = "pro no2 hydro ror mwh/h cet h n"
    start_date = forecast_date
    end_date = start_date + pd.Timedelta(days=1)
    start_date_utc = start_date.tz_convert('UTC') if start_date.tz is not None else start_date.tz_localize('UTC')
    end_date_utc = end_date.tz_convert('UTC') if end_date.tz is not None else end_date.tz_localize('UTC')
    data_from = start_date_utc.strftime('%Y-%m-%dT00:00Z')
    data_to = end_date_utc.strftime('%Y-%m-%dT00:00Z')
    
    print(f"[get_ror_real] Fetching real ROR data from API for {data_from}")
    if verbose:
        print(f"[get_ror_real] Fetching from API (curve='pro no2 hydro ror mwh/h cet h n', range={data_from} -> {data_to}) -> caching to {cache_path}")

    curve = session.get_curve(name=curve_name)
    ts = curve.get_data(data_from=data_from, data_to=data_to)
    ror_real = ts.to_pandas()

    try:
        ror_real.to_pickle(cache_path)
    except Exception:
        pass
    return ror_real, session







def get_wind_real(forecast_date, force_refresh: bool = False, curve_name: str = "pro no2 wnd ec00 mwh/h cet min15 r", verbose: bool = False, session=None):
    """Public wrapper for fetching measured wind production with local pickle cache.

    Returns a pandas DataFrame (or Series) with a DatetimeIndex in the provider's timezone.
    Use this in higher layers (e.g., MarketState) and perform any clipping there.
    """
    return_value, session = _get_real_wind_data(forecast_date, force_refresh=force_refresh, verbose=verbose, session=session)
    if return_value is None:
        pass
    return return_value, session

def get_ror_real(forecast_date, force_refresh: bool = False, curve_name: str = "pro no2 hydro ror mwh/h cet h r", verbose: bool = False, session=None):
    """Public wrapper for fetching measured ROR production with local pickle cache.

    Returns a pandas Series/DataFrame. Higher layers can clip to desired windows.
    """
    return _get_real_ror_data(forecast_date, force_refresh=force_refresh, verbose=verbose, session=session)