from __future__ import annotations
from pathlib import Path
import os, tempfile, re, json
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import pickle

def _norm_date(date_like) -> str:
    """Return YYYY-MM-DD (accepts str, datetime, pandas.Timestamp)."""
    ts = pd.to_datetime(date_like).tz_convert("UTC") if pd.to_datetime(date_like).tzinfo else pd.to_datetime(date_like).tz_localize("UTC")
    return ts.strftime("%Y-%m-%d")

class ForecastStore:
    """
        Pickle-backed 'data bank' for wind and ror forecasts.

        Layout (wide, variable horizon length):
            data_bank/
                wind_forecast/YYYY-MM-DD.pkl   # rows: member_id=-1 (mean), 1..N (ensembles); cols: h0..hK
                ror_forecast/YYYY-MM-DD.pkl    # one row (mean only); cols: h0..hK
        K (the number of horizons) is inferred from the input and can span multiple days (e.g., 1446).
    """

    def __init__(self, root="data_bank"):
        self.root = Path(__file__).parent.parent / "data" / root
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "wind_forecast").mkdir(parents=True, exist_ok=True)
        (self.root / "ror_forecast").mkdir(parents=True, exist_ok=True)

    # ---------------- paths ----------------
    def _wind_path(self, date_str: str) -> Path:
        return self.root / "wind_forecast" / f"{date_str}.pkl"

    def _ror_path(self, date_str: str) -> Path:
        return self.root / "ror_forecast" / f"{date_str}.pkl"

    def _wind_meta_path(self, date_str: str) -> Path:
        return self.root / "wind_forecast" / f"{date_str}.meta.json"

    def _ror_meta_path(self, date_str: str) -> Path:
        return self.root / "ror_forecast" / f"{date_str}.meta.json"

    # ---------------- existence ----------------
    def have_wind(self, date) -> bool:
        return self._wind_path(_norm_date(date)).exists()

    def have_ror(self, date) -> bool:
        return self._ror_path(_norm_date(date)).exists()

    # ---------------- atomic write ----------------
    def _atomic_write_pickle(self, obj, path: Path):
        """Atomically write a pickle file containing `obj` to `path`."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(delete=False, dir=str(path.parent), suffix=".tmp") as tmp:
            tmp_path = Path(tmp.name)
            try:
                # Use highest protocol available
                with open(tmp_path, "wb") as f:
                    pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception:
                # remove tmp if write failed
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass
                raise
        os.replace(tmp_path, path)

    # ---------------- metadata helpers ----------------
    @staticmethod
    def _to_utc(ts: pd.Timestamp) -> pd.Timestamp:
        if ts.tzinfo is None:
            return ts.tz_localize("UTC")
        return ts.tz_convert("UTC")

    def _time_meta_from_index(self, idx) -> dict | None:
        """Attempt to extract UTC start, frequency, and length from an index-like.

        Accepts DatetimeIndex, generic pandas Index, Series/DataFrame (uses .index),
        or any array-like that can be converted with pd.to_datetime.
        Returns None if conversion fails or index is empty.
        """
        if idx is None:
            return None
        # If a Series/DataFrame was provided, use its index
        if hasattr(idx, "index") and not isinstance(idx, pd.Index):
            try:
                idx = idx.index  # type: ignore[attr-defined]
            except Exception:
                return None
        # Ensure a pandas Index
        if not isinstance(idx, pd.Index):
            try:
                idx = pd.Index(idx)
            except Exception:
                return None
        if len(idx) == 0:
            return None
        # Coerce to datetimes in UTC; invalids become NaT
        try:
            idx_dt = pd.to_datetime(idx, utc=True, errors="coerce")
        except Exception:
            return None
        # Drop NaT values if any
        if getattr(idx_dt, "isna", None) is not None:
            valid_mask = ~idx_dt.isna()
            if not valid_mask.any():
                return None
            idx_dt = idx_dt[valid_mask]
        # Ensure type is DatetimeIndex
        try:
            idx_utc = pd.DatetimeIndex(idx_dt).tz_convert("UTC")
        except Exception:
            return None
        if len(idx_utc) == 0:
            return None
        start = idx_utc[0]
        freq_seconds = None
        if len(idx_utc) >= 2:
            # Use first adjacent difference as step; if irregular, this is best-effort
            delta = (idx_utc[1] - idx_utc[0]).to_pytimedelta()
            try:
                freq_seconds = int(delta.total_seconds())
            except Exception:
                freq_seconds = None
        return {
            "start": start.isoformat(),
            "freq_seconds": freq_seconds,
            "length": int(len(idx_utc)),
            "tz": "UTC",
        }

    def _write_json(self, path: Path, data: dict) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception:
            # Non-fatal if metadata write fails
            pass

    def _read_json(self, path: Path) -> dict | None:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    # ---------------- VOLUE adapters ----------------
    @staticmethod
    def _split_wind_volue(df: pd.DataFrame) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        """
        Input df columns: 'Avg' and member columns like '01'..'51' (or ints 1..51).
        Rows: time steps (expect 96), index can be anything.
        Output: mean array shape (H,), ensembles dict member_id -> array(H,), where H may be > 96
        """
        if "Avg" not in df.columns:
            raise ValueError("Wind DataFrame must contain column 'Avg' for the expected/mean series.")

        # normalize ensemble column names -> integers (1..N)
        ens_cols = []
        for c in df.columns:
            if c == "Avg":
                continue
            # accept '01', '1', 1, '50', '51', etc.
            if isinstance(c, (int, np.integer)) or re.fullmatch(r"\d{1,3}", str(c)):
                ens_cols.append(int(c))
        ens_cols = sorted(ens_cols)

        mean = df["Avg"].to_numpy(dtype="float64")

        ensembles: Dict[int, np.ndarray] = {m: df[str(m).zfill(2) if str(m).zfill(2) in df.columns else m].to_numpy(dtype="float64")
                                            for m in ens_cols}
        return mean, ensembles

    @staticmethod
    def _split_ror_volue(series: pd.Series) -> np.ndarray:
        """ROR input: accept a pandas Series or DataFrame and return a numpy array of values.

        If a DataFrame is provided, attempt to use a column named 'avg' (case-insensitive)
        or the first column.
        """
        if isinstance(series, pd.DataFrame):
            cols = [c for c in series.columns if str(c).lower() == "avg"]
            if cols:
                s = series[cols[0]]
            else:
                # fallback to first column
                s = series.iloc[:, 0]
        elif isinstance(series, pd.Series):
            s = series
        else:
            # try to coerce
            try:
                s = pd.Series(series)
            except Exception:
                raise TypeError("Expected a pandas Series or DataFrame (or array-like) as input.")
        arr = s.to_numpy(dtype="float64")
        return arr

    # ---------------- schema helpers ----------------
    # We store the original Volue DataFrame/Series as a pickle. Wide-format conversion is no
    # longer performed here; loading functions will use the split helpers to extract arrays.

    # ---------------- save and load ----------------
    def save_wind_forecast(self, date, wind_df: pd.DataFrame):
        """Accepts Volue-format DataFrame and saves as a pickle file."""
        date_str = _norm_date(date)
        # Save the original Volue DataFrame directly; that preserves index and column names.
        self._atomic_write_pickle(wind_df, self._wind_path(date_str))
        # Write time metadata based on the DataFrame index (UTC)
        meta = self._time_meta_from_index(wind_df.index)
        if meta:
            self._write_json(self._wind_meta_path(date_str), meta)

    def save_ror_forecast(self, date, ror_df: pd.DataFrame):
        date_str = _norm_date(date)
        # Save the original ROR object (Series or DataFrame)
        self._atomic_write_pickle(ror_df, self._ror_path(date_str))
        # Attempt to persist time metadata
        idx = ror_df.index if hasattr(ror_df, "index") else None
        meta = self._time_meta_from_index(idx) if idx is not None else None
        if meta:
            self._write_json(self._ror_meta_path(date_str), meta)

    def load_wind_expected(self, date) -> np.ndarray:
        """Return mean array (H,) from saved wind pickle."""
        date_str = _norm_date(date)
        path = self._wind_path(date_str)
        if not path.exists():
            raise FileNotFoundError(path)
        # read pickled original Volue DataFrame and extract mean series
        obj = pd.read_pickle(path)
        if not isinstance(obj, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame for wind forecast storage.")
        mean, ensembles = self._split_wind_volue(obj)
        return mean

    def load_wind_ensembles(self, date_like) -> List[np.ndarray]:
        """Return list of arrays (96,) ordered by member_id ascending (0..N-1 or 1..N)."""
        date_str = _norm_date(date_like)
        path = self._wind_path(date_str)
        if not path.exists():
            raise FileNotFoundError(path)
        obj = pd.read_pickle(path)
        if not isinstance(obj, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame for wind forecast storage.")
        mean, ensembles = self._split_wind_volue(obj)
        # ensembles is a dict member_id -> array
        return [ensembles[m].copy() for m in sorted(ensembles)]

    def load_ror_expected(self, date_like) -> np.ndarray:
        """Return mean array (H,) from saved ror pickle."""
        date_str = _norm_date(date_like)
        path = self._ror_path(date_str)
        if not path.exists():
            raise FileNotFoundError(path)
        obj = pd.read_pickle(path)
        # obj may be a Series or DataFrame; _split_ror_volue will coerce appropriately
        vals = self._split_ror_volue(obj)
        return vals

    # ---------------- metadata load ----------------
    def load_wind_meta(self, date_like) -> dict | None:
        date_str = _norm_date(date_like)
        return self._read_json(self._wind_meta_path(date_str))

    def load_ror_meta(self, date_like) -> dict | None:
        date_str = _norm_date(date_like)
        return self._read_json(self._ror_meta_path(date_str))
