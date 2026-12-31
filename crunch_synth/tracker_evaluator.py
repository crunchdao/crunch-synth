import numpy as np
import json
import os
from collections import defaultdict, deque
from datetime import datetime, timezone

from crunch_synth.prices import Asset
from crunch_synth.quarantine import Quarantine, QuarantineGroup
from crunch_synth.tracker import TrackerBase, PriceData
from crunch_synth.constants import CRPS_BOUNDS, ASSET_WEIGHTS
from crunch_synth.volatility import score_volatility, warn_volatility_failure
from crunch_synth.utils.density_pdf import density_pdf_vectorized


class TrackerEvaluator:
    """
    Evaluates a tracker by comparing its predictions to realized asset returns
    using scoring: CRPS (Continuous Ranked Probability Score).

    On the 1h horizon (BTC, ETH, SOL, XRP, HYPE), the score also includes the
    volatility CRPS term, like live scoring (see `crunch_synth.volatility`).

    This class also handles:
    - Quarantine: delaying scoring until sufficient future data is available.
    - Rolling evaluation windows for recent CRPS computation.
    - Storing timestamped scores for per-asset and global evaluation.
    """

    def __init__(self, tracker: TrackerBase, score_window_size: int = 100, score_volatility: bool = True):
        """
        Parameters
        ----------
        tracker : TrackerBase
            The tracker instance to evaluate.
        score_window_size : int, optional
            The number of most recent scores to retain for computing a
            rolling recent CRPS per asset.
        score_volatility : bool, optional
            Add the volatility CRPS term to 1h scores, as live scoring does.
            Set to False for price CRPS only (scores before version 0.15.0).
        """

        super().__init__()
        self.tracker = tracker
        self.quarantine_group = QuarantineGroup()
        # Store (timestamp, score)
        # Store per-asset: {asset → [(timestamp, score), ...]}
        self.scores = defaultdict(list)
        # Store recent scores per asset: {asset → deque([(timestamp, score)])}
        self.latest_scores = defaultdict(lambda: deque(maxlen=score_window_size))
        self.score_volatility = score_volatility
        # Volatility part of the 1h scores (already included in `scores`):
        # {asset → [(timestamp, vol_score), ...]}
        self.vol_scores = defaultdict(list)
        self._vol_failure_warned = set()

    def tick(self, data: PriceData):
        """ Feed new market data to the tracker. 
        data : PriceData
            Mapping from asset symbol to a list of (timestamp, price) pairs.
        """
        self.tracker.tick(data)

    def predict(self, asset: Asset, horizon: int, steps: list[int], ts: int | float | datetime | None = None):
        """
        Request multi-resolution predictions, place them
        in quarantine and evaluate them when realized.

        Parameters
        ----------
        ts : int, float, datetime or None
            Time of the prediction request, the origin of the forecast (see
            `enqueue_predictions`). Defaults to the timestamp of the latest price.

        Returns: list or None
            List of quarantined predictions that were scored (or None if none ready yet).
        """
        # Step 1: Generate new predictions and store them in quarantine
        # (they will be evaluated later once enough future data is available)
        self.enqueue_predictions(asset, horizon, steps, ts=ts)

        # Step 2: Check if any previously queued predictions have now
        # reached their resolvable time and can be scored
        quarantines_predictions = self.evaluate_quarantine(asset)

        return quarantines_predictions

    def enqueue_predictions(self, asset: Asset, horizon: int, steps: list[int], ts: int | float | datetime | None = None):
        """
        Generate predictions and place them in quarantine for future evaluation.

        Parameters
        ----------
        ts : int, float, datetime or None
            Time of the prediction request (unix seconds, or a datetime), the
            origin of the forecast. Live scoring uses the time the coordinator
            sends the request: each forecast increment starts and ends on the
            1-minute price closest to `ts + k * step`.

            Defaults to the timestamp of the latest price, which is right when
            replaying a price history bar by bar. In live use, the latest price
            is usually about a minute old when a request comes in: pass the
            request time (e.g. `time.time()`) to be scored as live scoring does.
        """
        predictions = self.tracker.predict_all(asset, horizon, steps)

        # Validate predictions
        self._validate_predictions(predictions, horizon, steps)

        if ts is None:
            ts, _ = self.tracker.prices.get_last_price(asset)
        elif isinstance(ts, datetime):
            if ts.tzinfo is None:
                raise ValueError("ts must be timezone-aware (e.g. datetime.now(timezone.utc))")
            ts = ts.timestamp()

        # Whole seconds, truncated like live scoring does
        self.quarantine_group.add(asset, int(ts), predictions, horizon, steps)
    
    def evaluate_quarantine(self, asset: Asset, ts: int = None):
        """
        Score all quarantined predictions that are ready at a given timestamp.

        Returns: list or None
            List of quarantined predictions that were scored (or None if none ready yet).
        """
        if ts is None:
            ts, _ = self.tracker.prices.get_last_price(asset)
        quarantines_predictions = self.quarantine_group.pop(asset, ts)

        if not quarantines_predictions:
            return

        # Compute score for quarantined predictions
        score, vol_score = self._score_quarantines_with_volatility(asset, quarantines_predictions)
        
        # Store timestamped scores
        self.scores[asset].append((ts, score))
        self.latest_scores[asset].append((ts, score))  # Maintain a rolling window of recent scores
        if vol_score is not None:
            self.vol_scores[asset].append((ts, vol_score))

        return quarantines_predictions
    
    def _score_quarantines_with_volatility(self, asset: Asset, quarantines_predictions: list):
        """
        Price CRPS of the quarantined predictions (`_score_quarantines`) plus,
        for volatility-scored 1h predictions, their volatility term.

        Returns
        -------
        (float, float | None)
            Mean total score, and the mean volatility part of it (None if no
            prediction was volatility-scored).
        """
        price_score = self._score_quarantines(asset, quarantines_predictions)
        if not self.score_volatility:
            return price_score, None

        vol_terms = []
        vol_scored = False
        for quarantine_entry in quarantines_predictions:
            try:
                result = score_volatility(asset, quarantine_entry, self.tracker.prices)
            except ValueError as error:
                if asset not in self._vol_failure_warned:
                    self._vol_failure_warned.add(asset)
                    warn_volatility_failure(asset, quarantine_entry[0], error)
                result = None

            # Price CRPS only for a prediction without a volatility score
            vol_terms.append(result["vol_score"] if result else 0.0)
            vol_scored = vol_scored or result is not None

        if not vol_scored:
            return price_score, None

        vol_score = float(np.mean(vol_terms))
        return price_score + vol_score, vol_score

    def _score_quarantines(self, asset: Asset, quarantines_predictions: list):
        """
        Compute CRPS scores for all quarantined predictions of a given asset.

        Parameters
        ----------
        asset : Asset
        quarantines_predictions : list
            Each element is a tuple: (quarantine_ts, predictions, steps)
            In most cases, only a single quarantine is resolved per asset
            at a given evaluation time.

        Returns
        -------
        float
            Mean normalized CRPS score across all quarantines.
        """

        quarantines_scores = []

        # ------------------------------------------------------------------
        # Iterate over all quarantines
        # quar_ts             : reference timestamp of the quarantine
        # quar_predictions    : dict of predictions per step (5m, 1h, 6h, ...)
        # quar_steps    : mapping {step_name -> step_seconds}
        # ------------------------------------------------------------------
        for quar_ts, quar_predictions, quar_steps in quarantines_predictions:

            total_score = 0.0

            # --------------------------------------------------------------
            # Score predictions at each temporal resolution independently
            # (e.g. 5min, 1hour, 6hour, 24hour)
            # --------------------------------------------------------------
            for step in quar_steps:

                preds = quar_predictions[step]

                # Get timestamp of the first prediction step
                ts_rolling = quar_ts - step * (len(preds) - 1)

                scores_step = []

                # Evaluate each forecasted increment for this step
                for i in range(len(preds)):

                    current_price_data  = self.tracker.prices.get_closest_price(asset, ts_rolling)
                    previous_price_data = self.tracker.prices.get_closest_price(asset, ts_rolling - step)

                    ts_rolling += step

                    if not current_price_data or not previous_price_data:
                        continue

                    ts_current, price_current = current_price_data
                    ts_prev, price_prev = previous_price_data

                    if ts_current != ts_prev:
                        # Observed price increment over this step
                        delta = (price_current - price_prev)

                        # Step-dependent scaling coefficient for CRPS bounds
                        # K adjusts the CRPS integration range to the time resolution of the forecast
                        # For the base step (and finer), no scaling is applied
                        K = np.sqrt(step / CRPS_BOUNDS["base_step"]) if step > CRPS_BOUNDS["base_step"] else 1

                        crps_value = crps_integral(
                            density_dict=preds[i],
                            x=delta,
                            t_min=-K * CRPS_BOUNDS["t"][asset],
                            t_max=K * CRPS_BOUNDS["t"][asset],
                            num_points=CRPS_BOUNDS["num_points"]
                        )
                        scores_step.append(crps_value)

                # Accumulate score across all steps of this resolution
                total_score += np.sum(scores_step)

            # Normalize by asset-specific scale (keep scores comparable across asset)
            total_score = total_score / CRPS_BOUNDS["t"][asset]
            quarantines_scores.append(total_score)

        return np.mean(quarantines_scores)

    def _validate_predictions(self, predictions, horizon, steps):
        """ Validate the structure and consistency of tracker predictions. """
        for step in steps:
            if step > horizon:
                continue
            expected_len = horizon // step
            preds = predictions.get(step)
            if preds is None:
                raise ValueError(f"Missing predictions for step {step}")
            if len(preds) != expected_len:
                raise ValueError(
                    f"Prediction length mismatch for step {step}: "
                    f"{len(preds)} != {expected_len}"
                )
    
    def recent_score_asset(self, asset: Asset):
        """
        Return the mean crps score of the most recent `score_window_size` scores.
        """
        if not self.latest_scores[asset]:
            return 0.0
        values = [s for _, s in self.latest_scores[asset]]
        return float(np.mean(values))
    
    def vol_score_asset(self, asset: Asset):
        """
        Return the mean volatility part of the scores (1h horizon only).
        It is already included in `overall_score_asset`.
        """
        if not self.vol_scores[asset]:
            return 0.0
        values = [s for _, s in self.vol_scores[asset]]
        return float(np.mean(values))

    def overall_score_asset(self, asset: Asset):
        """
        Return the mean crps score over all recorded scores.
        """
        if not self.scores[asset]:
            return 0.0
        values = [s for _, s in self.scores[asset]]
        return float(np.mean(values))

    def overall_score(self):
        """
        Return the weighted mean crps score across all assets.
        Assets are weighted according to ASSET_WEIGHTS.
        Returns None if any asset is missing from ASSET_WEIGHTS.
        """
        weighted_sum = 0.0
        total_weight = 0.0

        for asset, asset_scores in self.scores.items():
            if not asset_scores:
                continue
            if asset not in ASSET_WEIGHTS:
                return None
            w = ASSET_WEIGHTS[asset]
            asset_mean = float(np.mean([s for _, s in asset_scores]))
            weighted_sum += w * asset_mean
            total_weight += w

        if total_weight == 0.0:
            return 0.0

        return weighted_sum / total_weight

    
    def to_json(self, horizon: int, steps: list[int], interval: int, base_dir="results"):
        """Save crps scores and metadata to a JSON file."""
        tracker_name = self.tracker.__class__.__name__

        # Serialize scores
        assets_json = {}
        for asset, records in self.scores.items():
            assets_json[asset] = [
                    {"ts": ts, "score": float(score)}
                    for ts, score in records
                ]

        start_ts = min(ts for asset in self.scores for ts, _ in self.scores[asset])
        end_ts   = max(ts for asset in self.scores for ts, _ in self.scores[asset])

        data = {
            "tracker": tracker_name,
            "assets": list(self.scores.keys()),
            "period": {
                "start": start_ts,
                "end": end_ts,
            },
            "horizon": horizon,
            "steps": steps,
            "interval": interval,
            "asset_scores": assets_json,
            "score_volatility": self.score_volatility,
        }
        if any(self.vol_scores.values()):
            data["asset_vol_scores"] = {
                asset: [{"ts": ts, "vol_score": float(vol)} for ts, vol in records]
                for asset, records in self.vol_scores.items()
            }
        
        # Format directory name: "results/2025-02-05T12-00-00_to_2025-02-12T12-00-00/"
        def fmt(ts):
            return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")

        directory = os.path.join(base_dir, f"{fmt(start_ts)}_to_{fmt(end_ts)}")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"{tracker_name}_h{horizon}.json")

        with open(path, "w") as f:
            json.dump(data, f, indent=4)

        print(f"[✔] Tracker results saved to {path}")

        return directory


# NumPy 2.0 removed np.trapz → replaced by np.trapezoid
if hasattr(np, "trapezoid"):
    trapezoid = np.trapezoid
else:
    trapezoid = np.trapz
    
def crps_integral(density_dict, x, t_min=-4000, t_max=4000, num_points=CRPS_BOUNDS["num_points"]):
    """
    CRPS score (Integrated Quadratic Score) using:
    - single PDF evaluation per grid point
    - cumulative sum to get CDF

    CRPS quantifies the accuracy of probabilistic forecasts by measuring the squared distance 
    between the forecast CDF and the observed indicator function.
    """
    ts = np.linspace(t_min, t_max, num_points)
    dt = ts[1] - ts[0]

    # Vectorized PDF computation
    pdfs = density_pdf_vectorized(density_dict, ts)

    # Normalize PDF so its integral equals 1, compensating for
    # truncation (mass outside [t_min, t_max]) and discretization.
    pdf_integral = trapezoid(pdfs, ts)
    if pdf_integral > 0:
        pdfs = pdfs / pdf_integral

    # Build CDF by cumulative integration
    cdfs = np.cumsum(pdfs) * dt
    cdfs = np.clip(cdfs, 0.0, 1.0)

    # Indicator
    indicators = (ts >= x).astype(float)

    # Integrate squared error
    integrand = (cdfs - indicators)**2
    return float(trapezoid(integrand, ts))