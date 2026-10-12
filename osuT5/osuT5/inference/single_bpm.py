"""Robust constant-tempo estimation from audio-model beat predictions."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SingleBpmFit:
    ms_per_beat: float
    offset: float
    marker_count: int
    median_error: float
    p95_error: float


def fit_single_bpm(beat_times, measure_times=(), leniency=20) -> SingleBpmFit:
    """Fit one global grid, tolerating duplicates, missing beats and isolated extras.

    Inputs are milliseconds. Timing-point tokens are deliberately not counted as
    beats: unlike BEAT/MEASURE tokens they need not represent a beat boundary.
    No audio-independent default BPM is substituted for insufficient evidence.
    """
    times = np.unique(np.asarray(beat_times, dtype=float))
    times = times[np.isfinite(times)]
    if len(times) < 3:
        raise ValueError("Single BPM needs at least three valid beat markers from the audio.")
    intervals = np.diff(times)
    # Find the strongest local interval cluster rather than averaging missing
    # beats (2x/3x intervals) into the initial tempo. Bins are logarithmic so
    # their relative tolerance does not depend on the song's tempo.
    valid = intervals[(intervals >= 60000 / 1000) & (intervals <= 60000 / 10)]
    if not len(valid):
        raise ValueError("Cannot estimate a valid single BPM from the audio beat markers.")
    bins = np.floor(np.log(valid) / np.log(1.05)).astype(int)
    unique = np.unique(bins)
    center = max(unique, key=lambda b: np.count_nonzero(np.abs(bins - b) <= 1))
    initial = float(np.median(valid[np.abs(bins - center) <= 1]))

    # Assign integer beat indices. Short isolated predictions do not advance the
    # grid; long gaps may advance multiple beats instead of slowing the BPM.
    kept = [float(times[0])]
    indices = [0]
    for position, time in enumerate(times[1:], start=1):
        gap = time - kept[-1]
        steps = int(round(gap / initial))
        if steps < 1:
            continue
        # An off-grid extra in the latter half of a beat must not consume the
        # next real beat and shift all subsequent beat indices by one.
        mismatch = abs(gap - steps * initial)
        if mismatch > initial * 0.2 and position + 1 < len(times):
            next_gap = times[position + 1] - kept[-1]
            next_steps = round(next_gap / initial)
            if next_steps >= 1 and abs(next_gap - next_steps * initial) < mismatch * 0.5:
                continue
        kept.append(float(time))
        indices.append(indices[-1] + steps)
    if len(kept) < 3:
        raise ValueError("Too few reliable beat markers to fit a single BPM.")

    y = np.asarray(kept)
    x = np.asarray(indices, dtype=float)
    # Centering avoids loss of precision on long songs and negative offsets.
    origin = float(x.mean())
    design = np.column_stack((np.ones(len(x)), x - origin))
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    for _ in range(30):
        residuals = y - design @ coefficients
        scale = max(1.0, 1.4826 * float(np.median(np.abs(residuals - np.median(residuals)))))
        weights = np.minimum(1.0, 1.5 * scale / np.maximum(np.abs(residuals), 1e-9))
        root = np.sqrt(weights)
        updated = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)[0]
        if np.max(np.abs(updated - coefficients)) < 1e-7:
            coefficients = updated
            break
        coefficients = updated
    mpb = float(coefficients[1])
    if not np.isfinite(mpb) or not 60 <= mpb <= 6000:
        raise ValueError("Audio markers produced an invalid single BPM (expected 10–1000 BPM).")
    intercept = float(coefficients[0] - origin * mpb)

    # Human-friendly rounding is allowed only when the full-song grid remains
    # within tolerance and its 95th-percentile error increases by at most 1 ms.
    base_error = float(np.percentile(np.abs(y - (intercept + x * mpb)), 95))
    bpm = 60000 / mpb
    for decimals in range(4):
        rounded = round(bpm, decimals)
        if rounded <= 0:
            continue
        candidate = 60000 / rounded
        candidate_offset = float(np.median(y - x * candidate))
        error = float(np.percentile(np.abs(y - (candidate_offset + x * candidate)), 95))
        if error <= max(1.0, leniency) and error <= base_error + 1.0:
            mpb, intercept = candidate, candidate_offset
            break

    # Anchor the single redline at a predicted measure when one exists, without
    # changing the fitted beat phase. Earlier notes still use this same grid.
    measures = np.asarray(measure_times, dtype=float)
    measures = measures[np.isfinite(measures)]
    anchor = float(measures.min()) if len(measures) else float(y[0])
    offset = intercept + round((anchor - intercept) / mpb) * mpb
    errors = np.abs(y - (intercept + x * mpb))
    return SingleBpmFit(mpb, offset, len(y), float(np.median(errors)), float(np.percentile(errors, 95)))
