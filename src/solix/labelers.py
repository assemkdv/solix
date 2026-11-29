import math
import numbers
from collections.abc import Mapping
from typing import Protocol

from .goes_class import FluxConverter

_flux_converter = FluxConverter()


class LabelAssigner(Protocol):
    """Turns a reducer's output into a label. Any object with an `assign` method works."""

    def assign(self, reduced_value):
        ...


class BinaryThresholdLabeler:
    """
    Returns 1 if a reduced flux value meets or exceeds a GOES class
    threshold, else 0.

    threshold is a letter ("M") or a full class ("C4.2"). A value equal
    to the threshold gives 1. Non-numbers raise TypeError; NaN and
    infinities raise ValueError.
    """

    def __init__(self, threshold: str = "M"):
        self.threshold = threshold
        try:
            self._threshold_flux = _flux_converter.to_flux(threshold)
        except ValueError as exc:
            raise ValueError(f"Invalid GOES threshold {threshold!r}: {exc}") from exc

    def assign(self, reduced_value) -> int:
        if isinstance(reduced_value, bool) or not isinstance(reduced_value, numbers.Real):
            raise TypeError(
                "BinaryThresholdLabeler.assign expects a flux number in W/m^2 (e.g. the output of "
                f"MaxFluxReducer), got {reduced_value!r} ({type(reduced_value).__name__})."
            )
        value = float(reduced_value)
        if not math.isfinite(value):
            raise ValueError(f"BinaryThresholdLabeler.assign got a non-finite flux {reduced_value!r}.")
        return int(value >= self._threshold_flux)


class NumericThresholdLabeler:
    """
    Returns 1 if a reduced *numeric index* meets or exceeds a numeric
    threshold, else 0.

    For dimensionless indices such as CumulativeClassIndexReducer's
    output. For flux with a GOES-class threshold, use
    BinaryThresholdLabeler. Non-numbers raise TypeError; NaN and
    infinities raise ValueError.
    """

    def __init__(self, threshold: float):
        if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real):
            raise TypeError(
                f"NumericThresholdLabeler threshold must be a real number, got {threshold!r} "
                f"({type(threshold).__name__}). GOES-class thresholds belong to BinaryThresholdLabeler."
            )
        if not math.isfinite(threshold):
            raise ValueError(f"NumericThresholdLabeler threshold must be finite, got {threshold!r}.")
        self.threshold = float(threshold)

    def assign(self, reduced_value) -> int:
        if isinstance(reduced_value, bool) or not isinstance(reduced_value, numbers.Real):
            raise TypeError(
                "NumericThresholdLabeler.assign expects a number (e.g. the output of "
                f"CumulativeClassIndexReducer), got {reduced_value!r} ({type(reduced_value).__name__})."
            )
        value = float(reduced_value)
        if not math.isfinite(value):
            raise ValueError(f"NumericThresholdLabeler.assign got a non-finite value {reduced_value!r}.")
        return int(value >= self.threshold)


class RegressionLabeler:
    """
    Passes a reduced numeric flux value through unchanged (0.0 for no
    flare), normalizing scalar numeric types (e.g. a numpy float64) to
    plain Python int/float so callers always get a standard scalar back.
    """

    def assign(self, reduced_value):
        if isinstance(reduced_value, numbers.Integral):
            return int(reduced_value)
        if isinstance(reduced_value, numbers.Real):
            return float(reduced_value)
        return reduced_value


class MulticlassLabeler:
    """
    Maps a reduced flux value (W/m^2) to a one-hot class label: a dict
    with the keys "NF", "A", "B", "C", "M" and "X" (in that order), where
    the flux's class is 1 and every other class is 0. An M2.4 flux gives
    {"NF": 0, "A": 0, "B": 0, "C": 0, "M": 1, "X": 0}.

    Meant for MaxFluxReducer's output, so the label is the class of the
    strongest flare in the window: one X1.0 and ten C flares give X.
    Each class boundary belongs to the higher class (1e-5 is M), and
    0.0 (empty window) is NF.

    A positive flux below A1.0, a negative, NaN or infinite value raises
    ValueError; a non-number raises TypeError.
    """

    CLASSES = ("NF",) + FluxConverter.CLASS_LETTERS

    def assign(self, reduced_flux) -> dict[str, int]:
        hot = self._class_of(reduced_flux)
        return {name: int(name == hot) for name in self.CLASSES}

    @staticmethod
    def _class_of(reduced_flux) -> str:
        if isinstance(reduced_flux, bool) or not isinstance(reduced_flux, numbers.Real):
            raise TypeError(
                "MulticlassLabeler.assign expects a flux number in W/m^2 (e.g. the output of "
                f"MaxFluxReducer), got {reduced_flux!r} ({type(reduced_flux).__name__})."
            )
        flux = float(reduced_flux)
        if not math.isfinite(flux):
            raise ValueError(f"MulticlassLabeler.assign got a non-finite flux {reduced_flux!r}.")
        if flux < 0:
            raise ValueError(f"MulticlassLabeler.assign got a negative flux {flux!r}; X-ray flux cannot be negative.")
        if flux == 0:
            return "NF"
        if flux < _flux_converter.FLUX_MAP["A"]:
            raise ValueError(
                f"MulticlassLabeler.assign got a positive flux {flux!r} W/m^2 below the A-class boundary "
                f"{_flux_converter.FLUX_MAP['A']!r} W/m^2. The GOES scale has no class for it, and it is not "
                "'NF' (no flare). Check the catalog for classes below A1.0 (e.g. 'A0.5')."
            )
        return _flux_converter.to_class(flux)   # the boundary rule lives in goes_class.py


class ClassCountLabeler:
    """Return a validated copy of A/B/C/M/X event counts.

    Expects exactly those five keys and nonnegative integer values. No
    NF bin: an empty window is represented by five zero counts.
    """

    def assign(self, counts) -> dict[str, int]:
        if not isinstance(counts, Mapping):
            raise TypeError("Class counts must be a mapping, not a reduced scalar flux.")
        classes = FluxConverter.CLASS_LETTERS
        if set(counts) != set(classes):
            raise ValueError("Class counts must contain exactly A, B, C, M, X.")
        result = {}
        for letter in classes:
            value = counts[letter]
            if isinstance(value, bool) or not isinstance(value, numbers.Integral):
                raise TypeError(f"Count for {letter} must be an integer.")
            if value < 0:
                raise ValueError(f"Count for {letter} must be nonnegative.")
            result[letter] = int(value)
        return result


class ClassPresenceLabeler(ClassCountLabeler):
    """Convert each validated class count to 0/1 presence; all zeros if empty."""

    def assign(self, counts) -> dict[str, int]:
        return {letter: int(count > 0) for letter, count in super().assign(counts).items()}
