import json
from PySide6.QtCore import QObject, Signal

from .buildinfo import buildRecord


def _migrateConditions(conditions):
    """Drop pre-per-plate conditions dicts.

    Conditions changed from {conditionName: [wellIds]} to
    {platePath: {conditionName: [wellIds]}}. Old configs would otherwise
    crash the per-plate UI; the old-format plate scoping is ambiguous so
    we drop rather than guess.
    """
    if not conditions:
        return {}
    if any(isinstance(v, list) for v in conditions.values()):
        return {}
    return conditions


DEFAULTS = {
    'rootDir':          '',
    'plates':           [],
    'blockDiam':        101,
    'fixedThresh':      0.04,
    'shiftThresh':      50,
    'fftStride':        1,
    'downsample':       4,
    'dustCorrection':   True,
    'skipFirstFrame':   False,   # drop frame 0 (condensation) before any processing
    'blankMode':        'early_frames',
    'blankNFrames':     5,       # leading frames averaged as the OD reference
    'blankWells':       [],
    'imaxPath':         '',
    'iminPath':         '',
    'blankFromPlate':   '',
    'saveRegistered':   True,
    'processedDtype':   'float32',   # or 'uint16' (deflate, ~2.45x smaller; io_utils.saveStack)
    'saveProcessed':    True,
    'saveMasks':        True,
    'saveOverlays':     True,
    'saveProcessedVideo': False,
    'wholeImageFeats':  False,
    'colonyTracking':   False,
    'colonyFeats':      False,
    'minColonyAreaPx':  200,
    'propRadiusPx':     25,
    'pxToUm':           None,   # optional manual µm/px override (None = TIFF metadata or px units)
    'objective':        None,   # optional manual objective magnification override (e.g. 4, 10, 20; None = Auto)
    'umapStatic':       False,
    'umapInteractive':  False,
    'umapColumnName':   '',
    'conditions':       {},
    'notes':            '',
    'magnification':    'all',
    'workers':          8,
    'magParams':        {},   # per-mag overrides: {'_03': {'fixedThresh': 0.02}, ...}
    # plateMeta: per-plate TIFF metadata resolved from Cytation headers.
    # {platePath: {suffix: {'objective': int, 'pxToUm': float}}}
    # Per-plate because objective slots can differ across microscopes.
    'plateMeta':        {},

    # NAS mirror: write outputs to local outputDir during processing, then
    # rsync each plate's outputs to nasMirrorDir after that plate completes,
    # and delete the local copy. Massively faster on NAS-backed setups because
    # batched sequential transfers beat per-file writes on SMB.
    'nasMirrorEnabled': False,
    'nasMirrorDir':     '',
    # Lean mirror: copy only the lightweight/keep outputs to the NAS (processed
    # stack + videos + all CSVs/index/numericalData), skipping the big
    # intermediates (registered_raw.tif ~485MB/well, masks.npz, trackedLabels
    # .npz). Roughly halves NAS footprint. Local copy still holds everything
    # until it is deleted post-sync. Trade-off: the mirror can no longer re-run
    # tracking / colony-feature extraction (those need raw+masks+labels).
    'nasMirrorLean':    False,
}


class AppState(QObject):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data = dict(DEFAULTS)
        self._cache = {}   # silent store — reads/writes never emit changed

    def set(self, key, value):
        self._data[key] = value
        self.changed.emit()

    def get(self, key, default=None):
        return self._data.get(key, default)

    def to_dict(self):
        return dict(self._data)

    def from_dict(self, d):
        # Only accept keys we know about — drops renamed/removed fields from
        # older configs (e.g. 'suffixObjective' → 'plateMeta'). Return dropped
        # non-metadata keys so callers can warn instead of silently resetting
        # to DEFAULTS.
        accepted = {k: v for k, v in d.items() if k in DEFAULTS}
        dropped = sorted(k for k in d if k not in DEFAULTS and not str(k).startswith('_'))
        if 'conditions' in accepted:
            accepted['conditions'] = _migrateConditions(accepted['conditions'])
        self._data.update(accepted)
        self.changed.emit()
        return dropped

    def cache_get(self, key, default=None):
        return self._cache.get(key, default)

    def cache_set(self, key, value):
        self._cache[key] = value

    def cache_clear(self, key=None):
        if key is None:
            self._cache.clear()
        else:
            self._cache.pop(key, None)

    def save(self, path):
        # Stamp pipeline build/version provenance into the saved config. Written
        # under '_pipelineVersion'; from_dict ignores it on load (not in
        # DEFAULTS), so it records provenance without round-tripping into state.
        payload = {**self.to_dict(), '_pipelineVersion': buildRecord()}
        with open(path, 'w') as f:
            json.dump(payload, f, indent=2)

    def load(self, path):
        with open(path, 'r') as f:
            return self.from_dict(json.load(f))
