import json
import os
import time
import re
import csv as csv_mod
import threading
import traceback

import numpy as np
import pandas as pd
import tifffile

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

from multiWellAnalysis.processing.helpers import limitThreads

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QProgressBar, QTextEdit, QMessageBox,
)
from PySide6.QtCore import QObject, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices

from ..buildinfo import buildRecord


# CIFS/SMB mounts force uid/gid and a fixed file mode and
# reject chown/chgrp/chmod AND utime. `rsync -a` (= -rlptgoD) is worse than just
# losing metadata: with -p it stages each file through a temp file carrying the
# source mode, and the mount rejects even that `mkstemp` ("Operation not
# permitted") — so EVERY file fails before any data is written and nothing
# transfers (rc=23). Strip every attribute-preserving op: no perms/owner/group
# (lets the temp file be created) and no times (CIFS utime also fails). Compare
# by size only, since without mtime the default size+time check re-copies
# everything each run; pipeline outputs are immutable so size-only is safe.
_NAS_RSYNC = ['rsync', '-rlD', '--partial', '--no-perms', '--no-owner',
              '--no-group', '--no-times', '--size-only']


def _fmtTime(seconds):
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f'{seconds}s'
    elif seconds < 3600:
        return f'{seconds // 60}m{seconds % 60:02d}s'
    else:
        h = seconds // 3600
        m = (seconds % 3600) // 60
        return f'{h}h{m:02d}m'


_paramKeys = [
    'blockDiam', 'fixedThresh', 'dustCorrection',
    'shiftThresh', 'fftStride', 'downsample',
    'magnification', 'magParams',
    'blankMode', 'blankWells', 'imaxPath', 'iminPath', 'blankFromPlate',
    'skipFirstFrame', 'blankNFrames',
]

# Legacy run_params.json files predate these keys; treat absent keys as defaults
_paramDefaults = {
    'blankMode': 'early_frames',
    'blankWells': [],
    'imaxPath': '',
    'iminPath': '',
    'blankFromPlate': '',
    'skipFirstFrame': False,
    'blankNFrames': 5,
}

_runParamsFile = 'run_params.json'

# Metadata key carrying the pipeline build/version provenance. Underscore-
# prefixed and deliberately NOT in `_paramKeys`, so `_paramsMatch` ignores it
# (a code-version bump records provenance without forcing a full reprocess on
# resume — the warning at the resume site surfaces the drift instead).
_versionStampKey = '_pipelineVersion'

# Which optional per-well stacks the run was configured to write. Also
# underscore-prefixed and NOT in `_paramKeys`, for the same reason: it is
# provenance, not a preprocessing knob. `_processed.tif` and `_masks.npz` are
# always written, so only `registered_raw` varies. Recording it distinguishes
# "this run never wrote registered_raw" from "someone deleted it afterwards",
# which is otherwise unrecoverable from the tree.
_savedOutputsKey = '_savedOutputs'

# Which optional stages have run against this plate dir, and the tracking knobs
# they used. Provenance only (underscore-prefixed, NOT in `_paramKeys`), so
# resume is unaffected. On resume both are merged with the saved record rather
# than overwritten: a backfill that enables only whole-image must not erase the
# fact that an earlier invocation ran tracking with propRadius=50.
_stagesKey = '_stages'
_trackingKey = '_tracking'
_stageKeys = [
    'wholeImageFeats', 'colonyTracking', 'colonyFeats',
    'saveOverlays', 'saveProcessedVideo', 'umapStatic', 'umapInteractive',
]


def _extractRunParams(state):
    from multiWellAnalysis.processing.blanking import parseBlankWellIds
    params = {k: state.get(k, _paramDefaults.get(k)) for k in _paramKeys}
    params['blankWells'] = parseBlankWellIds(params.get('blankWells'))
    return params


def _extractStages(state):
    return {k: bool(state.get(k)) for k in _stageKeys}


def _extractTrackingParams(state):
    # Global values; per-mag overrides are already recorded under `magParams`.
    from multiWellAnalysis.colony.runTrackingGUI import BIOMASS_THRESHOLD
    return {
        'minColonyAreaPx': state.get('minColonyAreaPx', 200),
        'propRadiusPx': state.get('propRadiusPx', 25),
        'biomassThreshold': BIOMASS_THRESHOLD,
    }


def _saveRunParams(outdir, params, saveRegistered=True, stages=None,
                   tracking=None, previous=None, processedDtype='float32'):
    """Write run_params.json. `previous` is the saved record when resuming;
    stage flags are OR-ed with it and its tracking params kept unless this
    invocation re-runs tracking."""
    path = os.path.join(outdir, _runParamsFile)
    prev = previous if isinstance(previous, dict) else {}
    stages = dict(stages or {})
    if not stages.get('colonyTracking'):
        tracking = prev.get(_trackingKey)
    for k, v in (prev.get(_stagesKey) or {}).items():
        stages[k] = bool(v) or bool(stages.get(k))
    payload = {
        **params,
        _versionStampKey: buildRecord(),
        _savedOutputsKey: {
            'registered_raw': bool(saveRegistered),
            'processed_dtype': str(processedDtype),
        },
        _stagesKey: stages,
        _trackingKey: tracking,
    }
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)


def _loadRunParams(outdir):
    path = os.path.join(outdir, _runParamsFile)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _paramsMatch(saved, current):
    if not isinstance(saved, dict):
        return False
    for k, v in current.items():
        if k in saved:
            if saved[k] != v:
                return False
        elif k in _paramDefaults:
            if _paramDefaults[k] != v:
                return False
        else:
            return False
    return True


def _wellAlreadyProcessed(outdir, wellId):
    return os.path.exists(os.path.join(outdir, f'{wellId}_processed.tif'))


def _processOneWell(platePath, outdir, wellId, wellFiles, params):
    """Run timelapse processing on a single well. Returns index row dict."""
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')

    from multiWellAnalysis.processing.analysis_main import timelapseProcessing

    try:
        t0 = time.perf_counter()

        # Preserve source dtype (typically uint16) so the downstream
        # _toBitDepthScaled() can use np.iinfo(dtype).max for exact scaling.
        # Casting to float32 here would force _toBitDepthScaled into its
        # observed-max heuristic, which misclassifies dim uint16 wells
        # (max < 256) as uint8 and over-scales by 256×.
        from multiWellAnalysis.processing.io_utils import readWellStack
        from multiWellAnalysis.processing.blanking import (
            loadReferenceImage, computeEarlyFrameMean,
        )
        stack = readWellStack(wellFiles)
        skipFrames = int(bool(params.get('skipFirstFrame', False)))
        blankNFrames = int(params.get('blankNFrames', 5))

        Imin = loadReferenceImage(params['iminPath']) if params.get('iminPath') else None
        Imax = None
        if params.get('blankSourceFiles'):
            Imax = computeEarlyFrameMean(
                params['blankSourceFiles'], nFrames=blankNFrames, skipFrames=skipFrames)
        elif params.get('imaxPath'):
            Imax = loadReferenceImage(params['imaxPath'])

        plateOutdir = os.path.dirname(outdir)
        saveRegistered = params.get('saveRegistered', True)
        diag = {}
        masks, biomass, odMean = timelapseProcessing(
            images=stack,
            blockDiameter=params['blockDiam'],
            ntimepoints=stack.shape[2],
            shiftThresh=params['shiftThresh'],
            fixedThresh=params['fixedThresh'],
            dustCorrection=params['dustCorrection'],
            outdir=plateOutdir,
            filename=wellId,
            imageRecords=None,
            Imin=Imin,
            Imax=Imax,
            fftStride=params.get('fftStride', 1),
            downsample=params.get('downsample', 4),
            skipOverlay=not params.get('saveOverlays', True),
            saveProcessedVideo=params.get('saveProcessedVideo', False),
            saveRegistered=saveRegistered,
            processedDtype=params.get('processedDtype', 'float32'),
            workers=1,
            sourceFiles=wellFiles,
            blankMode=params.get('blankMode', 'early_frames'),
            diagnostics=diag,
            blankNFrames=blankNFrames,
            skipFrames=skipFrames,
        )
        del stack

        biomassPath = os.path.join(outdir, f'{wellId}_biomass.csv')
        pd.DataFrame({'frame': range(len(biomass)), 'biomass': biomass}).to_csv(
            biomassPath, index=False
        )

        elapsed = time.perf_counter() - t0
        return {
            'well': wellId,
            'status': 'done',
            'elapsed': elapsed,
            'registered_raw': (
                os.path.join(outdir, f'{wellId}_registered_raw.tif')
                if saveRegistered else ''
            ),
            'processed': os.path.join(outdir, f'{wellId}_processed.tif'),
            'masks': os.path.join(outdir, f'{wellId}_masks.npz'),
            'biomass': biomassPath,
            'registration': os.path.join(outdir, f'{wellId}_registration.npz'),
            'frame0_mask_frac': round(diag.get('frame0MaskFrac', 0.0), 5),
            'blank_warning': diag.get('blankWarning', ''),
        }
    except Exception as e:
        return {'well': wellId, 'status': 'error', 'error': f'{e}\n{traceback.format_exc()}'}


def _trackOneWell(plateName, row, trackingParams=None):
    """Run colony tracking on a single well using trackAndSave."""
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')

    wellId = row['well']
    maskPath = row.get('masks', '')
    biomassPath = row.get('biomass', '')
    if trackingParams is None:
        trackingParams = {}

    try:
        if not maskPath or not os.path.exists(maskPath):
            return {'well': wellId, 'status': 'skipped', 'reason': 'missing masks'}

        t0 = time.perf_counter()

        maskData = np.load(maskPath)
        maskKey = 'masks' if 'masks' in maskData else list(maskData.keys())[0]
        maskStack = maskData[maskKey]

        biomass = None
        if biomassPath and os.path.exists(biomassPath):
            bdf = pd.read_csv(biomassPath)
            if 'biomass' in bdf.columns:
                biomass = bdf['biomass'].values

        outdir = os.path.dirname(maskPath)

        # Labels depend on the binary mask alone (fill holes, min area, label,
        # propagate); the image argument only supplies the shape and the
        # intensity for region props that tracking discards. So the mask stands
        # in for it and _registered_raw.tif is never read — tracking works when
        # it was not saved, and labels are bit-identical to the raw-fed version.
        from multiWellAnalysis.colony.runTrackingGUI import trackAndSave
        npzPath = trackAndSave(
            maskStack, maskStack, outdir,
            plateName, wellId,
            biomass=biomass,
            min_colony_area=trackingParams.get('minColonyAreaPx'),
            prop_radius=trackingParams.get('propRadiusPx'),
        )

        elapsed = time.perf_counter() - t0

        if npzPath:
            return {
                'well': wellId,
                'status': 'done',
                'elapsed': elapsed,
                'tracked_labels': npzPath,
            }
        else:
            return {'well': wellId, 'status': 'skipped', 'reason': 'no tracking output'}

    except Exception as e:
        return {'well': wellId, 'status': 'error', 'error': f'{e}\n{traceback.format_exc()}'}


def _wholeImageOneWell(plateName, row):
    """Run whole-image feature extraction on a single well.

    Reads `_processed.tif`, which is now the fixed-fpMean (0.5) render — the
    adaptive render was retired, so there is a single render and no fallback.
    Intensity/Haralick are computed on it. See ISSUES.md "fpMean policy".
    """
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')

    wellId = row['well']
    try:
        from multiWellAnalysis.wholeImage.runWholeImageGUI import extractWholeImageFeatures
        # _processed.tif is now the fixed-fpMean render (adaptive retired); read it
        # directly. Provenance (fixed vs old adaptive) is the run_params version stamp.
        inputPath = row['processed']
        outdir = os.path.dirname(inputPath)
        t0 = time.perf_counter()
        status = extractWholeImageFeatures(
            inputPath, plateName, wellId, outdir
        )
        elapsed = time.perf_counter() - t0
        featsPath = os.path.join(outdir, f'{wellId}_wholeImageFeatures.csv')
        featsPath = featsPath if os.path.exists(featsPath) else ''
        return {
            'well': wellId,
            'status': 'done' if featsPath else status,
            'elapsed': elapsed,
            'whole_image_feats': featsPath,
        }
    except Exception as e:
        return {'well': wellId, 'status': 'error', 'error': f'{e}\n{traceback.format_exc()}'}


def _colonyFeatsOneWell(plateName, row):
    """Run colony feature extraction on a single well.

    Reads intensity from `_processed.tif`, now the fixed-fpMean (0.5) render
    (adaptive retired; single render, no fallback). Geometry comes from the
    tracked-label NPZ + masks; µm from metadata. See ISSUES.md "fpMean policy".
    """
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')

    wellId = row['well']
    try:
        from multiWellAnalysis.colony.runColonyFeatsGUI import extractAndSave

        labelsPath = row['tracked_labels']
        # outdir comes from the labels path, not registered_raw: every per-well
        # artifact shares one processedImages/ dir, and registered_raw is empty
        # under saveRegistered=False. Colony features never read the raw stack —
        # intensity comes from _processed.tif, geometry from the labels NPZ.
        outdir = os.path.dirname(labelsPath)
        # Intensity from the fixed-fpMean processed render (now _processed.tif).
        intensityPath = os.path.join(outdir, f'{wellId}_processed.tif')

        data = np.load(labelsPath)
        from multiWellAnalysis.processing.io_utils import loadProcessedStack
        rawStack = np.asarray(loadProcessedStack(intensityPath))   # float32 [0, 1], either storage
        if rawStack.ndim == 3 and rawStack.shape[0] < rawStack.shape[1]:
            rawStack = np.transpose(rawStack, (1, 2, 0))

        labels = data['labels']
        frames = data['frames']
        wasTracked = bool(data['wasTracked']) if 'wasTracked' in data else True

        pxToUmRaw = row.get('pxToUm', '')
        if pxToUmRaw in ('', None) or (
            isinstance(pxToUmRaw, float) and np.isnan(pxToUmRaw)
        ) or str(pxToUmRaw).strip().lower() in ('', 'nan', 'none'):
            pxToUm = None
        else:
            pxToUm = float(pxToUmRaw)
            if not np.isfinite(pxToUm) or pxToUm <= 0:
                return {'well': wellId, 'status': 'error',
                        'error': f'invalid pxToUm={pxToUm!r}'}

        t0 = time.perf_counter()
        # Pass intensityPath (actual file read) for provenance, not rawPath.
        colonyDf, wellDf = extractAndSave(
            rawStack, labels, frames,
            plateName, wellId, wasTracked,
            labelsPath, intensityPath,
            outdir=outdir,
            pxToUm=pxToUm,
        )
        elapsed = time.perf_counter() - t0

        colonyPath = os.path.join(outdir, f'{wellId}_perColonyFeatures.csv')
        aggPath = os.path.join(outdir, f'{wellId}_wellColonyFeatures.csv')

        return {
            'well': wellId,
            'status': 'done',
            'elapsed': elapsed,
            'colony_feats': colonyPath if os.path.exists(colonyPath) else '',
            'well_colony_feats': aggPath if os.path.exists(aggPath) else '',
        }
    except Exception as e:
        return {'well': wellId, 'status': 'error', 'error': f'{e}\n{traceback.format_exc()}'}


_outputDirNames = {
    'processedimages', 'processed_images', 'processed_images_py',
    'numerical_data', 'numerical_data_py',
    'results_images', 'results_data',
}

_rawFrameRe = re.compile(r'^[A-P]\d+_\d+_.+_\d{3}\.tif$', re.IGNORECASE)
_wellFallbackRe = re.compile(r'^[A-P]\d{1,2}[_.].*\.tiff?$', re.IGNORECASE)
_outputTifRe = re.compile(
    r'(_processed|_registered_raw|_blank_ref[^/\\]*)\.tiff?$',
    re.IGNORECASE,
)


def _isOutputDir(name):
    return name.lower() in _outputDirNames


def _isOutputTif(filename):
    return bool(_outputTifRe.search(filename))


def _isRawFrame(filename):
    return bool(_rawFrameRe.match(filename))


def _isWellTif(filename):
    return _isRawFrame(filename) or (
        bool(_wellFallbackRe.match(filename)) and not _isOutputTif(filename)
    )


def _listRawTifs(directory):
    """Return sorted, deduplicated list of raw Cytation BF frame paths in directory."""
    try:
        names = os.listdir(directory)
    except (PermissionError, OSError):
        return []
    seen = set()
    result = []
    for name in sorted(names):
        if name not in seen and _isRawFrame(name):
            seen.add(name)
            result.append(os.path.join(directory, name))
    return result


def _listWellTifs(directory):
    """Return raw Cytation frames if present, else non-output well TIFFs (e.g. A1_001.tif)."""
    raw = _listRawTifs(directory)
    if raw:
        return raw
    try:
        names = os.listdir(directory)
    except (PermissionError, OSError):
        return []
    seen = set()
    result = []
    for name in sorted(names):
        if name not in seen and _isWellTif(name):
            seen.add(name)
            result.append(os.path.join(directory, name))
    return result


def _resolveTifDir(root, maxDepth=2):
    """Find the first directory containing raw TIF images, up to maxDepth levels below root."""
    try:
        names = os.listdir(root)
    except (PermissionError, OSError):
        return root

    if any(_isWellTif(n) for n in names):
        return root

    dirsAtLevel = [root]
    for _ in range(maxDepth):
        nextLevel = []
        for d in dirsAtLevel:
            try:
                entries = os.listdir(d)
            except (PermissionError, OSError):
                continue
            for name in entries:
                if name.startswith('.') or _isOutputDir(name):
                    continue
                child = os.path.join(d, name)
                if os.path.isdir(child):
                    nextLevel.append(child)
        for d in nextLevel:
            try:
                if any(_isWellTif(n) for n in os.listdir(d)):
                    return d
            except (PermissionError, OSError):
                continue
        dirsAtLevel = nextLevel

    return root


def _resolveAllTifDirs(root, maxDepth=2):
    """Find ALL directories containing raw TIF images under root.

    Unlike _resolveTifDir which returns only the first match, this returns
    every plate directory found — needed when root is a drawer containing
    multiple plates.  Returns [(platePath, resolvedDir), ...].
    """
    try:
        names = os.listdir(root)
    except (PermissionError, OSError):
        return [(root, root)]

    if any(_isWellTif(n) for n in names):
        return [(root, root)]

    found = []
    dirsAtLevel = [root]
    for _ in range(maxDepth):
        nextLevel = []
        for d in dirsAtLevel:
            try:
                entries = os.listdir(d)
            except (PermissionError, OSError):
                continue
            for name in entries:
                if name.startswith('.') or _isOutputDir(name):
                    continue
                child = os.path.join(d, name)
                if os.path.isdir(child):
                    nextLevel.append(child)
        for d in sorted(nextLevel):
            try:
                if any(_isWellTif(n) for n in os.listdir(d)):
                    found.append((root, d))
            except (PermissionError, OSError):
                continue
        dirsAtLevel = nextLevel

    return found if found else [(root, root)]


def discoverWells(platePath, magSetting='all'):
    """Find wells and their BF image files, filtered by selected magnifications.

    platePath should be the directory containing TIF files (already resolved).
    Returns (resolvedPlatePath, wellsDict).
    """
    rawTifs = _listWellTifs(platePath)
    if rawTifs:
        resolved = platePath
    else:
        resolved = _resolveTifDir(platePath, maxDepth=2)
        rawTifs = _listWellTifs(resolved)

    bfFiles = [f for f in rawTifs if 'Bright Field' in f or 'Bright_Field' in f]
    candidates = bfFiles if bfFiles else rawTifs

    groups = defaultdict(list)
    for f in candidates:
        name = os.path.basename(f)
        m = re.match(r'^([A-P]\d+)(_\d+)_', name)
        if m:
            groups[(m.group(1), m.group(2))].append(f)
        else:
            m2 = re.match(r'^([A-P]\d{1,2})[_.]', name)
            if m2:
                groups[(m2.group(1), '')].append(f)

    if magSetting == 'all':
        selectedMags = None
    elif isinstance(magSetting, str):
        selectedMags = {magSetting}
    else:
        selectedMags = set(magSetting)

    wells = {}
    for (well, mag), files in sorted(groups.items()):
        if selectedMags is not None and mag not in selectedMags:
            continue
        key = f'{well}{mag}' if mag else well
        wells[key] = sorted(files)

    return resolved, wells


def _computeOutdir(userPath, resolvedPlate, outputRoot):
    """Compute the processedImages/ path for a plate.

    Drawer given:  output/<drawer>/<plate>/processedImages/
    Plate given:   output/<plate>/processedImages/
    No output root: <resolvedPlate>/processedImages/
    """
    isDrawer = (resolvedPlate != userPath)
    plateName = os.path.basename(resolvedPlate)
    drawerName = os.path.basename(userPath) if isDrawer else None

    if outputRoot:
        if isDrawer:
            return os.path.join(outputRoot, drawerName, plateName, 'processedImages')
        else:
            return os.path.join(outputRoot, plateName, 'processedImages')
    else:
        return os.path.join(resolvedPlate, 'processedImages')


class ProcessingWorker(QObject):
    overallProgress = Signal(int, int, str)
    log = Signal(str)
    finished = Signal()
    error = Signal(str)
    def __init__(self, stateDict, stopEvent):
        super().__init__()
        self._state = stateDict
        self._stop = stopEvent
        self._overallDone = 0
        self._totalTasks = 1

    def run(self):
        try:
            self._runPipeline()
        except Exception as e:
            self.error.emit(f'{e}\n{traceback.format_exc()}')
        finally:
            self.finished.emit()

    def _runPipeline(self):
        s = self._state
        nWorkers = s.get('workers', 4)
        outputRoot = s.get('outputDir', '')
        magSetting = s.get('magnification', 'all')

        nasMirror = bool(s.get('nasMirrorEnabled', False)) and bool(s.get('nasMirrorDir', '').strip())
        self._stagingAutoCreated = False
        if nasMirror:
            nasMirrorDir = s['nasMirrorDir'].strip()
            self.log.emit(f'\nNAS mirror enabled — outputs will be rsynced to {nasMirrorDir} '
                          f'after each plate and the local copy deleted.')
            if not self._preflightNasMirror(outputRoot, nasMirrorDir):
                return
            # Auto-stage to a fresh local dir if the user-provided outputDir is
            # empty or appears to live on the same mount as nasMirrorDir
            # (in which case mirroring would be a same-mount copy and provide
            # no speedup).
            outputRoot, self._stagingAutoCreated = self._resolveLocalStagingDir(
                outputRoot, nasMirrorDir,
            )
            self.log.emit(f'  [NAS mirror] local staging dir: {outputRoot}')

        doWhole = s.get('wholeImageFeats', False)
        doTracking = s.get('colonyTracking', False) or s.get('colonyFeats', False)
        doColonyFeats = s.get('colonyFeats', False)
        nStages = 1 + int(doWhole) + int(doTracking) + int(doColonyFeats)

        enabled = ['biomass']
        if doWhole:
            enabled.append('whole-image')
        if doTracking:
            enabled.append('tracking')
        if doColonyFeats:
            enabled.append('colony-feats')
        self.log.emit(f'Enabled stages: {", ".join(enabled)} ({nStages} total)')
        self.log.emit(f'  wholeImageFeats={s.get("wholeImageFeats")}, '
                      f'colonyTracking={s.get("colonyTracking")}, '
                      f'colonyFeats={s.get("colonyFeats")}, '
                      f'saveOverlays={s.get("saveOverlays")}, '
                      f'saveProcessedVideo={s.get("saveProcessedVideo")}')

        self._overallDone = 0
        self._totalTasks = 1
        self.overallProgress.emit(0, 1, 'Starting…')

        plateOutdirs = []
        drawerMap = {}
        runParams = _extractRunParams(s)
        blankMode = runParams['blankMode']
        from multiWellAnalysis.processing.blanking import BLANK_MODES
        if blankMode not in BLANK_MODES:
            self.error.emit(f'Invalid blankMode={blankMode!r}; expected one of {BLANK_MODES}')
            return
        if blankMode != 'early_frames' and s.get('dustCorrection', True):
            self.log.emit(
                f'WARNING: dustCorrection is enabled with blankMode={blankMode!r} — '
                f'pre-existing biofilm on frame 0 may be erased.'
            )
        if runParams['skipFirstFrame']:
            self.log.emit('Excluding the first image of every well; frame 0 in all '
                          'outputs is the second image.')
        plateIdx = 0
        diskAbort = False

        for platePath in s['plates']:
            expanded = _resolveAllTifDirs(platePath, maxDepth=2)

            for userPath, resolvedPlate in expanded:
                if self._stop.is_set():
                    self.log.emit('Cancelled by user.')
                    return

                _, wells = discoverWells(resolvedPlate, magSetting)
                isDrawer = (resolvedPlate != userPath)
                plateName = os.path.basename(resolvedPlate)
                drawerName = os.path.basename(userPath) if isDrawer else None

                self.log.emit(f'\n{"="*60}')
                if drawerName:
                    self.log.emit(f'Plate {plateIdx+1}: {drawerName} / {plateName}')
                else:
                    self.log.emit(f'Plate {plateIdx+1}: {plateName}')
                self.log.emit(f'{"="*60}')

                self.log.emit(f'  Found {len(wells)} wells (mag={magSetting})')
                if not wells:
                    self.log.emit('  No wells found, skipping.')
                    plateIdx += 1
                    continue

                # Look up per-plate metadata cached by Setup tab's scan;
                # fall back to probing if this plate was never detected
                # (e.g. drawer-expanded plates, configs loaded without a
                # fresh detection click).
                plateMeta = s.get('plateMeta', {})
                suffixMeta = plateMeta.get(userPath) or plateMeta.get(resolvedPlate)
                if not suffixMeta:
                    self.log.emit('  No cached metadata for this plate — probing now')
                    from multiWellAnalysis.processing.image_metadata import probePlateMeta
                    suffixMeta = probePlateMeta(resolvedPlate, logFn=self.log.emit)

                outdir = _computeOutdir(userPath, resolvedPlate, outputRoot)
                os.makedirs(outdir, exist_ok=True)
                self.log.emit(f'  Output dir: {outdir}')

                # per-plate resume: check if output already exists with same params
                saved = _loadRunParams(outdir)
                resume = False
                if _paramsMatch(saved, runParams):
                    resume = True
                    # Surface pipeline-version drift: resuming over outputs that
                    # a different code version produced mixes feature provenance.
                    savedVer = (saved or {}).get(_versionStampKey) or {}
                    curVer = buildRecord()
                    if savedVer.get('gitCommit') != curVer.get('gitCommit') or \
                            savedVer.get('version') != curVer.get('version'):
                        self.log.emit(
                            f'  WARNING: resuming over outputs from a different '
                            f'pipeline version (existing: {savedVer.get("build", "unstamped")} '
                            f'| current: {curVer.get("build")}). Features may mix '
                            f'across versions; consider a clean reprocess.')
                _saveRunParams(outdir, runParams,
                               saveRegistered=s.get('saveRegistered', True),
                               processedDtype=s.get('processedDtype', 'float32'),
                               stages=_extractStages(s),
                               tracking=_extractTrackingParams(s),
                               previous=saved if resume else None)

                wellItems = list(wells.items())

                # Pre-populate index with per-well metadata (pxToUm, objective).
                # Precedence for pxToUm: per-mag override > global --px-to-um >
                # probed TIFF metadata > '' (falls back to explicit _px/_px2 units).
                import re as _re
                index = {}
                missingMeta = set()
                magParams = s.get('magParams', {})
                globalPxToUm = s.get('pxToUm')
                globalObjective = s.get('objective')
                for wellId in wells:
                    m = _re.search(r'(_\d+)$', wellId)
                    suffix = m.group(1) if m else ''
                    meta = suffixMeta.get(suffix)
                    overridePx = (magParams.get(suffix) or {}).get('pxToUm')
                    overrideObj = (magParams.get(suffix) or {}).get('objective')
                    manualPx = overridePx if overridePx not in ('', None) else globalPxToUm
                    manualObj = overrideObj if overrideObj not in ('', None) else globalObjective
                    tifObj = meta.get('objective') if meta else None
                    objVal = int(manualObj) if manualObj not in ('', None) else (
                        tifObj if tifObj is not None else ''
                    )
                    if manualPx not in ('', None):
                        pxVal = float(manualPx)
                        index[wellId] = {'pxToUm': pxVal, 'objective': objVal}
                    elif meta is not None and meta.get('pxToUm') not in ('', None):
                        index[wellId] = {
                            'pxToUm': meta['pxToUm'],
                            'objective': objVal,
                        }
                    else:
                        missingMeta.add(suffix or '(none)')
                        index[wellId] = {'pxToUm': '', 'objective': objVal}
                if missingMeta:
                    self.log.emit(
                        f'  NOTE: no pxToUm metadata for suffixes {sorted(missingMeta)} — '
                        f'colony features will be extracted in pixel units (_px / _px2); '
                        f'set --px-to-um or Pixel size (µm/px) to calibrate.'
                    )

                if resume:
                    # load previously-done wells into index so later stages can run on them
                    existingIndex = os.path.join(outdir, 'index.csv')
                    if os.path.exists(existingIndex):
                        try:
                            import csv as _csv
                            with open(existingIndex, newline='') as f:
                                for row in _csv.DictReader(f):
                                    wid = row.get('well', '')
                                    if not wid:
                                        continue
                                    target = index.setdefault(wid, {})
                                    for k, v in row.items():
                                        if k in ('plate', 'plate_path', 'well', 'mag'):
                                            continue
                                        # Never overwrite freshly-probed metadata
                                        # with possibly-stale CSV values
                                        if k in ('pxToUm', 'objective') and target.get(k) not in ('', None):
                                            continue
                                        target[k] = v
                        except Exception:
                            pass

                    # Disk reconciliation: index.csv is only written at end of
                    # plate, so a stop mid-stage-1 leaves no CSV — but the
                    # wells that DID finish have _processed.tif on disk. Fill
                    # their standard output paths into the index so stages 2-4
                    # see them instead of silently skipping with KeyError.
                    for wellId in list(index):
                        target = index[wellId]
                        if target.get('processed'):
                            continue
                        candidates = {
                            'processed':      os.path.join(outdir, f'{wellId}_processed.tif'),
                            'registered_raw': os.path.join(outdir, f'{wellId}_registered_raw.tif'),
                            'masks':          os.path.join(outdir, f'{wellId}_masks.npz'),
                            'biomass':        os.path.join(outdir, f'{wellId}_biomass.csv'),
                            'registration':   os.path.join(outdir, f'{wellId}_registration.npz'),
                        }
                        if os.path.exists(candidates['processed']):
                            for k, p in candidates.items():
                                if os.path.exists(p):
                                    target[k] = p

                    skipped = []
                    remaining = []
                    for wellId, files in wellItems:
                        if _wellAlreadyProcessed(outdir, wellId):
                            skipped.append(wellId)
                        else:
                            remaining.append((wellId, files))
                    if skipped:
                        self.log.emit(f'  Resuming: skipping {len(skipped)} already-processed wells')
                    wellItems = remaining

                # Disk gate: before writing anything, ensure the filesystem
                # holding outdir has room for at least this plate's worth of
                # output. Output accumulates to a full plate before the (NAS)
                # per-plate delete frees it, so a single plate that won't fit
                # would ENOSPC mid-stage and leave corrupt partial TIFFs.
                # wellItems is already resume-filtered, so a fully-resumed
                # plate (nothing left to write) passes trivially.
                if not self._ensureDiskForPlate(outdir, wellItems, plateName):
                    diskAbort = True
                    break

                # Commit this plate to the run only after the disk check
                # passes, so an aborted plate never enters the master CSV set.
                plateOutdirs.append(outdir)
                drawerMap[plateName] = drawerName if drawerName else plateName

                # update total tasks incrementally as we discover wells
                self._totalTasks += len(wellItems) * nStages
                self.overallProgress.emit(self._overallDone, self._totalTasks, f'Processing {plateName}…')

                totalWells = len(wellItems)

                plateBlankCtx = self._preparePlateBlank(wells, outdir, s, magSetting) if wellItems else {}

                self.log.emit(f'\n  --- Stage 1: Processing ({totalWells} wells, {nWorkers} workers) ---')
                self._runStageParallel(
                    plateName, plateIdx, 0, 'Processing',
                    wellItems, index, outdir, nWorkers,
                    self._submitProcessing, resolvedPlate, s, plateBlankCtx
                )

                if self._stop.is_set():
                    plateIdx += 1
                    continue

                if s.get('wholeImageFeats'):
                    if index:
                        wellsWithProcessed = sum(1 for r in index.values() if 'processed' in r)
                        self.log.emit(f'\n  --- Stage 2: Whole-image features ({len(index)} wells, {wellsWithProcessed} with processed TIF) ---')
                        self._runStageParallel(
                            plateName, plateIdx, 0, 'Whole-image',
                            list(index.items()), index, outdir, nWorkers,
                            self._submitWholeImage, plateName
                        )
                    else:
                        self.log.emit('\n  Stage 2 skipped: no wells in index')
                else:
                    self.log.emit(f'\n  Stage 2 skipped: wholeImageFeats={s.get("wholeImageFeats")}')

                if self._stop.is_set():
                    plateIdx += 1
                    continue

                if s.get('colonyTracking') or s.get('colonyFeats'):
                    if index:
                        self.log.emit(f'\n  --- Stage 3: Colony tracking ({len(index)} wells) ---')
                        self._runStageParallel(
                            plateName, plateIdx, 0, 'Tracking',
                            list(index.items()), index, outdir, nWorkers,
                            self._submitTracking, plateName, s
                        )
                    else:
                        self.log.emit('\n  Stage 3 skipped: no wells in index')

                if self._stop.is_set():
                    plateIdx += 1
                    continue

                if s.get('colonyFeats'):
                    trackable = [(k, v) for k, v in index.items() if 'tracked_labels' in v]
                    if trackable:
                        self.log.emit(f'\n  --- Stage 4: Colony features ({len(trackable)} wells) ---')
                        self._runStageParallel(
                            plateName, plateIdx, 0, 'Colony feats',
                            trackable, index, outdir, nWorkers,
                            self._submitColonyFeats, plateName
                        )
                    else:
                        self.log.emit('\n  Stage 4 skipped: no tracked labels in index')

                # log index summary before saving
                indexCols = set()
                for row in index.values():
                    indexCols.update(row.keys())
                self.log.emit(f'\n  Index: {len(index)} wells, columns: {sorted(indexCols)}')

                self._saveIndex(index, outdir, plateName, resolvedPlate)

                try:
                    from multiWellAnalysis.processing.master_csv import assemblePlateNumericalData
                    assemblePlateNumericalData(outdir, logFn=self.log.emit)
                except Exception as e:
                    self.log.emit(f'  [numericalData] ERROR: {e}')

                if nasMirror:
                    # Sync the WHOLE plate dir (parent of processedImages) so
                    # numericalData/ and run_params.json get mirrored too. The
                    # old code synced just processedImages, which both lost
                    # numericalData on NAS AND left the plate dir partially
                    # populated locally → disk accumulating across plates.
                    plateDirLocal = os.path.dirname(outdir)
                    nasPlateDir = self._computeNasPlateDir(
                        outputRoot, plateDirLocal, s['nasMirrorDir'].strip(),
                    )
                    if self._syncPlateToNas(plateDirLocal, nasPlateDir,
                                               lean=bool(s.get('nasMirrorLean', False)),
                                               stagingRoot=outputRoot):
                        # plateOutdirs entries are processedImages paths, but
                        # the local copy is gone now. Repoint at NAS so the
                        # final master CSV finds the data.
                        nasProcessedImages = os.path.join(nasPlateDir, 'processedImages')
                        for i, p in enumerate(plateOutdirs):
                            if p == outdir:
                                plateOutdirs[i] = nasProcessedImages
                                break

                plateIdx += 1

            if diskAbort:
                break

        if outputRoot and plateOutdirs and not self._stop.is_set():
            self.log.emit(f'\n{"="*60}\nAssembling master CSVs…')
            masterOk = False
            try:
                from multiWellAnalysis.processing.master_csv import assembleMasterCsvs
                assembleMasterCsvs(
                    plateOutdirs, drawerMap, outputRoot,
                    logFn=self.log.emit,
                    provenance=buildRecord(),
                )
                masterOk = True
            except Exception as e:
                self.log.emit(f'  [master CSV] ERROR: {e}')

            if masterOk:
                self._exportConditionsCsvs(outputRoot, s)

            if masterOk and (s.get('umapStatic') or s.get('umapInteractive')):
                self._runUmapStep(outputRoot, s)

            # After master CSV + UMAP, mirror the top-level master CSVs and
            # any other outputRoot-level artifacts to NAS. Per-plate dirs were
            # already mirrored + deleted, so what's left at outputRoot is just
            # the master_*.csv files plus the embeddings/ directory if any.
            if nasMirror:
                self._syncOutputRootToNas(outputRoot, s['nasMirrorDir'].strip())
                # If the staging dir was auto-created under home, tear it down
                # entirely after the final sync. User-provided outputDirs are
                # left alone.
                if self._stagingAutoCreated:
                    # outputRoot is itself the staging root here
                    if self._forceDeleteDir(outputRoot, stagingRoot=outputRoot):
                        self.log.emit(f'  [NAS mirror] cleaned up auto-staging dir: {outputRoot}')
                    else:
                        self.log.emit(f'  [NAS mirror] ERROR: failed to clean auto-staging dir '
                                      f'{outputRoot}; manual cleanup: rm -rf "{outputRoot}"')

    def _estimatePlateOutputBytes(self, wellItems):
        """Estimate how many bytes the pipeline will write for one plate.

        Output is dominated by the two float32 stacks per well
        (`_registered_raw.tif` + `_processed.tif`), each ~2x the uint16 raw
        input (4 bytes vs 2) → ~4x raw for the pair. The `_masks.npz` /
        `_trackedLabels…npz` (compressed) and `_overlay.mp4` add a smaller
        tail. We use a conservative 5x-raw all-in factor (over-estimating is
        the safe direction for a disk gate) and scale a sampled per-well size
        by the well count.

        Sampling a few wells (rather than stat-ing every frame of every well)
        keeps this to ~tens of stat calls on NFS instead of thousands; wells
        on a plate share dimensions and frame counts, so the max of a small
        sample is a good per-well figure. Returns 0 if nothing could be
        measured, which the caller treats as 'unknown — don't gate'.
        """
        OUTPUT_FACTOR = 5.0
        sampleBytes = []
        for _wellId, wellFiles in wellItems:
            paths = [wellFiles] if isinstance(wellFiles, str) else list(wellFiles)
            try:
                wb = sum(os.path.getsize(p) for p in paths)
            except OSError:
                continue
            if wb > 0:
                sampleBytes.append(wb)
            if len(sampleBytes) >= 3:
                break
        if not sampleBytes:
            return 0
        perWell = max(sampleBytes)
        return int(perWell * OUTPUT_FACTOR * len(wellItems))

    def _ensureDiskForPlate(self, outdir, wellItems, plateName):
        """Return True if the filesystem holding `outdir` can hold at least
        this plate's worth of output (plus a reserve), else False to abort.

        Logs its decision. Fails open (returns True with a warning) when the
        plate size or free space can't be determined — the gate is a guard,
        not a hard dependency of the run.
        """
        import shutil
        if not wellItems:
            return True  # fully resumed — nothing left to write
        estBytes = self._estimatePlateOutputBytes(wellItems)
        try:
            freeBytes = shutil.disk_usage(outdir).free
        except OSError as e:
            self.log.emit(f'  [disk] WARNING: could not stat free space at '
                          f'{outdir}: {e} — proceeding without a disk gate.')
            return True
        GB = 1024 ** 3
        if estBytes <= 0:
            self.log.emit(f'  [disk] WARNING: could not estimate plate output '
                          f'size — proceeding without a disk gate '
                          f'({freeBytes / GB:.1f} GB free).')
            return True
        # Keep a reserve so we never fill the disk to the brim even if the
        # estimate is exactly right: the larger of 15% of the plate or 5 GB.
        reserve = max(int(estBytes * 0.15), 5 * GB)
        required = estBytes + reserve
        self.log.emit(f'  [disk] plate ~{estBytes / GB:.1f} GB est; '
                      f'{freeBytes / GB:.1f} GB free '
                      f'(need ~{required / GB:.1f} GB incl. reserve)')
        if freeBytes < required:
            self.log.emit(
                f'  [disk] ERROR: not enough space for plate {plateName!r}: '
                f'need ~{required / GB:.1f} GB, have {freeBytes / GB:.1f} GB. '
                f'Aborting before this plate to avoid a mid-write ENOSPC that '
                f'would leave corrupt partial TIFFs. Free up disk (or enable '
                f'NAS mirror / point outputDir at a larger disk) and resume — '
                f'already-finished plates are kept.')
            return False
        return True

    def _preflightNasMirror(self, outputRoot, nasMirrorDir):
        """Sanity checks before starting a NAS-mirror run.

        Returns True if OK to proceed, False to abort (and emits a log line).
        Note: outputRoot may be empty here — _resolveLocalStagingDir will
        auto-create one if so. We only fail if rsync is missing or NAS is
        unwritable.
        """
        import shutil
        if shutil.which('rsync') is None:
            self.log.emit('  ERROR: rsync not found on PATH; install rsync or disable NAS mirror.')
            return False
        if outputRoot and outputRoot.rstrip('/') == nasMirrorDir.rstrip('/'):
            self.log.emit(f'  ERROR: outputDir and nasMirrorDir are the same ({outputRoot}); '
                          f'NAS mirror mode requires a distinct local staging dir.')
            return False
        try:
            os.makedirs(nasMirrorDir, exist_ok=True)
            probe = os.path.join(nasMirrorDir, '.mtv_nas_write_probe')
            with open(probe, 'w') as f:
                f.write('ok')
            os.remove(probe)
        except Exception as e:
            self.log.emit(f'  ERROR: NAS mirror dir {nasMirrorDir!r} not writable: {e}')
            return False

        # Disk-space check happens against the resolved staging dir, not
        # outputRoot — which may be empty at this point. Defer to the
        # post-resolve helper.
        return True

    def _onSameMount(self, a, b):
        """Are paths a and b on the same filesystem mount? Used to detect
        when a user-provided outputDir is on the NAS (which would defeat
        the purpose of NAS-mirror staging)."""
        try:
            return os.stat(a).st_dev == os.stat(b).st_dev
        except Exception:
            return False

    def _resolveLocalStagingDir(self, userOutputRoot, nasMirrorDir):
        """Decide what local path to use as the NAS-mirror staging area.

        Logic:
          - If userOutputRoot is set AND exists AND is on a different mount
            from nasMirrorDir → use it as-is (assume user picked a fast
            local disk deliberately).
          - Otherwise → auto-create a fresh dir under $HOME and use that.

        Returns (resolvedPath, autoCreatedBool). autoCreatedBool is True
        when the dir was auto-created, so the caller knows to delete it
        at the very end of the run.
        """
        import datetime
        import shutil
        if userOutputRoot:
            userOutputRoot = userOutputRoot.strip()
        if userOutputRoot:
            if not os.path.isdir(userOutputRoot):
                try:
                    os.makedirs(userOutputRoot, exist_ok=True)
                except OSError as e:
                    self.log.emit(
                        f'  [NAS mirror] WARNING: could not create staging dir '
                        f'{userOutputRoot} ({e}) — falling back to ~/biofilm-staging-*'
                    )
        if userOutputRoot and os.path.isdir(userOutputRoot):
            if not self._onSameMount(userOutputRoot, nasMirrorDir):
                # Verify space on user's chosen dir
                freeGb = shutil.disk_usage(userOutputRoot).free / (1024 ** 3)
                if freeGb < 20:
                    self.log.emit(f'  [NAS mirror] WARNING: only {freeGb:.1f} GB free '
                                  f'at {userOutputRoot}; per-plate sync should keep up '
                                  f'but headroom is tight.')
                return userOutputRoot, False
            self.log.emit(f'  [NAS mirror] outputDir {userOutputRoot} is on the same mount '
                          f'as nasMirrorDir — auto-creating local staging dir under home '
                          f'instead so the mirror actually buys you speed.')
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        staging = os.path.expanduser(f'~/biofilm-staging-{stamp}')
        os.makedirs(staging, exist_ok=True)
        # Sanity-check free space at auto-created location
        freeGb = shutil.disk_usage(staging).free / (1024 ** 3)
        if freeGb < 20:
            self.log.emit(f'  [NAS mirror] WARNING: only {freeGb:.1f} GB free at '
                          f'{staging}; per-plate sync may not keep up. Consider '
                          f'pointing outputDir at a larger local disk.')
        else:
            self.log.emit(f'  [NAS mirror] auto-created staging dir has {freeGb:.0f} GB free.')
        return staging, True

    def _computeNasPlateDir(self, outputRoot, localPlateDir, nasMirrorDir):
        """Compute the NAS-side path that mirrors a local plate dir.

        Preserves the relative structure under outputRoot, so a local
        outputRoot/<drawer>/<plate>/processedImages becomes
        nasMirrorDir/<drawer>/<plate>/processedImages.
        """
        rel = os.path.relpath(localPlateDir, outputRoot)
        return os.path.join(nasMirrorDir, rel)

    def _syncPlateToNas(self, localPlateDir, nasPlateDir, lean=False, stagingRoot=None):
        """rsync local plate dir → NAS, then delete the local copy on success.

        Returns True if sync + delete succeeded, False otherwise.
        On failure, local dir is preserved so a re-run can pick up.

        lean=True: exclude the large intermediates that are not needed for
        downstream analysis (registered_raw.tif ~485MB/well, masks.npz,
        trackedLabels*.npz). Roughly halves NAS footprint. Trade-off: the NAS
        mirror cannot re-run tracking / colony-feature extraction.
        """
        import subprocess
        if not os.path.isdir(localPlateDir):
            self.log.emit(f'  [NAS sync] skip — local plate dir missing: {localPlateDir}')
            return False
        os.makedirs(os.path.dirname(nasPlateDir.rstrip('/')) or nasPlateDir, exist_ok=True)
        self.log.emit(f'  [NAS sync] {localPlateDir} → {nasPlateDir}'
                      + (' (lean: skipping raw/masks/labels)' if lean else ''))
        # Trailing slashes matter: rsync src/ → dst means "contents of src into dst"
        srcArg = localPlateDir.rstrip('/') + '/'
        dstArg = nasPlateDir.rstrip('/') + '/'
        leanExcludes = (
            ['--exclude=*_registered_raw.tif',
             '--exclude=*_masks.npz',
             '--exclude=*_trackedLabels_*.npz']
            if lean else []
        )
        try:
            result = subprocess.run(
                [*_NAS_RSYNC, *leanExcludes, '--info=progress2', srcArg, dstArg],
                capture_output=True, text=True, timeout=3600,
            )
            if result.returncode != 0:
                self.log.emit(f'  [NAS sync] rsync FAILED (rc={result.returncode}): '
                              f'{result.stderr.strip()[:500]}')
                return False
        except subprocess.TimeoutExpired:
            self.log.emit(f'  [NAS sync] rsync timed out (>1h) for {localPlateDir}')
            return False
        except Exception as e:
            self.log.emit(f'  [NAS sync] rsync exception: {e}')
            return False
        # Robust delete: try shutil.rmtree first, fall back to `rm -rf`,
        # then verify the dir is actually gone. The whole point of NAS
        # mirror mode is bounded local disk, so loud-failing on a stuck
        # local copy is the right behavior.
        self.log.emit(f'  [NAS sync] rsync OK — deleting local copy: {localPlateDir}')
        deleted = self._forceDeleteDir(localPlateDir, stagingRoot=stagingRoot)
        if deleted:
            self.log.emit(f'  [NAS sync] local copy deleted: {localPlateDir}')
        else:
            self.log.emit(f'  [NAS sync] ERROR: rsync OK but LOCAL COPY STILL PRESENT at '
                          f'{localPlateDir}. NAS data is safe but disk will fill up. '
                          f'Manual cleanup: rm -rf "{localPlateDir}"')
        return True

    @staticmethod
    def _isContainedIn(path, root):
        """True if `path` is `root` itself or lives beneath it. Both sides are
        realpath'd so symlinks and '..' cannot escape `root`."""
        if not root:
            return False
        try:
            rp = os.path.realpath(path)
            rr = os.path.realpath(root)
        except OSError:
            return False
        if rr in ('', os.sep):          # never treat '/' as a valid container
            return False
        return rp == rr or rp.startswith(rr.rstrip(os.sep) + os.sep)

    def _forceDeleteDir(self, path, stagingRoot=None):
        """Robust recursive delete. Tries shutil.rmtree first; if that fails
        or leaves anything behind, falls back to `rm -rf`. Returns True only
        when the directory is verified gone.

        `stagingRoot` bounds the blast radius: deletion is refused unless the
        target is that root or inside it, so a misconfigured outputDir fails
        loudly instead of recursively deleting the wrong tree.
        """
        import shutil
        import subprocess
        if not os.path.exists(path):
            return True
        if stagingRoot is not None and not self._isContainedIn(path, stagingRoot):
            self.log.emit(
                f'    [delete] REFUSING to delete {path}: it is not inside the '
                f'local staging root {stagingRoot}. Nothing was removed.'
            )
            return False
        try:
            shutil.rmtree(path)
        except Exception as e:
            self.log.emit(f'    [delete] shutil.rmtree failed ({e}) — falling back to rm -rf')
        if os.path.exists(path):
            try:
                subprocess.run(['rm', '-rf', path], check=True, timeout=600)
            except Exception as e:
                self.log.emit(f'    [delete] rm -rf failed: {e}')
        return not os.path.exists(path)

    def _syncOutputRootToNas(self, outputRoot, nasMirrorDir):
        """Mirror outputRoot-level files (master CSVs, etc.) to NAS at the
        end of a run. Skips already-mirrored per-plate subdirectories."""
        import subprocess
        self.log.emit(f'\n[NAS sync] mirroring outputRoot-level artifacts → {nasMirrorDir}')
        srcArg = outputRoot.rstrip('/') + '/'
        dstArg = nasMirrorDir.rstrip('/') + '/'
        try:
            # update-only rsync; per-plate dirs were already deleted locally
            # so only the master_*.csv and any embeddings/ etc. remain
            result = subprocess.run(
                [*_NAS_RSYNC, srcArg, dstArg],
                capture_output=True, text=True, timeout=3600,
            )
            if result.returncode != 0:
                self.log.emit(f'  [NAS sync] outputRoot rsync FAILED: '
                              f'{result.stderr.strip()[:500]}')
                return
            self.log.emit('  [NAS sync] outputRoot mirror complete.')
        except Exception as e:
            self.log.emit(f'  [NAS sync] outputRoot rsync exception: {e}')

    def _exportConditionsCsvs(self, outputRoot, s):
        """Write <outputRoot>/<plateName>/conditions.csv for each plate that
        has conditions defined in the GUI."""
        conditions = s.get('conditions', {})
        if not conditions:
            return
        for platePath, plateConds in conditions.items():
            if not plateConds:
                continue
            plateName = os.path.basename(os.path.normpath(platePath))
            plateOutDir = os.path.join(outputRoot, plateName)
            if not os.path.isdir(plateOutDir):
                continue
            rows = []
            for condName, wells in plateConds.items():
                for w in wells:
                    rows.append({'wellId': w, 'condition': condName})
            if not rows:
                continue
            try:
                import pandas as pd
                csvPath = os.path.join(plateOutDir, 'conditions.csv')
                pd.DataFrame(rows).to_csv(csvPath, index=False)
                self.log.emit(f'  [conditions] wrote {csvPath} ({len(rows)} rows)')
            except Exception as e:
                self.log.emit(f'  [conditions] ERROR writing for {plateName}: {e}')

    def _runUmapStep(self, outputRoot, s):
        """Generate UMAP outputs after master CSV assembly. Failures are logged
        and isolated — they don't abort the run summary."""
        masterPath = os.path.join(outputRoot, 'master_frame_features.csv')
        if not os.path.exists(masterPath):
            self.log.emit('  [UMAP] master_frame_features.csv missing, skipping.')
            return

        self.log.emit(f'\n{"="*60}\nGenerating UMAPs…')
        try:
            import pandas as pd
            from multiWellAnalysis.analysis.runner import runUmap
        except ImportError as e:
            self.log.emit(
                f'  [UMAP] umap-learn not installed — '
                f'install with `pip install -e ".[umap]"` and re-run. ({e})'
            )
            return

        try:
            mags = sorted(pd.read_csv(masterPath, usecols=['mag'])['mag']
                          .fillna('').astype(str).unique())
        except Exception as e:
            self.log.emit(f'  [UMAP] could not read master CSV mags: {e}')
            return

        plates = self._state.get('plates', [])
        plateDirMap = {os.path.basename(os.path.normpath(p)): p for p in plates}
        # state['conditions'] is keyed by full platePath; runner expects plateId
        rawConditions = self._state.get('conditions', {}) or {}
        conditionsByPlate = {os.path.basename(os.path.normpath(p)): c
                             for p, c in rawConditions.items()}
        columnName = self._state.get('umapColumnName') or None

        for mag in mags:
            if self._stop.is_set():
                self.log.emit('  [UMAP] stopped before completing.')
                return
            try:
                runUmap(
                    outputRoot,
                    magnification=mag,
                    doStatic=self._state.get('umapStatic', False),
                    doInteractive=self._state.get('umapInteractive', False),
                    plateDirMap=plateDirMap,
                    conditionsByPlate=conditionsByPlate,
                    columnName=columnName,
                    plateMeta=self._state.get('plateMeta'),
                    logFn=self.log.emit,
                )
            except Exception as e:
                self.log.emit(f'  [UMAP {mag}] ERROR: {e}')

    def _runStageParallel(self, plateName, plateIdx, totalPlates, stageName,
                          items, index, outdir, nWorkers, submitFn, *submitArgs):
        total = len(items)

        with ProcessPoolExecutor(max_workers=nWorkers,
                                 initializer=limitThreads) as pool:
            futures = {}
            for wellId, data in items:
                if self._stop.is_set():
                    break
                fut = submitFn(pool, wellId, data, outdir, *submitArgs)
                if fut is not None:
                    futures[fut] = wellId

            doneCount = 0
            for fut in as_completed(futures):
                if self._stop.is_set():
                    for f in futures:
                        f.cancel()
                    self.log.emit('Stopped — cancelled remaining wells.')
                    return

                wellId = futures[fut]
                doneCount += 1
                self._overallDone += 1
                desc = (f'{stageName} · {plateName}'
                        f' · {wellId} ({doneCount}/{total})')
                self.overallProgress.emit(self._overallDone, self._totalTasks, desc)

                try:
                    result = fut.result()
                except Exception as e:
                    self.log.emit(f'  {wellId} {stageName} EXCEPTION: {e}')
                    continue

                if result['status'] == 'done':
                    elapsed = result.get('elapsed', 0)
                    self.log.emit(f'  {wellId} done ({elapsed:.1f}s)')
                    if result.get('blank_warning'):
                        self.log.emit(f'  WARNING: {result["blank_warning"]}')
                    if wellId not in index:
                        index[wellId] = {}
                    for k, v in result.items():
                        if k not in ('well', 'status', 'elapsed'):
                            index[wellId][k] = v
                elif result['status'] == 'error':
                    self.log.emit(f'  {wellId} ERROR: {result.get("error", "unknown")}')
                else:
                    self.log.emit(f'  {wellId} {result["status"]}: {result.get("reason", "")}')

    def _preparePlateBlank(self, wells, outdir, state, magSetting):
        from multiWellAnalysis.processing.blanking import (
            computeBlankFromWells, parseBlankWellIds, saveBlankReference,
        )
        blankMode = state.get('blankMode', 'early_frames')
        iminPath = (state.get('iminPath') or '').strip()
        imaxPath = (state.get('imaxPath') or '').strip()
        blankFromPlate = (state.get('blankFromPlate') or '').strip()
        ctx = {'blankMode': blankMode, 'iminPath': iminPath, 'imaxPath': '', 'imaxByMag': {}, 'blankPlateWells': None}

        if iminPath and not os.path.exists(iminPath):
            raise FileNotFoundError(f'Imin reference not found: {iminPath}')

        if blankMode == 'blank_wells':
            blankWells = parseBlankWellIds(state.get('blankWells'))
            mags = sorted({(re.search(r'(_\d+)$', w).group(1) if re.search(r'(_\d+)$', w) else '') for w in wells})
            for mag in mags:
                blank, matched = computeBlankFromWells(
                    wells, blankWells, mag=mag,
                    nFrames=int(state.get('blankNFrames', 5)),
                    skipFrames=int(bool(state.get('skipFirstFrame', False))))
                ctx['imaxByMag'][mag] = saveBlankReference(blank, outdir, mag=mag)
                self.log.emit(f'  Blank ref{mag or ""}: median of {len(matched)} well(s) {matched}')
        elif blankMode == 'external_ref':
            if not (imaxPath or blankFromPlate or iminPath):
                raise ValueError('external_ref mode requires imaxPath, blankFromPlate, or iminPath')
            if imaxPath:
                if not os.path.exists(imaxPath):
                    raise FileNotFoundError(f'Imax reference not found: {imaxPath}')
                ctx['imaxPath'] = imaxPath
                self.log.emit(f'  Blank ref (Imax): {imaxPath}')
            if blankFromPlate:
                if not os.path.isdir(blankFromPlate):
                    raise FileNotFoundError(f'Blank plate directory not found: {blankFromPlate}')
                _, refWells = discoverWells(blankFromPlate, magSetting)
                if not refWells:
                    raise ValueError(f'No wells found in blankFromPlate: {blankFromPlate}')
                ctx['blankPlateWells'] = refWells
                self.log.emit(f'  Blank ref (from plate): {blankFromPlate} ({len(refWells)} wells)')
        return ctx

    def _submitProcessing(self, pool, wellId, wellFiles, outdir, platePath, state, blankCtx=None):
        from multiWellAnalysis.processing.blanking import matchBlankPlateWellFiles
        m = re.match(r'^[A-P]\d+(_\d+)$', wellId)
        mag = m.group(1) if m else ''
        blankCtx = blankCtx or {}

        params = {
            'blockDiam': state['blockDiam'],
            'fixedThresh': state['fixedThresh'],
            'dustCorrection': state['dustCorrection'],
            'shiftThresh': state['shiftThresh'],
            'fftStride': state.get('fftStride', 1),
            'downsample': state.get('downsample', 4),
            'saveOverlays': state.get('saveOverlays', True),
            'saveProcessedVideo': state.get('saveProcessedVideo', False),
            'saveRegistered': state.get('saveRegistered', True),
            'processedDtype': state.get('processedDtype', 'float32'),
            'blankMode': blankCtx.get('blankMode', state.get('blankMode', 'early_frames')),
            'iminPath': blankCtx.get('iminPath', ''),
            'imaxPath': blankCtx.get('imaxByMag', {}).get(mag, blankCtx.get('imaxPath', '')),
            'blankSourceFiles': None,
            'skipFirstFrame': state.get('skipFirstFrame', False),
            'blankNFrames': state.get('blankNFrames', 5),
        }
        if blankCtx.get('blankPlateWells') is not None:
            matchedFiles = matchBlankPlateWellFiles(blankCtx['blankPlateWells'], wellId)
            if not matchedFiles:
                self.log.emit(f'  {wellId} ERROR: no matching well in blankFromPlate')
                return None
            params['blankSourceFiles'] = matchedFiles

        magParams = state.get('magParams', {})
        if mag and mag in magParams:
            params.update(magParams[mag])

        return pool.submit(_processOneWell, platePath, outdir, wellId, wellFiles, params)

    def _submitWholeImage(self, pool, wellId, row, outdir, plateName):
        if 'processed' not in row:
            self.log.emit(f'  {wellId} whole-image skipped: no processed TIF in index')
            return None
        return pool.submit(_wholeImageOneWell, plateName, {**row, 'well': wellId})

    def _submitTracking(self, pool, wellId, row, outdir, plateName, state):
        # Tracking reads only the binary masks (not registered_raw).
        if not row.get('masks'):
            self.log.emit(f'  {wellId} tracking skipped: no masks in index')
            return None
        m = re.match(r'^[A-P]\d+(_\d+)$', wellId)
        mag = m.group(1) if m else ''

        trackingParams = {
            'minColonyAreaPx': state.get('minColonyAreaPx', 200),
            'propRadiusPx': state.get('propRadiusPx', 25),
        }
        magParams = state.get('magParams', {})
        if mag and mag in magParams:
            mp = magParams[mag]
            if 'minColonyAreaPx' in mp:
                trackingParams['minColonyAreaPx'] = mp['minColonyAreaPx']
            if 'propRadiusPx' in mp:
                trackingParams['propRadiusPx'] = mp['propRadiusPx']

        return pool.submit(_trackOneWell, plateName, {**row, 'well': wellId}, trackingParams)

    def _submitColonyFeats(self, pool, wellId, row, outdir, plateName):
        if 'tracked_labels' not in row:
            return None
        return pool.submit(_colonyFeatsOneWell, plateName, {**row, 'well': wellId})

    def _saveIndex(self, index, outdir, plateName, platePath):
        if not index:
            return
        indexPath = os.path.join(outdir, 'index.csv')

        existing = {}
        if os.path.exists(indexPath):
            try:
                import csv as _csv
                with open(indexPath, newline='') as f:
                    for row in _csv.DictReader(f):
                        existing[row['well']] = row
            except Exception:
                pass

        newRows = {}
        for wellId, row in index.items():
            m = re.match(r'^[A-P]\d+(_\d+)$', wellId)
            mag = m.group(1) if m else ''
            fullRow = {'plate': plateName, 'plate_path': platePath, 'well': wellId, 'mag': mag}
            fullRow.update(row)
            newRows[wellId] = fullRow

        merged = {**existing, **newRows}

        allKeys = ['plate', 'plate_path', 'well', 'mag']
        extraKeys = set()
        for row in merged.values():
            extraKeys.update(row.keys())
        extraKeys -= set(allKeys)
        allKeys.extend(sorted(extraKeys))

        with open(indexPath, 'w', newline='') as f:
            writer = csv_mod.DictWriter(f, fieldnames=allKeys, extrasaction='ignore')
            writer.writeheader()
            for wellId in sorted(merged):
                writer.writerow(merged[wellId])

        self.log.emit(f'\n  Index saved: {indexPath}')


class RunTab(QWidget):
    def __init__(self, state, parent=None, beforeStart=None):
        super().__init__(parent)
        self.state = state
        self._beforeStart = beforeStart
        self._thread = None
        self._worker = None
        self._stopEvent = threading.Event()
        self._runStartTime = None
        self._buildUi()

    def _buildUi(self):
        layout = QVBoxLayout(self)

        btnRow = QHBoxLayout()
        self.startBtn = QPushButton('Start')
        self.startBtn.clicked.connect(self._start)
        btnRow.addWidget(self.startBtn)

        self.stopBtn = QPushButton('Stop')
        self.stopBtn.setEnabled(False)
        self.stopBtn.clicked.connect(self._stop)
        btnRow.addWidget(self.stopBtn)

        self.openAnalysisBtn = QPushButton('Open analysis folder')
        self.openAnalysisBtn.setToolTip(
            'Opens the <outputRoot>/analysis directory containing UMAP outputs.'
        )
        self.openAnalysisBtn.clicked.connect(self._openAnalysisFolder)
        btnRow.addWidget(self.openAnalysisBtn)

        btnRow.addStretch()
        layout.addLayout(btnRow)

        self.statusLabel = QLabel('Ready')
        layout.addWidget(self.statusLabel)

        self.progressBar = QProgressBar()
        self.progressBar.setValue(0)
        self.progressBar.setFormat('%v / %m  (%p%)')
        layout.addWidget(self.progressBar)

        self.etaLabel = QLabel('')
        self.etaLabel.setStyleSheet('color: gray; font-size: 11px;')
        layout.addWidget(self.etaLabel)

        self.logText = QTextEdit()
        self.logText.setReadOnly(True)
        layout.addWidget(self.logText, stretch=1)

    def _start(self):
        if self._beforeStart is not None:
            self._beforeStart()
        plates = self.state.get('plates', [])
        if not plates:
            self.logText.append('ERROR: No plates selected. Go to Setup tab.')
            return

        stateDict = self.state.to_dict()

        self.logText.clear()
        self._stopEvent.clear()
        self._runStartTime = time.perf_counter()

        self.startBtn.setEnabled(False)
        self.stopBtn.setEnabled(True)
        self.etaLabel.setText('')
        self.statusLabel.setText('Scanning plates…')
        self.progressBar.setValue(0)

        self._thread = QThread()
        self._worker = ProcessingWorker(stateDict, self._stopEvent)
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.overallProgress.connect(self._onOverallProgress)
        self._worker.log.connect(self._onLog)
        self._worker.finished.connect(self._onFinished)
        self._worker.error.connect(self._onError)

        self._thread.start()

    def _stop(self):
        self._stopEvent.set()
        self.logText.append('Stopping...')
        self.stopBtn.setEnabled(False)

    def _openAnalysisFolder(self):
        outputRoot = self.state.get('outputDir', '')
        if not outputRoot:
            QMessageBox.information(
                self, 'No output directory',
                'Set an output directory in the Setup tab first.'
            )
            return
        target = os.path.join(outputRoot, 'analysis')
        if not os.path.isdir(target):
            target = outputRoot  # fall back to outputRoot if analysis/ not yet made
        QDesktopServices.openUrl(QUrl.fromLocalFile(target))

    def _onOverallProgress(self, done, total, desc):
        self.progressBar.setMaximum(max(total, 1))
        self.progressBar.setValue(done)
        self.statusLabel.setText(desc)
        if done > 0 and self._runStartTime is not None:
            elapsed = time.perf_counter() - self._runStartTime
            etaSecs = elapsed / done * (total - done) if done < total else 0
            self.etaLabel.setText(
                f'Elapsed: {_fmtTime(elapsed)}  ·  ETA: {_fmtTime(etaSecs)}'
            )

    def _onLog(self, msg):
        self.logText.append(msg)
        sb = self.logText.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _onError(self, msg):
        self.logText.append(f'ERROR: {msg}')

    def _onFinished(self):
        self.startBtn.setEnabled(True)
        self.stopBtn.setEnabled(False)
        stopped = self._stopEvent.is_set()
        if stopped:
            self.logText.append('\nStopped by user.')
            self.statusLabel.setText('Stopped')
        else:
            self.logText.append('\nDone.')
            self.progressBar.setValue(self.progressBar.maximum())
            self.statusLabel.setText('Complete')
        if self._runStartTime is not None:
            elapsed = time.perf_counter() - self._runStartTime
            self.etaLabel.setText(f'Total time: {_fmtTime(elapsed)}')

        if self._thread:
            self._thread.quit()
            self._thread.wait()
            self._thread = None
            self._worker = None
