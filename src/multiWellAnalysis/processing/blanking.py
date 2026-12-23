import os
import re
import numpy as np
import tifffile

from .io_utils import readWellStack

BLANK_MODES = ('early_frames', 'blank_wells', 'external_ref', 'od_free')
DEFAULT_BLANK_NFRAMES = 5
FRAME0_MASK_WARN_FRAC = 0.02

BLANK_MODE_DESCRIPTIONS = {
    'early_frames': (
        'Averages each well\'s own first frames (number set by "Reference '
        'frames", default 5) as its blank I_0: OD = -log10(I / I_0). '
        'Exposure- and vignetting-invariant. '
        'Best for standard growth curves starting from empty wells; collapses '
        'toward 0 if mature biofilm is already present at frame 0.'
    ),
    'blank_wells': (
        'Builds a per-magnification brightfield blank (Imax) from the pixel-wise '
        'median of early frames across specified media-only control wells on the '
        'same plate. Resists single-well dust and works for mature biofilms and '
        'confluent lawns.'
    ),
    'external_ref': (
        'Uses an external brightfield blank TIFF (Imax), optional dark-field TIFF '
        '(Imin), or matching wells from a prior empty-start plate ("Blank from '
        'plate") for Beer-Lambert OD. Best for multi-session continuation runs.'
    ),
    'od_free': (
        'Computes biomass directly from masked darkness without a blank image: '
        'mean((1 - I) * mask). Works when imaging starts with mature biofilms '
        'or confluent lawns and no blank wells exist. Caveat: sensitive to '
        'illumination/exposure differences across plates or sessions (best for '
        'within-plate comparisons at fixed exposure); values are on a different '
        'scale from OD modes.'
    ),
}

_WELL_BASE_RE = re.compile(r'^([A-P]\d+)(?:_\d+)?$', re.IGNORECASE)


def parseBlankWellIds(spec):
    if not spec:
        return []
    if isinstance(spec, str):
        tokens = re.split(r'[\s,;]+', spec.strip())
    else:
        tokens = []
        for item in spec:
            tokens.extend(re.split(r'[\s,;]+', str(item).strip()))
    return [t.upper() for t in tokens if t]


def _wellBase(wellId):
    m = _WELL_BASE_RE.match(wellId)
    return m.group(1).upper() if m else wellId.upper()


def _wellMag(wellId):
    m = re.search(r'(_\d+)$', wellId)
    return m.group(1) if m else ''


def loadReferenceImage(path):
    from .analysis_main import _toBitDepthScaled
    arr = tifffile.imread(path)
    if arr.ndim == 2:
        return _toBitDepthScaled(arr)
    if arr.ndim == 3:
        # Scale before averaging so dim uint16 stacks keep exact bit-depth scaling
        scaled = _toBitDepthScaled(arr)
        axis = 0 if scaled.shape[0] <= scaled.shape[2] else 2
        return np.nanmean(scaled, axis=axis).astype(np.float32)
    raise ValueError(f'Reference image must be 2D or 3D, got {arr.shape}: {path}')


def computeEarlyFrameMean(wellFiles, nFrames=DEFAULT_BLANK_NFRAMES, skipFrames=0):
    from .analysis_main import _toBitDepthScaled
    if isinstance(wellFiles, str):
        stack = readWellStack(wellFiles, skipFrames)
    else:
        stack = readWellStack(list(wellFiles[:skipFrames + nFrames]), skipFrames)
    scaled = _toBitDepthScaled(stack)
    n = min(nFrames, scaled.shape[2])
    return np.nanmean(scaled[..., :n], axis=2).astype(np.float32)


def computeBlankFromWells(wellsDict, blankWellIds, mag=None, nFrames=DEFAULT_BLANK_NFRAMES,
                          skipFrames=0):
    targets = set(parseBlankWellIds(blankWellIds))
    if not targets:
        raise ValueError('blank_wells mode requires at least one well ID')

    matched = []
    for wellId, files in wellsDict.items():
        if mag is not None and _wellMag(wellId) != mag:
            continue
        if wellId.upper() in targets or _wellBase(wellId) in targets:
            matched.append((wellId, files))

    if not matched:
        magNote = f' for mag {mag}' if mag else ''
        raise ValueError(f'No blank wells matching {sorted(targets)} found{magNote}')

    perWell = [computeEarlyFrameMean(files, nFrames=nFrames, skipFrames=skipFrames)
               for _, files in matched]
    shapes = {img.shape for img in perWell}
    if len(shapes) != 1:
        raise ValueError(f'Blank well image shapes disagree: {shapes}')

    # Pixel-wise median across blank wells resists single-well dust or debris
    blank = np.nanmedian(np.stack(perWell, axis=2), axis=2).astype(np.float32)
    return blank, [w for w, _ in matched]


def matchBlankPlateWellFiles(blankWellsDict, wellId):
    if wellId in blankWellsDict:
        return blankWellsDict[wellId]
    targetBase = _wellBase(wellId)
    baseMatches = [
        files for w, files in blankWellsDict.items() if _wellBase(w) == targetBase
    ]
    if len(baseMatches) == 1:
        return baseMatches[0]
    return None


def saveBlankReference(blank, outdir, mag=''):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f'_blank_ref{mag}.tif')
    tifffile.imwrite(path, blank.astype(np.float32, copy=False))
    return path
