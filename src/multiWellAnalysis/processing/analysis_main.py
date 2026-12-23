# analysis_main.py

import os
import re
import warnings
import numpy as np
import cv2

from .io_utils import saveStack, dropLeadingFrames
from .preprocessing import normalizeLocalContrast, normalizeLocalContrastOutput
from .segmentation import computeMaskInplace, dustCorrectInplace
from .registration import registerStackNormblur, registrationPath, saveRegistration
from .overlay import writeOverlayVideo, writeProcessedVideo
from .blanking import FRAME0_MASK_WARN_FRAC, DEFAULT_BLANK_NFRAMES


from typing import Optional

def _toBitDepthScaled(arr):
    """Cast to float32 in [0, 1] using bit-depth-aware scaling.

    Integer dtype → divide by the dtype's full-scale.
    Float dtype with max > 1.5 → infer bit depth (255 vs 65535) and divide.
    Float dtype already in [0, 1] → return as float32 unchanged.
    Empty / None → returned as-is.
    """
    if arr is None:
        return None
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    arr = arr.astype(np.float32, copy=False)
    amax = float(arr.max()) if arr.size else 0.0
    if amax > 1.5:
        bitDepthScale = 255.0 if amax <= 255.0 else 65535.0
        return arr / bitDepthScale
    return arr


def cropStack(imgStack):
    h, w = imgStack.shape[:2]
    if not (np.isnan(imgStack[0, 0, :]).any() or
            np.isnan(imgStack[-1, -1, :]).any() or
            np.isnan(imgStack[0, -1, :]).any() or
            np.isnan(imgStack[-1, 0, :]).any()):
        return imgStack, (0, h, 0, w)

    mask = ~np.any(np.isnan(imgStack), axis=2)
    maskI = np.any(mask, axis=1)
    maskJ = np.any(mask, axis=0)
    i1, i2 = np.where(maskI)[0][[0, -1]]
    j1, j2 = np.where(maskJ)[0][[0, -1]]
    cropped = imgStack[i1:i2 + 1, j1:j2 + 1, :]
    return cropped, (i1, i2 + 1, j1, j2 + 1)


def frameIndexFromFilename(path):
    m = re.search(r'_(\d+)\.tif$', os.path.basename(path))
    if m is None:
        raise ValueError(f'Cannot extract frame index from {path}')
    return int(m.group(1))


def timelapseProcessing(
    images,
    blockDiameter,
    ntimepoints,
    shiftThresh,
    fixedThresh,
    dustCorrection,
    outdir,
    filename,
    imageRecords,
    Imin: Optional[np.ndarray] = None,
    Imax: Optional[np.ndarray] = None,
    fftStride=1,
    downsample=2,
    skipOverlay=False,
    saveProcessedVideo=False,
    saveRegistered=True,
    processedDtype='float32',
    label=None,
    workers=4,
    progressFn=None,
    sourceFiles=None,
    blankMode='early_frames',
    diagnostics=None,
    blankNFrames=DEFAULT_BLANK_NFRAMES,
    skipFrames=0,
):
    """Process one well's (H, W, T) stack.

    blankNFrames: leading frames averaged as the early_frames blank.
    skipFrames: leading frames dropped before anything else (e.g. 1 to exclude a
    condensation-affected first image). Every output, including frame numbers,
    then starts at the first kept frame. `images`, `ntimepoints` and
    `sourceFiles` still describe the full series.
    """
    processedDir = os.path.join(outdir, 'processedImages')
    os.makedirs(processedDir, exist_ok=True)

    if ntimepoints != images.shape[2]:
        raise ValueError(
            f'ntimepoints ({ntimepoints}) does not match images shape ({images.shape})'
        )

    if blankNFrames < 1:
        raise ValueError(f'blankNFrames must be >= 1, got {blankNFrames}')
    images = dropLeadingFrames(images, skipFrames)
    ntimepoints = images.shape[2]

    def _registerImage(kind, path):
        if imageRecords is not None:
            imageRecords.append({
                'Well': filename,
                'Type': kind,
                'Path': os.path.abspath(path)
            })

    def _progress(msg):
        if progressFn is not None:
            progressFn(msg)

    # Bit-depth-aware scaling: every input (images, Imin, Imax) goes onto a
    # shared [0, 1] photometric axis based on the originating bit depth, not
    # each stack's own max. This is what makes cross-well intensity features
    # and OD math comparable across wells/plates/sessions.
    images = _toBitDepthScaled(images)
    Imin = _toBitDepthScaled(Imin)
    Imax = _toBitDepthScaled(Imax)

    sigma = 2.0
    normBlur = np.empty(images.shape, dtype=np.float32)

    for t in range(ntimepoints):
        _progress(f'Normalizing frame {t+1}/{ntimepoints}')
        r = normalizeLocalContrast(images[..., t], blockDiameter)
        normBlur[..., t] = cv2.GaussianBlur(
            r, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT
        )

    _progress('Registering stack...')

    registeredNorm, registeredRaw, shiftsArray = registerStackNormblur(
        normBlur,
        images,
        shiftThresh,
        fftStride=fftStride,
        downsample=downsample,
        workers=workers,
    )

    _progress('Cropping + computing masks...')

    processedStack, cropIndices = cropStack(registeredNorm)

    rowMin, rowMax, colMin, colMax = cropIndices
    rawCropped = registeredRaw[rowMin:rowMax, colMin:colMax, :]

    # Always written (~500 bytes): shifts + crop box are the whole registration,
    # so `registration.rebuildRegisteredRaw` can recreate rawCropped from the raw
    # TIFFs (`sourceFiles`) when `_registered_raw.tif` was not saved.
    saveRegistration(
        registrationPath(processedDir, filename),
        shiftsArray, cropIndices, images.shape[:2],
        shiftThresh=shiftThresh, fftStride=fftStride, downsample=downsample,
        sourceFiles=sourceFiles, skipFrames=skipFrames,
    )
    for name, ref in (('Imin', Imin), ('Imax', Imax)):
        if ref is not None and ref.shape[:2] != images.shape[:2]:
            raise ValueError(
                f'{name} shape {ref.shape[:2]} does not match stack shape {images.shape[:2]}'
            )

    if Imin is not None:
        Imin = Imin[rowMin:rowMax, colMin:colMax]
    if Imax is not None:
        Imax = Imax[rowMin:rowMax, colMin:colMax]

    masks = np.zeros(processedStack.shape, dtype=bool)
    computeMaskInplace(processedStack, masks, fixedThresh)

    # Measure frame-0 coverage before dust correction can erase pre-existing biofilm
    frame0MaskFrac = float(np.mean(masks[..., 0]))
    blankWarn = None
    if Imax is None and blankMode != 'od_free' and frame0MaskFrac > FRAME0_MASK_WARN_FRAC:
        blankWarn = (
            f'{filename}: frame 0 is {frame0MaskFrac:.1%} masked under '
            f'blankMode={blankMode}; early-frame OD may collapse toward 0 '
            f'(consider blankMode=blank_wells, external_ref, or od_free)'
        )
        warnings.warn(blankWarn, UserWarning, stacklevel=2)

    if dustCorrection:
        dustCorrectInplace(masks)

    biomass = np.zeros(ntimepoints, dtype=np.float64)
    odMean = None

    if blankMode == 'od_free' and Imax is None and Imin is None:
        # OD-free intensity darkness: mean((1 - I_t) * mask).
        biomass = np.nanmean((1.0 - rawCropped) * masks, axis=(0, 1))
        odMean = None
    elif Imax is not None:
        i0 = Imin[..., np.newaxis] if Imin is not None else 0.0
        denom = np.maximum(Imax[..., np.newaxis] - i0, 1e-6)
        OD = -np.log10(np.clip((rawCropped - i0) / denom, 1e-6, None))
        biomass = np.nanmean(OD * masks, axis=(0, 1))
        odMean = biomass.copy()
    elif Imin is not None:
        denom = np.maximum(rawCropped[..., 0:1] - Imin[..., np.newaxis], 1e-6)
        OD = -np.log10(np.clip((rawCropped - Imin[..., np.newaxis]) / denom, 1e-6, None))
        biomass = np.nanmean(OD * masks, axis=(0, 1))
        odMean = biomass.copy()
    else:
        nBlank = min(blankNFrames, rawCropped.shape[2])
        blank = np.maximum(np.nanmean(rawCropped[..., :nBlank], axis=2, keepdims=True), 1e-6)
        OD = -np.log10(np.clip(rawCropped / blank, 1e-6, None))
        biomass = np.nanmean(OD * masks, axis=(0, 1))
        odMean = biomass.copy()

    if diagnostics is not None:
        diagnostics['blankMode'] = blankMode
        diagnostics['frame0MaskFrac'] = frame0MaskFrac
        diagnostics['blankWarning'] = blankWarn or ''

    _progress('Saving outputs...')

    # Display rendering: FIXED fpMean = 0.5 — the sole render. The per-stack
    # adaptive fpMean was retired: it drifts well-to-well / batch-to-batch and is
    # unsafe for cross-batch feature/embedding comparison. `_processed.tif` IS this
    # fixed render (the separate adaptive render and the `_fpHalf` suffix are gone).
    # The local-contrast subtraction carries
    # all the biological signal; fpMean only sets the uniform background gray. Use
    # the version stamp (run_params.json) to tell fixed (new) from adaptive (old)
    # `_processed.tif`. See ISSUES.md "fpMean policy".
    displayStack = np.clip(
        normalizeLocalContrastOutput(rawCropped, blockDiameter, 0.5),
        0.0, 1.0,
    )
    saveStack(displayStack, processedDir, f"{filename}_processed", dtype=processedDtype)

    # `_registered_raw.tif` is registered raw intensity. No pipeline stage reads
    # it: biomass and the display render use the in-memory rawCropped, tracking
    # uses the masks, whole-image / colony features use _processed.tif. It is
    # kept (by default) for overlay regeneration (scripts/regenOverlays*.py) and
    # any later raw-intensity / OD rework. It is also the single largest output
    # (same size as _processed.tif, ~374 MiB/well at 25x1992^2 float32), so
    # skipping it roughly halves write volume.
    if saveRegistered:
        saveStack(rawCropped, processedDir, f"{filename}_registered_raw")

    npzPath = os.path.join(processedDir, f'{filename}_masks.npz')
    np.savez_compressed(npzPath, masks=masks)
    _registerImage('masks', npzPath)

    if not skipOverlay:
        overlayPath = os.path.join(processedDir, f'{filename}_overlay.mp4')
        writeOverlayVideo(displayStack, masks, overlayPath, label=label)
        _registerImage('overlay_mp4', overlayPath)

    if saveProcessedVideo:
        processedVideoPath = os.path.join(processedDir, f'{filename}_processed.mp4')
        writeProcessedVideo(displayStack, processedVideoPath, label=label)
        _registerImage('processed_mp4', processedVideoPath)

    return masks, biomass, odMean
