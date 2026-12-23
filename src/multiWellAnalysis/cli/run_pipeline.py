#!/usr/bin/env python3
"""Headless driver for the full processing pipeline (HPC / no-GUI servers).

Runs the *same* pipeline the GUI Run tab runs — `ProcessingWorker` in
`gui/tabs/run.py` — without a display or event loop. The worker takes a plain
state dict plus a `threading.Event`, and emits `log`/`overallProgress` Qt
signals; here we connect those to stdout and call `worker.run()` directly on
the main thread (the worker fans out per-well work via ProcessPoolExecutor, so
no QThread is needed). This deliberately reuses the canonical worker rather
than `processing/batch_runner.py`, which is a simpler, divergent path that does
not produce tracking / colony / whole-image features, master CSVs, or UMAPs.

Usage:
    # From a GUI-saved config, overriding output + workers for the cluster:
    biofilm-processing-run experiment_config.json \
        --output-dir /scratch/$USER/run1 --workers 40

    # Fully from flags, no config file:
    biofilm-processing-run \
        --plates /data/plateA /data/plateB \
        --output-dir /scratch/$USER/run1 \
        --mag _03 --workers 40 \
        --whole-image --colony-tracking --colony-feats

`config` is an experiment_config.json saved from the GUI (File > Save). Any
flag overrides the corresponding config value; flags left unset fall back to
the config (or to GUI defaults when no config is given). `--plates` and
`--output-dir` are required either via the config or on the command line.
"""

# Thread-limiting + headless Qt must be set before numpy / PySide6 import, so
# the per-process BLAS pools don't oversubscribe cores under ProcessPoolExecutor
# and Qt never tries to open a display.
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import sys
import json
import signal
import argparse
import threading

from ..gui.state import DEFAULTS
from ..gui.tabs.run import ProcessingWorker
from ..processing.helpers import roundOdd, limitThreads

# Keys carried from a saved config even though they are not in DEFAULTS.
# AppState.from_dict() drops these on load, so the GUI re-picks them each
# session; headless we must preserve them from the raw JSON instead.
_EXTRA_KEYS = ('outputDir', 'plates')


def buildState(configPath, overrides):
    """Build the worker state dict: DEFAULTS < config file < CLI overrides.

    overrides is a {stateKey: value} dict where None means "not specified".
    """
    from ..processing.blanking import parseBlankWellIds

    state = dict(DEFAULTS)

    raw = {}
    if configPath:
        with open(configPath, 'r') as f:
            raw = json.load(f)
        for k, v in raw.items():
            if k in DEFAULTS or k in _EXTRA_KEYS:
                state[k] = v

    for k, v in overrides.items():
        if v is not None:
            state[k] = v

    if overrides.get('blankMode') is None:
        if overrides.get('blankWells'):
            state['blankMode'] = 'blank_wells'
        elif overrides.get('imaxPath') or overrides.get('blankFromPlate'):
            state['blankMode'] = 'external_ref'

    state['blankWells'] = parseBlankWellIds(state.get('blankWells'))

    # Auto-disable dustCorrection when switching into a non-early_frames mode unless explicitly set
    priorMode = raw.get('blankMode', 'early_frames') if configPath else 'early_frames'
    if (
        state.get('blankMode', 'early_frames') != 'early_frames'
        and priorMode == 'early_frames'
        and overrides.get('dustCorrection') is None
    ):
        state['dustCorrection'] = False

    return state


def runHeadless(state, logFn=print, progressFn=None, stopEvent=None):
    """Run the pipeline to completion. Returns 0 on success, non-zero on error.

    Reuses ProcessingWorker verbatim: connect its signals, call run().
    """
    stopEvent = stopEvent or threading.Event()
    worker = ProcessingWorker(state, stopEvent)

    errBox = {'msg': None}

    worker.log.connect(logFn)
    if progressFn is not None:
        worker.overallProgress.connect(progressFn)
    worker.error.connect(lambda m: errBox.__setitem__('msg', m))

    # SIGINT (Ctrl-C) and SIGTERM (SLURM scancel) → cooperative cancel; the
    # worker checks stopEvent between wells and stages and exits cleanly.
    def _onSignal(signum, frame):
        logFn(f'\nReceived signal {signum} — finishing current well then stopping…')
        stopEvent.set()

    prevInt = signal.signal(signal.SIGINT, _onSignal)
    prevTerm = signal.signal(signal.SIGTERM, _onSignal)
    try:
        worker.run()
    finally:
        signal.signal(signal.SIGINT, prevInt)
        signal.signal(signal.SIGTERM, prevTerm)

    if errBox['msg']:
        logFn(f'ERROR: {errBox["msg"]}')
        return 1
    if stopEvent.is_set():
        return 130
    return 0


def _makeProgressPrinter():
    """Print overall progress, deduped, so it doesn't drown the log."""
    last = {'line': None}

    def _print(done, total, desc):
        line = f'  [progress] {done}/{total}  {desc}'
        if line != last['line']:
            print(line, flush=True)
            last['line'] = line

    return _print


def buildParser():
    p = argparse.ArgumentParser(
        prog='biofilm-processing-run',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('config', nargs='?', default=None,
                   help='experiment_config.json saved from the GUI (optional). '
                        'Flags below override its values.')

    # Inputs / outputs (required via config or flags)
    p.add_argument('--plates', nargs='+', default=None,
                   help='One or more plate directories (or drawer dirs).')
    p.add_argument('--output-dir', dest='outputDir', default=None,
                   help='Output root. Required unless --in-place is given or '
                        'outputDir is set in the config.')
    p.add_argument('--in-place', dest='inPlace', action='store_true',
                   help='Write processedImages/ and numericalData/ directly inside '
                        'each raw plate directory (requires writable raw directories; '
                        'mutually exclusive with --output-dir).')
    p.add_argument('--mag', dest='magnification', default=None,
                   help="Magnification suffix to process, e.g. _03, or 'all'.")
    p.add_argument('--workers', type=int, default=None,
                   help='Parallel workers (hard-capped at 75%% of cores).')

    # Stages (tri-state: unset = use config/default)
    p.add_argument('--whole-image', dest='wholeImageFeats',
                   action=argparse.BooleanOptionalAction, default=None,
                   help='Whole-image texture/intensity features.')
    p.add_argument('--colony-tracking', dest='colonyTracking',
                   action=argparse.BooleanOptionalAction, default=None,
                   help='Colony tracking (seeded label propagation).')
    p.add_argument('--colony-feats', dest='colonyFeats',
                   action=argparse.BooleanOptionalAction, default=None,
                   help='Per-colony features (implies tracking).')
    p.add_argument('--overlays', dest='saveOverlays',
                   action=argparse.BooleanOptionalAction, default=None,
                   help='Write mask-overlay MP4s.')
    p.add_argument('--processed-video', dest='saveProcessedVideo',
                   action=argparse.BooleanOptionalAction, default=None,
                   help='Write grayscale processed-stack MP4s (no mask overlay).')
    p.add_argument('--save-registered', dest='saveRegistered',
                   action=argparse.BooleanOptionalAction, default=None,
                   help='Write <well>_registered_raw.tif (default on). '
                        '--no-save-registered roughly halves write volume; '
                        'no pipeline stage reads it (tracking uses the masks, '
                        'features use _processed.tif), but overlay regeneration '
                        '(regenOverlays.py) and any raw-intensity rework do.')
    p.add_argument('--processed-dtype', dest='processedDtype',
                   choices=['float32', 'uint16'], default=None,
                   help='Storage of <well>_processed.tif: float32 (default, '
                        'uncompressed) or uint16 (round(v*65535), deflate; ~2.45x '
                        'smaller, max error 7.6e-6, whole-image features identical). '
                        'All readers use io_utils.loadProcessedStack.')
    p.add_argument('--umap-static', dest='umapStatic',
                   action=argparse.BooleanOptionalAction, default=None,
                   help='Generate static UMAP PNGs (needs the .[umap] extra).')
    p.add_argument('--umap-interactive', dest='umapInteractive',
                   action=argparse.BooleanOptionalAction, default=None,
                   help='Generate the interactive UMAP HTML viewer.')
    p.add_argument('--umap-column', dest='umapColumnName', default=None,
                   help='Layout CSV column to color UMAP points by.')

    # Processing params
    p.add_argument('--block-diam', dest='blockDiam', type=int, default=None,
                   help='Local-contrast kernel (rounded to odd).')
    p.add_argument('--fixed-thresh', dest='fixedThresh', type=float, default=None,
                   help='Binary mask threshold on the normalized image.')
    p.add_argument('--shift-thresh', dest='shiftThresh', type=int, default=None,
                   help='Max registration shift (px).')
    p.add_argument('--fft-stride', dest='fftStride', type=int, default=None,
                   help='Registration keyframe step (1 = every frame).')
    p.add_argument('--downsample', dest='downsample', type=int, default=None,
                   help='FFT downsample factor.')
    p.add_argument('--dust-correction', dest='dustCorrection',
                   action=argparse.BooleanOptionalAction, default=None,
                   help='Remove persistent bright artifacts.')
    p.add_argument('--blank-mode', dest='blankMode',
                   choices=['early_frames', 'blank_wells', 'external_ref', 'od_free'], default=None,
                   help='Biomass / OD blanking mode: early_frames (default), '
                        'blank_wells, external_ref, or od_free (mean((1-I)*mask)).')
    p.add_argument('--blank-wells', dest='blankWells', nargs='+', default=None,
                   help='Media-only well IDs for blank_wells mode (e.g. A1 H12).')
    p.add_argument('--imax', dest='imaxPath', default=None,
                   help='Brightfield blank TIFF for external_ref mode.')
    p.add_argument('--imin', dest='iminPath', default=None,
                   help='Optional dark-field TIFF.')
    p.add_argument('--blank-from-plate', dest='blankFromPlate', default=None,
                   help='Prior-session plate dir supplying per-well early-frame blanks.')
    p.add_argument('--skip-first-frame', dest='skipFirstFrame',
                   action=argparse.BooleanOptionalAction, default=None,
                   help='Exclude the first image of every well (e.g. condensation). '
                        'Frame 0 in all outputs is then the second image.')
    p.add_argument('--blank-frames', dest='blankNFrames', type=int, default=None,
                   help='Leading frames averaged as the OD reference (default 5), '
                        'counted after --skip-first-frame. Not used by od_free or --imax.')
    p.add_argument('--min-colony-area', dest='minColonyAreaPx', type=int, default=None,
                   help='Min connected-component area to label a colony (px).')
    p.add_argument('--prop-radius', dest='propRadiusPx', type=int, default=None,
                   help='Label-propagation effective radius (px).')
    p.add_argument('--px-to-um', dest='pxToUm', type=float, default=None,
                   help='Manual microns-per-pixel override for colony features when '
                        'TIFF metadata is absent (default: auto-detect, else pixel units _px/_px2).')
    p.add_argument('--objective', dest='objective', type=int, default=None,
                   help='Optional manual objective magnification (e.g. 4, 10, 20) for '
                        'labelling outputs when TIFF metadata lacks objective info.')

    # NAS mirror
    p.add_argument('--nas-mirror-dir', dest='nasMirrorDir', default=None,
                   help='Mirror each plate to this dir then delete local copy; '
                        'enables NAS mirror mode.')
    p.add_argument('--nas-lean', dest='nasMirrorLean',
                   action=argparse.BooleanOptionalAction, default=None,
                   help='Lean NAS mirror: skip large intermediates '
                        '(registered_raw.tif, masks.npz, trackedLabels.npz). '
                        'Roughly halves NAS footprint; NAS copy cannot re-run '
                        'tracking / colony features.')

    p.add_argument('--no-progress', action='store_true',
                   help='Suppress the deduped progress lines (log only).')
    return p


def main(argv=None):
    args = buildParser().parse_args(argv)
    limitThreads()   # the driver process too: one compute thread, like the pool workers

    overrides = {
        'plates':          args.plates,
        'outputDir':       args.outputDir,
        'magnification':   args.magnification,
        'workers':         args.workers,
        'wholeImageFeats': args.wholeImageFeats,
        'colonyTracking':  args.colonyTracking,
        'colonyFeats':     args.colonyFeats,
        'saveOverlays':    args.saveOverlays,
        'saveProcessedVideo': args.saveProcessedVideo,
        'saveRegistered':  args.saveRegistered,
        'processedDtype':  args.processedDtype,
        'umapStatic':      args.umapStatic,
        'umapInteractive': args.umapInteractive,
        'umapColumnName':  args.umapColumnName,
        'blockDiam':       roundOdd(args.blockDiam) if args.blockDiam else None,
        'fixedThresh':     args.fixedThresh,
        'shiftThresh':     args.shiftThresh,
        'fftStride':       args.fftStride,
        'downsample':      args.downsample,
        'dustCorrection':  args.dustCorrection,
        'blankMode':       args.blankMode,
        'blankWells':      args.blankWells,
        'imaxPath':        args.imaxPath,
        'iminPath':        args.iminPath,
        'blankFromPlate':  args.blankFromPlate,
        'skipFirstFrame':  args.skipFirstFrame,
        'blankNFrames':    args.blankNFrames,
        'minColonyAreaPx': args.minColonyAreaPx,
        'propRadiusPx':    args.propRadiusPx,
        'pxToUm':          args.pxToUm,
        'nasMirrorDir':    args.nasMirrorDir,
        'nasMirrorEnabled': True if args.nasMirrorDir else None,
        'nasMirrorLean':   args.nasMirrorLean,
    }

    if args.inPlace and args.outputDir:
        print('ERROR: --in-place and --output-dir cannot be used together.',
              file=sys.stderr)
        return 2

    state = buildState(args.config, overrides)
    if args.inPlace:
        state['outputDir'] = ''

    if state.get('pxToUm') is not None and float(state['pxToUm']) <= 0:
        print(f'ERROR: --px-to-um must be positive, got {state["pxToUm"]!r}', file=sys.stderr)
        return 2

    if int(state.get('blankNFrames', 5)) < 1:
        print(f'ERROR: --blank-frames must be >= 1, got {state["blankNFrames"]!r}', file=sys.stderr)
        return 2

    plates = state.get('plates') or []
    if not plates:
        print('ERROR: no plates given. Pass --plates or a config that lists '
              'them.', file=sys.stderr)
        return 2
    if not args.inPlace and not (state.get('outputDir') or '').strip():
        print('ERROR: no output dir. Pass --output-dir, --in-place, or set '
              'outputDir in the config.', file=sys.stderr)
        return 2

    print(f'Plates ({len(plates)}):')
    for pth in plates:
        print(f'   {pth}')
    print(f'Output:        {state["outputDir"] or "<in-place inside each plate dir>"}')
    print(f'Magnification: {state.get("magnification", "all")}')
    print(f'Workers:       {state.get("workers")}')
    print(f'Blank mode:    {state.get("blankMode", "early_frames")} '
          f'({state.get("blankNFrames", 5)} reference frames)')
    if state.get('blankMode') != 'early_frames' and args.dustCorrection is None:
        print('Note:          dustCorrection auto-disabled for non-early_frames blanking '
              '(pass --dust-correction to override)')
    print()

    progressFn = None if args.no_progress else _makeProgressPrinter()
    rc = runHeadless(state, logFn=lambda m: print(m, flush=True),
                     progressFn=progressFn)
    print(f'\nExit code: {rc}')
    return rc


if __name__ == '__main__':
    sys.exit(main())
