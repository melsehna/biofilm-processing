import json
import os
import warnings

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pandas as pd
import pytest
import tifffile


def _makeBiofilmStack(H=128, W=128, T=6, bgVal=0.8, colonyVal=0.4, startFrame=0, darkOffset=0.0):
    stack = np.full((H, W, T), darkOffset + bgVal, dtype=np.float32)
    stack[32:96, 32:96, startFrame:] = darkOffset + colonyVal
    return np.clip(stack, 0.0, 1.0)


def _writeWellTifs(plateDir, wellId, stackFloat):
    plateDir.mkdir(parents=True, exist_ok=True)
    for t in range(stackFloat.shape[2]):
        u16 = np.round(np.clip(stackFloat[..., t], 0.0, 1.0) * 65535).astype(np.uint16)
        tifffile.imwrite(
            str(plateDir / f'{wellId}_1_1_Bright Field_{t + 1:03d}.tif'),
            u16,
        )


def test_early_frames_warns_and_collapses_on_non_empty_frame0(tmp_path):
    from multiWellAnalysis.processing.analysis_main import timelapseProcessing

    stack = _makeBiofilmStack(startFrame=0)
    diag = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _, biomass, _ = timelapseProcessing(
            images=stack, blockDiameter=31, ntimepoints=stack.shape[2],
            shiftThresh=50, fixedThresh=0.04, dustCorrection=False,
            outdir=str(tmp_path), filename='B1_02', imageRecords=None,
            downsample=1, skipOverlay=True, saveRegistered=False,
            workers=1, blankMode='early_frames', diagnostics=diag,
        )

    assert any('frame 0' in str(w.message) for w in caught)
    assert diag['frame0MaskFrac'] > 0.1
    assert 'frame 0' in diag['blankWarning']
    assert np.allclose(biomass, 0.0, atol=1e-4)


def test_imax_without_imin_recovers_exposure_invariant_od(tmp_path):
    from multiWellAnalysis.processing.analysis_main import timelapseProcessing

    stack1 = _makeBiofilmStack(bgVal=0.8, colonyVal=0.4, startFrame=0)
    imax1 = np.full(stack1.shape[:2], 0.8, dtype=np.float32)

    # Half exposure: both image and Imax scale by 0.5, OD must match
    stack2 = _makeBiofilmStack(bgVal=0.4, colonyVal=0.2, startFrame=0)
    imax2 = np.full(stack2.shape[:2], 0.4, dtype=np.float32)

    diag1 = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        masks1, bio1, _ = timelapseProcessing(
            images=stack1, blockDiameter=31, ntimepoints=stack1.shape[2],
            shiftThresh=50, fixedThresh=0.04, dustCorrection=False,
            outdir=str(tmp_path / 'r1'), filename='B1_02', imageRecords=None,
            Imax=imax1, downsample=1, skipOverlay=True, saveRegistered=False,
            workers=1, blankMode='external_ref', diagnostics=diag1,
        )
    assert not any('frame 0' in str(w.message) for w in caught)
    assert diag1['blankWarning'] == ''

    masks2, bio2, _ = timelapseProcessing(
        images=stack2, blockDiameter=31, ntimepoints=stack2.shape[2],
        shiftThresh=50, fixedThresh=0.02, dustCorrection=False,
        outdir=str(tmp_path / 'r2'), filename='B1_02', imageRecords=None,
        Imax=imax2, downsample=1, skipOverlay=True, saveRegistered=False,
        workers=1, blankMode='external_ref',
    )

    expectedOd = -np.log10(0.4 / 0.8)
    assert bio1[0] == pytest.approx(expectedOd * masks1[..., 0].mean(), rel=0.05)
    assert bio2[0] == pytest.approx(expectedOd * masks2[..., 0].mean(), rel=0.05)


def test_imin_and_imax_cancel_dark_offset(tmp_path):
    from multiWellAnalysis.processing.analysis_main import timelapseProcessing

    stack = _makeBiofilmStack(bgVal=0.7, colonyVal=0.35, startFrame=0, darkOffset=0.1)
    imin = np.full(stack.shape[:2], 0.1, dtype=np.float32)
    imax = np.full(stack.shape[:2], 0.8, dtype=np.float32)

    masks, bio, _ = timelapseProcessing(
        images=stack, blockDiameter=31, ntimepoints=stack.shape[2],
        shiftThresh=50, fixedThresh=0.04, dustCorrection=False,
        outdir=str(tmp_path), filename='B1_02', imageRecords=None,
        Imin=imin, Imax=imax, downsample=1, skipOverlay=True, saveRegistered=False,
        workers=1, blankMode='external_ref',
    )
    expectedOd = -np.log10(0.35 / 0.7)
    assert bio[0] == pytest.approx(expectedOd * masks[..., 0].mean(), rel=0.05)


def test_reference_shape_mismatch_raises(tmp_path):
    from multiWellAnalysis.processing.analysis_main import timelapseProcessing

    stack = _makeBiofilmStack(H=64, W=64, T=4)
    badImax = np.full((32, 32), 0.8, dtype=np.float32)
    with pytest.raises(ValueError, match='Imax shape'):
        timelapseProcessing(
            images=stack, blockDiameter=15, ntimepoints=4,
            shiftThresh=50, fixedThresh=0.04, dustCorrection=False,
            outdir=str(tmp_path), filename='B1_02', imageRecords=None,
            Imax=badImax, downsample=1, skipOverlay=True, saveRegistered=False,
            workers=1,
        )


def test_blank_wells_headless_end_to_end(tmp_path):
    from multiWellAnalysis.cli.run_pipeline import buildState, runHeadless

    plateDir = tmp_path / 'plate1'
    outDir = tmp_path / 'out'
    bgClean = np.full((128, 128, 6), 0.8, dtype=np.float32)
    bgDusty = bgClean.copy()
    bgDusty[50:56, 50:56, :] = 0.1  # single-well speck rejected by median across 3 blanks
    bioStack = _makeBiofilmStack(bgVal=0.8, colonyVal=0.4, startFrame=0)

    _writeWellTifs(plateDir, 'A1_02', bgClean)
    _writeWellTifs(plateDir, 'A2_02', bgClean)
    _writeWellTifs(plateDir, 'A3_02', bgDusty)
    _writeWellTifs(plateDir, 'B1_02', bioStack)

    state = buildState(None, {
        'plates': [str(plateDir)],
        'outputDir': str(outDir),
        'workers': 1,
        'blockDiam': 31,
        'fixedThresh': 0.04,
        'downsample': 1,
        'saveOverlays': False,
        'saveRegistered': False,
        'blankWells': ['A1', 'A2', 'A3'],
    })
    assert state['blankMode'] == 'blank_wells'
    assert state['dustCorrection'] is False

    logs = []
    rc = runHeadless(state, logFn=logs.append)
    assert rc == 0, '\n'.join(logs)

    procDir = outDir / 'plate1' / 'processedImages'
    assert (procDir / '_blank_ref_02.tif').exists()
    rp = json.loads((procDir / 'run_params.json').read_text())
    assert rp['blankMode'] == 'blank_wells'
    assert rp['blankWells'] == ['A1', 'A2', 'A3']

    bdf = pd.read_csv(procDir / 'B1_02_biomass.csv')
    assert bdf['biomass'].iloc[0] > 0.05
    idx = pd.read_csv(procDir / 'index.csv')
    assert 'frame0_mask_frac' in idx.columns


def test_blank_from_plate_headless_end_to_end(tmp_path):
    from multiWellAnalysis.cli.run_pipeline import buildState, runHeadless

    sess1 = tmp_path / 'session1'
    sess2 = tmp_path / 'session2'
    outDir = tmp_path / 'out'

    _writeWellTifs(sess1, 'B1_02', np.full((128, 128, 6), 0.8, dtype=np.float32))
    _writeWellTifs(sess2, 'B1_02', _makeBiofilmStack(bgVal=0.8, colonyVal=0.4, startFrame=0))

    state = buildState(None, {
        'plates': [str(sess2)],
        'outputDir': str(outDir),
        'workers': 1,
        'blockDiam': 31,
        'fixedThresh': 0.04,
        'downsample': 1,
        'saveOverlays': False,
        'saveRegistered': False,
        'blankFromPlate': str(sess1),
    })
    assert state['blankMode'] == 'external_ref'
    assert state['dustCorrection'] is False

    logs = []
    rc = runHeadless(state, logFn=logs.append)
    assert rc == 0, '\n'.join(logs)

    bdf = pd.read_csv(outDir / 'session2' / 'processedImages' / 'B1_02_biomass.csv')
    assert bdf['biomass'].iloc[0] > 0.05


def test_cli_blank_flags_and_dust_guard():
    from multiWellAnalysis.cli.run_pipeline import buildParser, buildState

    p = buildParser()
    # --blank-wells infers blank_wells and auto-disables dustCorrection
    args = p.parse_args(['--plates', '/p', '--output-dir', '/o', '--blank-wells', 'a1', 'h12'])
    s = buildState(None, {
        'blankMode': args.blankMode,
        'blankWells': args.blankWells,
        'dustCorrection': args.dustCorrection,
    })
    assert s['blankMode'] == 'blank_wells'
    assert s['blankWells'] == ['A1', 'H12']
    assert s['dustCorrection'] is False

    # explicit --dust-correction overrides the guard
    args2 = p.parse_args([
        '--plates', '/p', '--output-dir', '/o',
        '--blank-wells', 'A1', '--dust-correction',
    ])
    s2 = buildState(None, {
        'blankMode': args2.blankMode,
        'blankWells': args2.blankWells,
        'dustCorrection': args2.dustCorrection,
    })
    assert s2['dustCorrection'] is True

    # --imax infers external_ref
    args3 = p.parse_args(['--plates', '/p', '--output-dir', '/o', '--imax', '/ref.tif'])
    s3 = buildState(None, {
        'blankMode': args3.blankMode,
        'imaxPath': args3.imaxPath,
        'dustCorrection': args3.dustCorrection,
    })
    assert s3['blankMode'] == 'external_ref'
    assert s3['dustCorrection'] is False


def test_params_match_legacy_resume_compatibility():
    from multiWellAnalysis.gui.tabs.run import _extractRunParams, _paramsMatch
    from multiWellAnalysis.gui.state import DEFAULTS

    legacySaved = {
        'blockDiam': 101, 'fixedThresh': 0.04, 'dustCorrection': True,
        'shiftThresh': 50, 'fftStride': 1, 'downsample': 4,
        'magnification': 'all', 'magParams': {},
    }
    assert _paramsMatch(legacySaved, _extractRunParams(dict(DEFAULTS)))

    changed = {**DEFAULTS, 'blankMode': 'blank_wells', 'blankWells': ['A1']}
    assert not _paramsMatch(legacySaved, _extractRunParams(changed))


def test_parameters_tab_blank_mode_ui_and_dust_guard():
    from PySide6.QtWidgets import QApplication
    from multiWellAnalysis.gui.state import AppState
    from multiWellAnalysis.gui.tabs.parameters import ParametersTab

    app = QApplication.instance() or QApplication([])
    assert app is not None
    state = AppState()
    tab = ParametersTab(state)

    assert state.get('blankMode') == 'early_frames'
    assert tab.dustCorrection.isChecked() is True
    assert tab.blankWells.isHidden() is True

    # Switching away from early_frames shows blankWells and disables dustCorrection
    tab._setComboByData(tab.blankMode, 'blank_wells')
    assert state.get('blankMode') == 'blank_wells'
    assert tab.dustCorrection.isChecked() is False
    assert tab.blankWells.isHidden() is False
    assert tab._imaxRow.isHidden() is True

    # External ref shows Imax/Imin/blankFromPlate rows
    tab._setComboByData(tab.blankMode, 'external_ref')
    assert state.get('blankMode') == 'external_ref'
    assert tab._imaxRow.isHidden() is False
    assert tab._blankFromPlateRow.isHidden() is False
    assert tab.blankWells.isHidden() is True

    # refreshFromState round-trips loaded state cleanly
    state.from_dict({'blankMode': 'blank_wells', 'blankWells': ['A1', 'H12'], 'dustCorrection': False})
    tab.refreshFromState()
    assert tab.blankMode.currentData() == 'blank_wells'
    assert tab.blankWells.text() == 'A1, H12'

    # Every mode displays its explanation in the GUI label and dropdown tooltip
    from PySide6.QtCore import Qt
    from multiWellAnalysis.processing.blanking import BLANK_MODES, BLANK_MODE_DESCRIPTIONS
    for mode in BLANK_MODES:
        tab._setComboByData(tab.blankMode, mode)
        assert tab._blankModeDesc.text() == BLANK_MODE_DESCRIPTIONS[mode]
        idx = tab.blankMode.findData(mode)
        assert tab.blankMode.itemData(idx, Qt.ToolTipRole) == BLANK_MODE_DESCRIPTIONS[mode]

    # OD-free mode hides blank/external inputs and disables dustCorrection on transition
    tab._setComboByData(tab.blankMode, 'early_frames')
    tab.dustCorrection.setChecked(True)
    tab._setComboByData(tab.blankMode, 'od_free')
    assert state.get('blankMode') == 'od_free'
    assert tab.dustCorrection.isChecked() is False
    assert tab.blankWells.isHidden() is True
    assert tab._imaxRow.isHidden() is True
    assert tab._blankFromPlateRow.isHidden() is True


def test_od_free_darkness_formula_on_mature_biofilm(tmp_path):
    from multiWellAnalysis.processing.analysis_main import timelapseProcessing

    stack = _makeBiofilmStack(bgVal=0.8, colonyVal=0.4, startFrame=0)
    diag = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        masks, bio, odMean = timelapseProcessing(
            images=stack, blockDiameter=31, ntimepoints=stack.shape[2],
            shiftThresh=50, fixedThresh=0.04, dustCorrection=False,
            outdir=str(tmp_path), filename='B1_02', imageRecords=None,
            downsample=1, skipOverlay=True, saveRegistered=False,
            workers=1, blankMode='od_free', diagnostics=diag,
        )
    assert not any('frame 0' in str(w.message) for w in caught)
    assert diag['blankWarning'] == ''
    assert odMean is None
    expected = (1.0 - 0.4) * masks[..., 0].mean()
    assert bio[0] == pytest.approx(expected, rel=0.05)


def test_od_free_headless_mature_biofilm_with_tracking(tmp_path):
    from multiWellAnalysis.cli.run_pipeline import buildState, runHeadless

    plateDir = tmp_path / 'od_free_plate'
    outDir = tmp_path / 'out'
    stack = np.full((128, 128, 6), 0.8, dtype=np.float32)
    stack[40:80, 40:80, :] = 0.4
    _writeWellTifs(plateDir, 'B1_02', stack)

    state = buildState(None, {
        'plates': [str(plateDir)],
        'outputDir': str(outDir),
        'workers': 1,
        'blockDiam': 31,
        'fixedThresh': 0.04,
        'downsample': 1,
        'saveOverlays': False,
        'saveRegistered': False,
        'blankMode': 'od_free',
        'colonyTracking': True,
        'minColonyAreaPx': 50,
    })
    assert state['dustCorrection'] is False

    logs = []
    rc = runHeadless(state, logFn=logs.append)
    assert rc == 0, '\n'.join(logs)

    procDir = outDir / 'od_free_plate' / 'processedImages'
    bdf = pd.read_csv(procDir / 'B1_02_biomass.csv')
    assert bdf['biomass'].iloc[0] > 0.05

    td = np.load(procDir / 'B1_02_trackedLabels_allFrames_trackingVec_v3.npz')
    assert int(td['seedFrame']) == 0
    assert bool(td['wasTracked']) is True
    assert td['labels'].max() >= 1


def test_test_well_cli_blank_modes(tmp_path):
    from multiWellAnalysis.cli.test_well import main as testWellMain

    plateDir = tmp_path / 'plate_tw'
    _writeWellTifs(plateDir, 'A1_02', np.full((128, 128, 6), 0.8, dtype=np.float32))
    _writeWellTifs(plateDir, 'B1_02', _makeBiofilmStack(bgVal=0.8, colonyVal=0.4, startFrame=0))

    outOdFree = tmp_path / 'tw_od_free'
    rc1 = testWellMain([
        str(plateDir), '--well', 'B1', '--mag', '_02',
        '--block-diam', '31', '--fixed-thresh', '0.04', '--downsample', '1',
        '--blank-mode', 'od_free', '--no-overlays', '--no-save-registered',
        '--no-montage', '--output-dir', str(outOdFree),
    ])
    assert rc1 == 0
    bdf1 = pd.read_csv(outOdFree / 'plate_tw' / 'processedImages' / 'B1_02_biomass.csv')
    assert bdf1['biomass'].iloc[0] > 0.1

    outWells = tmp_path / 'tw_blank_wells'
    rc2 = testWellMain([
        str(plateDir), '--well', 'B1', '--mag', '_02',
        '--block-diam', '31', '--fixed-thresh', '0.04', '--downsample', '1',
        '--blank-wells', 'A1', '--no-overlays', '--no-save-registered',
        '--no-montage', '--output-dir', str(outWells),
    ])
    assert rc2 == 0
    bdf2 = pd.read_csv(outWells / 'plate_tw' / 'processedImages' / 'B1_02_biomass.csv')
    assert bdf2['biomass'].iloc[0] > 0.05


