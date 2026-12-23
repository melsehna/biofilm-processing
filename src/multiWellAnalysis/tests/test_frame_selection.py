"""Excluding the first frame and choosing the number of OD reference frames."""
import json
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pandas as pd
import pytest
import tifffile

from multiWellAnalysis.processing.analysis_main import timelapseProcessing
from multiWellAnalysis.processing.blanking import computeEarlyFrameMean


def _frames(T=7, H=128, W=128):
    """uint16 (H, W, T): fogged frame 0, slow background drift, colony from t=4."""
    rng = np.random.default_rng(0)
    texture = rng.normal(0, 0.004, (H, W))
    stack = np.stack([0.8 - 0.005 * t + texture for t in range(T)], axis=2)
    stack[..., 0] -= 0.25
    stack[40:80, 40:80, 4:] -= 0.3
    return np.round(stack * 65535).astype(np.uint16)


def _run(stack, out, **kw):
    out.mkdir()
    return timelapseProcessing(
        images=stack, blockDiameter=31, ntimepoints=stack.shape[2], shiftThresh=50,
        fixedThresh=0.04, dustCorrection=True, outdir=str(out), filename='A1',
        imageRecords=None, downsample=1, workers=1, skipOverlay=True, **kw)


def _writePlate(stack, d):
    d.mkdir()
    files = []
    for t in range(stack.shape[2]):
        files.append(str(d / f'A1_02_1_1_Bright Field_{t + 1:03d}.tif'))
        tifffile.imwrite(files[-1], stack[..., t])
    return files


def test_skip_equals_never_having_the_first_frame(tmp_path):
    stack = _frames()
    mA, bA, _ = _run(stack, tmp_path / 'skip', skipFrames=1)
    mB, bB, _ = _run(stack[..., 1:], tmp_path / 'cut')
    assert mA.shape[2] == stack.shape[2] - 1
    np.testing.assert_array_equal(mA, mB)
    np.testing.assert_array_equal(bA, bB)
    a, b = (tifffile.imread(tmp_path / d / 'processedImages' / 'A1_processed.tif')
            for d in ('skip', 'cut'))
    np.testing.assert_array_equal(a, b)


def test_blank_frames_sets_reference_and_defaults_to_five(tmp_path):
    stack = _frames()
    masks, b2, _ = _run(stack, tmp_path / 'n2', skipFrames=1, blankNFrames=2)
    raw = np.transpose(tifffile.imread(
        tmp_path / 'n2' / 'processedImages' / 'A1_registered_raw.tif'), (1, 2, 0))
    ref = raw[..., :2].mean(axis=2, keepdims=True)
    np.testing.assert_allclose(b2, (-np.log10(raw / ref) * masks).mean(axis=(0, 1)), atol=1e-6)

    _, b5, _ = _run(stack, tmp_path / 'n5', blankNFrames=5)
    _, bDefault, _ = _run(stack, tmp_path / 'default')
    np.testing.assert_array_equal(b5, bDefault)
    assert not np.allclose(b2[-1], bDefault[-1])


def test_invalid_selections_raise(tmp_path):
    with pytest.raises(ValueError, match='cannot skip'):
        _run(_frames(T=4)[..., :1], tmp_path / 'a', skipFrames=1)
    with pytest.raises(ValueError, match='blankNFrames'):
        _run(_frames(), tmp_path / 'b', blankNFrames=0)


def test_reference_from_files_honours_skip_and_count(tmp_path):
    stack = _frames()
    files = _writePlate(stack, tmp_path / 'plate')
    got = computeEarlyFrameMean(files, nFrames=3, skipFrames=1)
    np.testing.assert_allclose(got, (stack[..., 1:4] / 65535.0).mean(axis=2), atol=1e-6)


def test_registered_raw_rebuild_with_skipped_frame(tmp_path):
    from multiWellAnalysis.processing.registration import rebuildRegisteredRaw
    stack = _frames()
    files = _writePlate(stack, tmp_path / 'plate')
    _run(stack, tmp_path / 'out', skipFrames=1, sourceFiles=files)
    d = tmp_path / 'out' / 'processedImages'
    saved = np.transpose(tifffile.imread(d / 'A1_registered_raw.tif'), (1, 2, 0))
    np.testing.assert_array_equal(rebuildRegisteredRaw(str(d / 'A1_registration.npz')), saved)


def test_cli_batch_and_test_well_agree(tmp_path):
    from multiWellAnalysis.cli.run_pipeline import main as runMain
    from multiWellAnalysis.cli.test_well import main as testWellMain
    plate = tmp_path / 'plate'
    _writePlate(_frames(), plate)
    opts = ['--skip-first-frame', '--blank-frames', '2', '--block-diam', '31',
            '--downsample', '1', '--no-overlays']
    assert runMain(['--plates', str(plate), '--output-dir', str(tmp_path / 'r'),
                    '--workers', '1', '--no-progress', *opts]) == 0
    assert testWellMain([str(plate), '--well', 'A1', '--mag', '_02', '--no-montage',
                         '--output-dir', str(tmp_path / 't'), *opts]) == 0
    r, t = (tmp_path / d / 'plate' / 'processedImages' for d in ('r', 't'))
    for d in (r, t):
        saved = json.loads((d / 'run_params.json').read_text())
        assert saved['skipFirstFrame'] is True and saved['blankNFrames'] == 2
    a, b = (pd.read_csv(d / 'A1_02_biomass.csv') for d in (r, t))
    assert list(a['frame']) == list(range(6))
    pd.testing.assert_frame_equal(a, b)
    assert runMain(['--plates', str(plate), '--output-dir', str(tmp_path / 'x'),
                    '--blank-frames', '0']) == 2


def test_resume_treats_old_runs_as_defaults():
    from multiWellAnalysis.gui.state import DEFAULTS
    from multiWellAnalysis.gui.tabs.run import _extractRunParams, _paramsMatch
    current = _extractRunParams(DEFAULTS)
    old = {k: v for k, v in current.items() if k not in ('skipFirstFrame', 'blankNFrames')}
    assert _paramsMatch(old, current)
    assert not _paramsMatch(old, {**current, 'skipFirstFrame': True})
    assert not _paramsMatch(old, {**current, 'blankNFrames': 3})


def test_parameters_tab_controls():
    from PySide6.QtWidgets import QApplication
    from multiWellAnalysis.gui.state import AppState
    from multiWellAnalysis.gui.tabs.parameters import ParametersTab
    app = QApplication.instance() or QApplication([])
    assert app is not None
    state = AppState()
    tab = ParametersTab(state)
    assert not tab.skipFirstFrame.isChecked() and tab.blankNFrames.value() == 5
    tab.skipFirstFrame.setChecked(True)
    tab.blankNFrames.setValue(3)
    assert state.get('skipFirstFrame') is True and state.get('blankNFrames') == 3
    state.from_dict({'skipFirstFrame': False, 'blankNFrames': 8})
    tab.refreshFromState()
    assert not tab.skipFirstFrame.isChecked() and tab.blankNFrames.value() == 8
    tab._setComboByData(tab.blankMode, 'od_free')
    assert tab.blankNFrames.isHidden()
    tab._setComboByData(tab.blankMode, 'blank_wells')
    assert not tab.blankNFrames.isHidden()
