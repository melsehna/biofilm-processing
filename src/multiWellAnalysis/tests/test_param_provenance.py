import json
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
import tifffile


def test_version_matches_pyproject():
    import re
    from pathlib import Path
    import multiWellAnalysis as m
    from multiWellAnalysis.gui.buildinfo import buildRecord

    pyproject = Path(m.__file__).resolve().parent.parent.parent / 'pyproject.toml'
    text = pyproject.read_text(encoding='utf-8')
    match = re.search(r'(?m)^version\s*=\s*["\']([^"\']+)["\']', text)
    assert match is not None
    expected = match.group(1)

    assert m.__version__ == expected
    rec = buildRecord()
    assert rec['version'] == expected
    assert expected in rec['build']


def test_parameters_tab_load_mag_override_syncs_state_and_commits_pending():
    from PySide6.QtWidgets import QApplication
    from multiWellAnalysis.gui.state import AppState
    from multiWellAnalysis.gui.tabs.parameters import ParametersTab

    app = QApplication.instance() or QApplication([])
    assert app is not None
    state = AppState()
    state.set('magParams', {
        '_03': {
            'blockDiam': 201,
            'fixedThresh': 0.025,
            'dustCorrection': False,
            'minColonyAreaPx': 350,
            'propRadiusPx': 40,
        }
    })
    tab = ParametersTab(state)

    # blockDiam disables mid-typing keyboard tracking so typing 201 never jumps on 20
    assert tab.blockDiam.keyboardTracking() is False

    idx = tab.magOverrideCombo.findData('_03')
    assert idx >= 0
    tab.magOverrideCombo.setCurrentIndex(idx)
    tab._loadMagOverride()

    # Loading an override must update BOTH the widgets AND AppState
    assert state.get('blockDiam') == 201
    assert state.get('fixedThresh') == pytest.approx(0.025)
    assert state.get('dustCorrection') is False
    assert state.get('minColonyAreaPx') == 350
    assert state.get('propRadiusPx') == 40

    # Pending line-edit text not followed by editingFinished still commits on flush
    tab.umapColumnName.setText('  strain_id  ')
    tab.nasMirrorDir.setText('  /mnt/phenotyper/out  ')
    tab.commitPendingEdits()
    assert state.get('umapColumnName') == 'strain_id'
    assert state.get('nasMirrorDir') == '/mnt/phenotyper/out'


def test_state_from_dict_reports_unrecognized_keys(tmp_path):
    from multiWellAnalysis.gui.state import AppState

    state = AppState()
    cfg = tmp_path / 'julia_like.json'
    cfg.write_text(json.dumps({
        'blockDiam': 151,
        'fixed_thresh': 0.03,       # wrong snake_case key
        'dust_correction': False,   # wrong snake_case key
        '_pipelineVersion': {'version': '1.1.5'},
    }))

    dropped = state.load(str(cfg))
    assert state.get('blockDiam') == 151
    assert dropped == ['dust_correction', 'fixed_thresh']


def test_resolveArtifact_handles_windows_paths_and_blocks_traversal(tmp_path):
    from multiWellAnalysis.processing.master_csv import _resolveArtifact

    f = tmp_path / 'A10_02_biomass.csv'
    f.write_text('frame,biomass\n0,0.0\n')

    winPath = r'B:/Drew_Kleb/Initial Transposon Screening/Plate 34\250903_Plate 1\processedImages\A10_02_biomass.csv'
    resolved = _resolveArtifact(str(tmp_path), winPath)
    assert os.path.samefile(resolved, str(f))

    # Symlink escaping outdir must be refused
    outside = tmp_path.parent / 'outside_secret.txt'
    outside.write_text('secret')
    escapeLink = tmp_path / 'escape.csv'
    escapeLink.symlink_to(outside)
    assert _resolveArtifact(str(tmp_path), str(escapeLink)) == ''


def test_nas_mirror_creates_nonexistent_output_dir_instead_of_home_fallback(tmp_path):
    import threading
    from multiWellAnalysis.gui.tabs.run import ProcessingWorker

    staging = tmp_path / 'brand_new_staging_dir'
    nas = tmp_path / 'fake_nas'
    nas.mkdir()

    worker = ProcessingWorker({}, threading.Event())
    # Pretend staging and nas are on different mounts so user dir is chosen
    worker._onSameMount = lambda a, b: False
    resolved, autoCreated = worker._resolveLocalStagingDir(str(staging), str(nas))
    assert resolved == str(staging)
    assert autoCreated is False
    assert staging.is_dir()


def test_cli_in_place_and_test_well_writes_run_params(tmp_path):
    from multiWellAnalysis.cli.run_pipeline import main as runMain
    from multiWellAnalysis.cli.test_well import main as testWellMain

    plateDir = tmp_path / 'plate_inplace'
    plateDir.mkdir()
    for t in range(4):
        frame = np.full((128, 128), 0.8, dtype=np.float32)
        if t >= 2:
            frame[40:88, 40:88] = 0.4
        tifffile.imwrite(
            str(plateDir / f'A1_02_1_1_Bright Field_{t + 1:03d}.tif'),
            np.round(frame * 65535).astype(np.uint16),
        )

    # Passing both --in-place and --output-dir is rejected
    assert runMain(['--plates', str(plateDir), '--in-place', '--output-dir', str(tmp_path / 'x')]) == 2

    # --in-place writes processedImages/ and numericalData/ right inside plateDir
    rc = runMain([
        '--plates', str(plateDir), '--in-place', '--workers', '1',
        '--block-diam', '31', '--fixed-thresh', '0.04', '--downsample', '1',
        '--no-overlays', '--no-save-registered', '--no-progress',
    ])
    assert rc == 0
    procDir = plateDir / 'processedImages'
    assert (procDir / 'A1_02_processed.tif').exists()
    assert (procDir / 'run_params.json').exists()
    assert (plateDir / 'numericalData' / '4X_BF.csv').exists()
    rp = json.loads((procDir / 'run_params.json').read_text())
    assert rp['blockDiam'] == 31
    assert rp['_pipelineVersion']['version'] != 'unknown'
    assert rp['_savedOutputs']['processed_dtype'] == 'float32'

    # test-well also writes run_params.json with version provenance
    twOut = tmp_path / 'tw_out'
    rcTw = testWellMain([
        str(plateDir), '--well', 'A1', '--mag', '_02',
        '--block-diam', '31', '--fixed-thresh', '0.04', '--downsample', '1',
        '--no-overlays', '--no-save-registered', '--no-montage',
        '--output-dir', str(twOut),
    ])
    assert rcTw == 0
    twRp = json.loads((twOut / 'plate_inplace' / 'processedImages' / 'run_params.json').read_text())
    assert twRp['blockDiam'] == 31
    assert twRp['_pipelineVersion']['version'] != 'unknown'
