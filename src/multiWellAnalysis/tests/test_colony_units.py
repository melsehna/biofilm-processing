import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pandas as pd
import pytest
import tifffile


def _twoColonyLabels():
    labels = np.zeros((128, 128), dtype=np.int32)
    labels[20:40, 20:40] = 1   # 20x20 = 400 px^2
    labels[70:100, 60:90] = 2  # 30x30 = 900 px^2
    rawImg = np.full((128, 128), 0.5, dtype=np.float32)
    rawImg[labels == 1] = 0.25
    rawImg[labels == 2] = 0.20
    return labels, rawImg


def _writeNoMetaPlate(plateDir, wellId='B2_02', T=6):
    plateDir.mkdir(parents=True, exist_ok=True)
    for t in range(T):
        frame = np.full((128, 128), 0.8, dtype=np.float32)
        if t >= 2:
            frame[30:55, 30:55] = 0.4
            frame[75:100, 70:95] = 0.4
        u16 = np.round(frame * 65535).astype(np.uint16)
        tifffile.imwrite(str(plateDir / f'{wellId}_1_1_Bright Field_{t + 1:03d}.tif'), u16)


def test_colony_features_pixel_units_and_exact_micron_scaling():
    from multiWellAnalysis.colony.colonyFeatsMicrons import (
        extractColonyGeometry,
        addColonySpatialFeatures,
        addColonyNeighborFeatures,
        addColonyGraphFeatures,
        addColonyIntensityMassFeatures,
    )

    labels, rawImg = _twoColonyLabels()
    scale = 0.7

    dfPx = extractColonyGeometry(labels, rawImg, pxToUm=None)
    dfPx = addColonySpatialFeatures(dfPx, pxToUm=None)
    dfPx = addColonyNeighborFeatures(dfPx, pxToUm=None)
    dfPx = addColonyGraphFeatures(dfPx, pxToUm=None)
    dfPx = addColonyIntensityMassFeatures(dfPx, labels, rawImg, pxToUm=None)

    dfUm = extractColonyGeometry(labels, rawImg, pxToUm=scale)
    dfUm = addColonySpatialFeatures(dfUm, pxToUm=scale)
    dfUm = addColonyNeighborFeatures(dfUm, pxToUm=scale)
    dfUm = addColonyGraphFeatures(dfUm, pxToUm=scale)
    dfUm = addColonyIntensityMassFeatures(dfUm, labels, rawImg, pxToUm=scale)

    assert not any(c.endswith(('_um', '_um2')) for c in dfPx.columns)
    assert not any(c.endswith(('_px', '_px2')) and not c.startswith('centroid') for c in dfUm.columns)

    lenCols = [
        'perimeter', 'majorAxisLength', 'minorAxisLength',
        'distanceToCenter', 'nnDistance1', 'nnDistanceMeanK',
        'mstEdgeMean', 'mstEdgeMax', 'centroidOffset',
    ]
    areaCols = ['area', 'convexHullArea', 'boundingBoxArea', 'nnDistanceVarK']

    for base in lenCols:
        assert f'{base}_px' in dfPx.columns
        assert f'{base}_um' in dfUm.columns
        np.testing.assert_allclose(dfUm[f'{base}_um'].values, dfPx[f'{base}_px'].values * scale, equal_nan=True)

    for base in areaCols:
        assert f'{base}_px2' in dfPx.columns
        assert f'{base}_um2' in dfUm.columns
        np.testing.assert_allclose(dfUm[f'{base}_um2'].values, dfPx[f'{base}_px2'].values * (scale ** 2), equal_nan=True)

    assert dfPx.loc[dfPx['colonyId'] == 1, 'area_px2'].iloc[0] == pytest.approx(400.0)
    assert dfPx.loc[dfPx['colonyId'] == 2, 'area_px2'].iloc[0] == pytest.approx(900.0)


def test_colony_features_single_colony_and_invalid_scale():
    from multiWellAnalysis.colony.colonyFeatsMicrons import (
        extractColonyGeometry,
        addColonyNeighborFeatures,
        addColonyGraphFeatures,
    )

    labels = np.zeros((64, 64), dtype=np.int32)
    labels[10:25, 10:25] = 1
    rawImg = np.full((64, 64), 0.5, dtype=np.float32)

    df = extractColonyGeometry(labels, rawImg, pxToUm=None)
    df = addColonyNeighborFeatures(df, pxToUm=None)
    df = addColonyGraphFeatures(df, pxToUm=None)
    assert {'area_px2', 'nnDistance1_px', 'nnDistanceVarK_px2', 'mstEdgeMean_px', 'mstEdgeMax_px'} <= set(df.columns)

    with pytest.raises(ValueError, match='pxToUm'):
        extractColonyGeometry(labels, rawImg, pxToUm=0.0)
    with pytest.raises(ValueError, match='pxToUm'):
        extractColonyGeometry(labels, rawImg, pxToUm=-1.5)


def test_readTiffScaleMeta_ome_imagej_standard_and_missing(tmp_path):
    from multiWellAnalysis.processing.image_metadata import readTiffScaleMeta, probePlateMeta

    arr = np.zeros((32, 32), dtype=np.uint16)

    # 1. OME-TIFF (µm written as XML entity &#181;m + NominalMagnification)
    omePath = tmp_path / 'A1_02_1_1_Bright Field_001.tif'
    omeXml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
        '<Instrument ID="Instrument:0">'
        '<Objective ID="Objective:0" NominalMagnification="20"/>'
        '</Instrument>'
        '<Image ID="Image:0">'
        '<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" '
        'SizeX="32" SizeY="32" SizeZ="1" SizeC="1" SizeT="1" '
        'PhysicalSizeX="0.325" PhysicalSizeXUnit="&#181;m"/>'
        '</Image></OME>'
    )
    tifffile.imwrite(str(omePath), arr, description=omeXml)
    metaOme = readTiffScaleMeta(str(omePath))
    assert metaOme['pxToUm'] == pytest.approx(0.325)
    assert metaOme['objective'] == 20

    # 2. OME-TIFF via tifffile ome=True in nanometers
    omeNmPath = tmp_path / 'ome_nm.tif'
    tifffile.imwrite(
        str(omeNmPath), arr, ome=True,
        metadata={'PhysicalSizeX': 650.0, 'PhysicalSizeXUnit': 'nm'},
    )
    assert readTiffScaleMeta(str(omeNmPath))['pxToUm'] == pytest.approx(0.65)

    # 3. ImageJ TIFF (unit='um', resolution=2 px/um -> 0.5 um/px)
    ijPath = tmp_path / 'ij.tif'
    tifffile.imwrite(str(ijPath), arr, imagej=True, resolution=(2.0, 2.0), metadata={'unit': 'um'})
    metaIj = readTiffScaleMeta(str(ijPath))
    assert metaIj['pxToUm'] == pytest.approx(0.5)
    assert metaIj['objective'] is None

    # 4. Standard TIFF CENTIMETER resolution (10000 px/cm -> 1.0 um/px)
    cmPath = tmp_path / 'cm.tif'
    tifffile.imwrite(str(cmPath), arr, resolution=(10000.0, 10000.0), resolutionunit='CENTIMETER')
    assert readTiffScaleMeta(str(cmPath))['pxToUm'] == pytest.approx(1.0)

    # 5. Unitless / plain TIFF -> raises ValueError
    plainPath = tmp_path / 'plain.tif'
    tifffile.imwrite(str(plainPath), arr)
    with pytest.raises(ValueError, match='No physical pixel-scale metadata'):
        readTiffScaleMeta(str(plainPath))

    # 6. probePlateMeta picks up OME-TIFF
    probed = probePlateMeta(str(tmp_path))
    assert '_02' in probed
    assert probed['_02']['pxToUm'] == pytest.approx(0.325)


def test_headless_colony_feats_without_metadata_pixel_fallback_and_manual_override(tmp_path):
    from multiWellAnalysis.cli.run_pipeline import buildState, runHeadless

    plateDir = tmp_path / 'no_meta_plate'
    _writeNoMetaPlate(plateDir, wellId='B2_02', T=6)

    # 1. No metadata, no --px-to-um -> succeeds in explicit _px / _px2 units
    outPx = tmp_path / 'out_px'
    statePx = buildState(None, {
        'plates': [str(plateDir)],
        'outputDir': str(outPx),
        'workers': 1,
        'blockDiam': 31,
        'fixedThresh': 0.04,
        'downsample': 1,
        'saveOverlays': False,
        'saveRegistered': False,
        'colonyTracking': True,
        'colonyFeats': True,
        'minColonyAreaPx': 50,
    })
    logsPx = []
    rcPx = runHeadless(statePx, logFn=logsPx.append)
    assert rcPx == 0, '\n'.join(logsPx)
    assert any('pixel units' in line for line in logsPx)

    procPx = outPx / 'no_meta_plate' / 'processedImages'
    cfPx = pd.read_csv(procPx / 'B2_02_perColonyFeatures.csv')
    wfPx = pd.read_csv(procPx / 'B2_02_wellColonyFeatures.csv')
    masterColPx = pd.read_csv(outPx / 'master_colony_features.csv')
    masterFramePx = pd.read_csv(outPx / 'master_frame_features.csv')
    assert not cfPx.empty
    assert 'area_px2' in cfPx.columns
    assert 'area_um2' not in cfPx.columns
    assert 'area_px2_mean' in wfPx.columns
    assert 'area_px2' in masterColPx.columns
    assert 'colAgg_area_px2_mean' in masterFramePx.columns

    # 2. Manual pxToUm override -> succeeds in calibrated _um / _um2 units
    outUm = tmp_path / 'out_um'
    stateUm = buildState(None, {
        'plates': [str(plateDir)],
        'outputDir': str(outUm),
        'workers': 1,
        'blockDiam': 31,
        'fixedThresh': 0.04,
        'downsample': 1,
        'saveOverlays': False,
        'saveRegistered': False,
        'colonyTracking': True,
        'colonyFeats': True,
        'minColonyAreaPx': 50,
        'pxToUm': 0.7,
    })
    logsUm = []
    rcUm = runHeadless(stateUm, logFn=logsUm.append)
    assert rcUm == 0, '\n'.join(logsUm)

    cfUm = pd.read_csv(outUm / 'no_meta_plate' / 'processedImages' / 'B2_02_perColonyFeatures.csv')
    assert 'area_um2' in cfUm.columns
    assert 'area_px2' not in cfUm.columns
    np.testing.assert_allclose(cfUm['area_um2'].values, cfPx['area_px2'].values * (0.7 ** 2))


def test_runColFeatsCLI_processOneWell_missing_pxToUm_and_override(tmp_path):
    from multiWellAnalysis.colony.runColFeatsCLI import processOneWell

    labels, rawImg = _twoColonyLabels()
    labelStack = np.repeat(labels[:, :, None], 2, axis=2)
    rawStack = np.repeat(rawImg[:, :, None], 2, axis=2)

    trackedPath = tmp_path / 'A1_tracked.npz'
    np.savez_compressed(trackedPath, labels=labelStack, frames=np.array([0, 1]), wasTracked=True)
    rawPath = tmp_path / 'A1_processed.tif'
    tifffile.imwrite(str(rawPath), rawStack)

    os.environ['MWA_LOG_ROOT'] = str(tmp_path / 'logs')
    row = {
        'plateId': 'P1',
        'wellId': 'A1',
        'trackedLabelsPath': str(trackedPath),
        'rawPath': str(rawPath),
        'pxToUm': '',
    }

    # Without fallback -> _px / _px2
    outPx = tmp_path / 'cli_px'
    processOneWell((row, str(outPx), 'tag_px', '_px', 'v1', None))
    cfPx = pd.read_csv(outPx / 'P1' / 'A1_perColonyFeatures.csv')
    assert 'area_px2' in cfPx.columns
    assert 'area_um2' not in cfPx.columns

    # With fallback override -> _um / _um2
    outUm = tmp_path / 'cli_um'
    processOneWell((row, str(outUm), 'tag_um', '_um', 'v1', 1.25))
    cfUm = pd.read_csv(outUm / 'P1' / 'A1_perColonyFeatures.csv')
    assert 'area_um2' in cfUm.columns
    np.testing.assert_allclose(cfUm['area_um2'].values, cfPx['area_px2'].values * (1.25 ** 2))


def test_parameters_tab_pxToUm_ui():
    from PySide6.QtWidgets import QApplication
    from multiWellAnalysis.gui.state import AppState
    from multiWellAnalysis.gui.tabs.parameters import ParametersTab

    app = QApplication.instance() or QApplication([])
    assert app is not None
    state = AppState()
    tab = ParametersTab(state)

    assert state.get('pxToUm') is None
    assert tab.pxToUm.value() == 0.0

    tab.pxToUm.setValue(0.6973)
    assert state.get('pxToUm') == pytest.approx(0.6973)

    tab.pxToUm.setValue(0.0)
    assert state.get('pxToUm') is None

    state.from_dict({'pxToUm': 1.744})
    tab.refreshFromState()
    assert tab.pxToUm.value() == pytest.approx(1.744)


def test_no_metadata_gui_mag_detection_preview_and_objective_override(tmp_path):
    """Metadata-less Cytation TIFFs: mag selection in Setup, per-mag dropdown in
    Parameters (even when magnification=='all'), manual objective override, and
    Preview rendering must all work without pxToUm."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from multiWellAnalysis.processing.image_metadata import probePlateMeta
    from multiWellAnalysis.gui.state import AppState
    from multiWellAnalysis.gui.tabs.setup import SetupTab
    from multiWellAnalysis.gui.tabs.parameters import ParametersTab
    from multiWellAnalysis.gui.tabs.preview import PreviewTab, discoverWellsWithMag

    plateDir = tmp_path / 'plain_cytation'
    _writeNoMetaPlate(plateDir, wellId='B2_02', T=4)
    _writeNoMetaPlate(plateDir, wellId='B2_03', T=4)

    # 1. probePlateMeta retains suffixes even with no pxToUm/objective tags
    probed = probePlateMeta(str(plateDir))
    assert set(probed.keys()) == {'_02', '_03'}
    assert probed['_02'] == {'objective': None, 'pxToUm': None}

    app = QApplication.instance() or QApplication([])
    assert app is not None
    state = AppState()
    state.set('plates', [str(plateDir)])
    state.set('plateMeta', {str(plateDir): probed})

    # 2. SetupTab populates mag list, supports unchecking one mag, and updates on objective override
    setup = SetupTab(state)
    setup.refreshFromState()
    assert setup.mag_list.count() == 2
    assert 'uncalibrated' in setup.mag_list.item(0).text()

    setup.objective_spin.setValue(10)
    assert state.get('objective') == 10
    assert '10x [manual] (_02)' == setup.mag_list.item(0).text()

    # 3. ParametersTab magOverrideCombo populates even when magnification == 'all'
    params = ParametersTab(state)
    assert state.get('magnification') == 'all'
    comboData = [params.magOverrideCombo.itemData(i) for i in range(params.magOverrideCombo.count())]
    assert comboData == ['_02', '_03']

    # Uncheck _03 in Setup -> state.magnification narrows to '_02'
    setup.mag_list.item(1).setCheckState(Qt.Unchecked)
    assert state.get('magnification') == '_02'

    # 4. PreviewTab discovers wells and renders Raw / Preprocessed / Mask Overlay
    preview = PreviewTab(state)
    entries = discoverWellsWithMag(str(plateDir), plateMeta=probed)
    preview._populatePlates()
    preview._onWellsDiscovered(entries)
    assert preview.magCombo.count() == 1
    assert preview.magCombo.currentData() == '_02'
    assert preview.wellCombo.count() == 1
    preview._render()
    assert preview._currentSource is not None
    assert 'B2_02' in preview.paramsLabel.text()


def test_unsuffixed_no_metadata_tiffs_end_to_end(tmp_path):
    """Non-Cytation unsuffixed well TIFFs (e.g. A1_001.tif) without pxToUm must work
    in discoverWells, Preview, Run (with pixel-unit colony features), numericalData
    using manual objective, and UMAP buildWideTable."""
    from PySide6.QtWidgets import QApplication
    from multiWellAnalysis.gui.tabs.run import discoverWells
    from multiWellAnalysis.gui.tabs.preview import PreviewTab, discoverWellsWithMag
    from multiWellAnalysis.gui.state import AppState
    from multiWellAnalysis.cli.run_pipeline import buildState, runHeadless
    from multiWellAnalysis.analysis.wide_table import buildWideTable

    plateDir = tmp_path / 'other_scope_plate'
    plateDir.mkdir(parents=True)
    H, W, T = 128, 128, 6
    yy, xx = np.ogrid[:H, :W]
    for t in range(T):
        img = np.full((H, W), 45000, dtype=np.uint16)
        if t >= 1:
            r = 7 + t * 2
            img[(yy - 40) ** 2 + (xx - 45) ** 2 <= r ** 2] = 16000
            img[(yy - 85) ** 2 + (xx - 85) ** 2 <= (r - 1) ** 2] = 18000
        tifffile.imwrite(str(plateDir / f'A1_{t + 1:03d}.tif'), img)
    # Also drop a stale _processed.tif to ensure output TIFFs are ignored as raw frames
    tifffile.imwrite(str(plateDir / 'A1_processed.tif'), np.zeros((T, H, W), dtype=np.float32))

    resolved, wells = discoverWells(str(plateDir), 'all')
    assert resolved == str(plateDir)
    assert list(wells.keys()) == ['A1']
    assert len(wells['A1']) == T

    # Preview renders cleanly with manual objective label
    app = QApplication.instance() or QApplication([])
    assert app is not None
    stateGui = AppState()
    stateGui.set('plates', [str(plateDir)])
    stateGui.set('objective', 10)
    preview = PreviewTab(stateGui)
    entries = discoverWellsWithMag(str(plateDir))
    preview._populatePlates()
    preview._onWellsDiscovered(entries)
    assert preview.magCombo.currentText() == '10x'
    assert preview.wellCombo.count() == 1
    preview._render()
    assert 'A1_001.tif' in preview.paramsLabel.text()

    # Full headless pipeline: biomass + colony tracking + colony features in pixel units
    outDir = tmp_path / 'out'
    state = buildState(None, {
        'plates': [str(plateDir)],
        'outputDir': str(outDir),
        'workers': 1,
        'blockDiam': 31,
        'fixedThresh': 0.04,
        'downsample': 1,
        'saveOverlays': False,
        'saveRegistered': False,
        'colonyTracking': True,
        'colonyFeats': True,
        'minColonyAreaPx': 50,
        'objective': 10,
    })
    logs = []
    rc = runHeadless(state, logFn=logs.append)
    assert rc == 0, '\n'.join(logs)

    cf = pd.read_csv(outDir / 'other_scope_plate' / 'processedImages' / 'A1_perColonyFeatures.csv')
    assert not cf.empty
    assert 'area_px2' in cf.columns
    assert 'area_um2' not in cf.columns

    # Manual objective=10 labels numericalData cleanly as 10X_*.csv
    assert (outDir / 'other_scope_plate' / 'numericalData' / '10X_BF.csv').exists()
    assert (outDir / 'other_scope_plate' / 'numericalData' / '10X_colonyFeatures.csv').exists()

    # UMAP wide table handles unsuffixed mag == '' cleanly
    wide = buildWideTable(str(outDir / 'master_frame_features.csv'), magnification='')
    assert len(wide) == 1
    assert wide.loc[0, 'wellId'] == 'A1'
