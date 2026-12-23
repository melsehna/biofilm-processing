import os
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox,
    QSpinBox, QDoubleSpinBox, QCheckBox, QLabel, QLineEdit, QComboBox,
    QPushButton, QListWidget, QScrollArea, QFileDialog,
)


def _maxWorkers():
    cpus = os.cpu_count() or 4
    return max(1, int(cpus * 0.75))


class _CollapsibleGroupBox(QGroupBox):
    """QGroupBox that hides its child widgets when its title checkbox is off.

    Default is collapsed. Click the title to expand/collapse. Useful for
    tucking away advanced/rarely-changed parameters so they don't clutter
    the main form but are still discoverable.
    """
    def __init__(self, title, parent=None, expanded=False):
        super().__init__(title, parent)
        self.setCheckable(True)
        self.setChecked(expanded)
        self.toggled.connect(self._onToggle)

    def setLayout(self, layout):
        super().setLayout(layout)
        self._setChildrenVisible(self.isChecked())

    def _onToggle(self, checked):
        self._setChildrenVisible(checked)

    def _setChildrenVisible(self, visible):
        layout = self.layout()
        if layout is None:
            return
        self._walkAndSetVisible(layout, visible)

    def _walkAndSetVisible(self, layout, visible):
        for i in range(layout.count()):
            item = layout.itemAt(i)
            w = item.widget()
            if w:
                w.setVisible(visible)
                continue
            sub = item.layout()
            if sub is not None:
                self._walkAndSetVisible(sub, visible)


class ParametersTab(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self._buildUi()
        self._connectSignals()

    def _buildUi(self):
        # Wrap the form in a QScrollArea so the tab is scrollable when content
        # overflows vertically (which it does once you have several collapsible
        # sections open at the same time).
        rootLayout = QVBoxLayout(self)
        rootLayout.setContentsMargins(0, 0, 0, 0)
        scrollArea = QScrollArea()
        scrollArea.setWidgetResizable(True)
        scrollArea.setFrameShape(QScrollArea.NoFrame)
        innerWidget = QWidget()
        layout = QVBoxLayout(innerWidget)
        scrollArea.setWidget(innerWidget)
        rootLayout.addWidget(scrollArea)

        analysisGroup = _CollapsibleGroupBox('Analysis', expanded=True)
        analysisForm = QFormLayout()

        self.doBiomass = QCheckBox('Biofilm biomass (preprocessing + registration + masking)')
        self.doBiomass.setChecked(True)
        self.doBiomass.setEnabled(False)  # always on — base pipeline
        analysisForm.addRow(self.doBiomass)

        self.saveOverlays = QCheckBox('Mask overlay videos (.mp4)')
        self.saveOverlays.setChecked(self.state.get('saveOverlays', True))
        analysisForm.addRow(self.saveOverlays)

        self.saveProcessedVideo = QCheckBox('Processed videos (.mp4, no mask overlay)')
        self.saveProcessedVideo.setChecked(self.state.get('saveProcessedVideo', False))
        analysisForm.addRow(self.saveProcessedVideo)


        self.wholeImage = QCheckBox('Whole-image texture features')
        self.wholeImage.setChecked(self.state.get('wholeImageFeats', False))
        analysisForm.addRow(self.wholeImage)

        self.colonyTracking = QCheckBox('Colony tracking')
        self.colonyTracking.setChecked(self.state.get('colonyTracking', False))
        analysisForm.addRow(self.colonyTracking)

        self.colonyFeats = QCheckBox('Colony-level feature extraction (requires tracking)')
        self.colonyFeats.setChecked(self.state.get('colonyFeats', False))
        analysisForm.addRow(self.colonyFeats)

        analysisGroup.setLayout(analysisForm)
        layout.addWidget(analysisGroup)

        preprocGroup = _CollapsibleGroupBox('Preprocessing Parameters', expanded=True)
        preprocForm = QFormLayout()

        self.blockDiam = QSpinBox()
        self.blockDiam.setRange(11, 501)
        self.blockDiam.setSingleStep(2)
        self.blockDiam.setKeyboardTracking(False)
        self.blockDiam.setValue(self.state.get('blockDiam', 101))
        preprocForm.addRow('Block diameter (odd):', self.blockDiam)

        self.fixedThresh = QDoubleSpinBox()
        self.fixedThresh.setRange(0.0, 1.0)
        self.fixedThresh.setDecimals(4)
        self.fixedThresh.setSingleStep(0.001)
        self.fixedThresh.setValue(self.state.get('fixedThresh', 0.04))
        preprocForm.addRow('Fixed threshold:', self.fixedThresh)

        self.dustCorrection = QCheckBox('Dust correction')
        self.dustCorrection.setChecked(self.state.get('dustCorrection', True))
        preprocForm.addRow(self.dustCorrection)

        self.skipFirstFrame = QCheckBox('Exclude first frame (e.g. condensation)')
        self.skipFirstFrame.setChecked(self.state.get('skipFirstFrame', False))
        self.skipFirstFrame.setToolTip(
            'Drops the first image of every well before any processing, so it is '
            'not used for registration, dust correction, the OD reference or any '
            'output. Frame 0 in all outputs is then the second image.'
        )
        preprocForm.addRow(self.skipFirstFrame)

        from multiWellAnalysis.processing.blanking import BLANK_MODE_DESCRIPTIONS
        self.blankMode = QComboBox()
        _blankItems = [
            ('Early frames', 'early_frames'),
            ('Blank control wells', 'blank_wells'),
            ('External reference / prior plate', 'external_ref'),
            ('OD-free intensity: mean((1 − I) · mask)', 'od_free'),
        ]
        for idx, (label, key) in enumerate(_blankItems):
            self.blankMode.addItem(label, key)
            self.blankMode.setItemData(idx, BLANK_MODE_DESCRIPTIONS[key], Qt.ToolTipRole)
        self._setComboByData(self.blankMode, self.state.get('blankMode', 'early_frames'))
        preprocForm.addRow('Biomass / OD blank mode:', self.blankMode)

        self._blankModeDesc = QLabel()
        self._blankModeDesc.setWordWrap(True)
        self._blankModeDesc.setStyleSheet('color: gray; font-size: 11px;')
        preprocForm.addRow('', self._blankModeDesc)

        self.blankNFrames = QSpinBox()
        self.blankNFrames.setRange(1, 99)
        self.blankNFrames.setValue(self.state.get('blankNFrames', 5))
        self.blankNFrames.setToolTip(
            'How many of the earliest frames are averaged as the no-biofilm '
            'reference, counted after any excluded first frame. Choose a number '
            'that ends before biofilm appears. Not used with an Imax TIFF.'
        )
        self._blankNFramesLabel = QLabel('Reference frames:')
        preprocForm.addRow(self._blankNFramesLabel, self.blankNFrames)

        self.blankWells = QLineEdit()
        self.blankWells.setPlaceholderText('e.g. A1, H12')
        bw = self.state.get('blankWells') or []
        self.blankWells.setText(', '.join(bw) if isinstance(bw, list) else str(bw))
        self._blankWellsLabel = QLabel('Blank wells:')
        preprocForm.addRow(self._blankWellsLabel, self.blankWells)

        self.imaxPath = QLineEdit(self.state.get('imaxPath', ''))
        self.imaxPath.setPlaceholderText('Optional brightfield blank TIFF')
        imaxRow = QWidget()
        imaxLayout = QHBoxLayout(imaxRow)
        imaxLayout.setContentsMargins(0, 0, 0, 0)
        imaxLayout.addWidget(self.imaxPath)
        imaxBtn = QPushButton('Browse…')
        imaxBtn.clicked.connect(lambda: self._browseFile(self.imaxPath, 'imaxPath', 'Select Imax TIFF'))
        imaxLayout.addWidget(imaxBtn)
        self._imaxLabel = QLabel('Imax TIFF:')
        self._imaxRow = imaxRow
        preprocForm.addRow(self._imaxLabel, imaxRow)

        self.iminPath = QLineEdit(self.state.get('iminPath', ''))
        self.iminPath.setPlaceholderText('Optional dark-field TIFF')
        iminRow = QWidget()
        iminLayout = QHBoxLayout(iminRow)
        iminLayout.setContentsMargins(0, 0, 0, 0)
        iminLayout.addWidget(self.iminPath)
        iminBtn = QPushButton('Browse…')
        iminBtn.clicked.connect(lambda: self._browseFile(self.iminPath, 'iminPath', 'Select Imin TIFF'))
        iminLayout.addWidget(iminBtn)
        self._iminLabel = QLabel('Imin TIFF:')
        self._iminRow = iminRow
        preprocForm.addRow(self._iminLabel, iminRow)

        self.blankFromPlate = QLineEdit(self.state.get('blankFromPlate', ''))
        self.blankFromPlate.setPlaceholderText('Optional prior-session plate directory')
        bfpRow = QWidget()
        bfpLayout = QHBoxLayout(bfpRow)
        bfpLayout.setContentsMargins(0, 0, 0, 0)
        bfpLayout.addWidget(self.blankFromPlate)
        bfpBtn = QPushButton('Browse…')
        bfpBtn.clicked.connect(self._browseBlankPlateDir)
        bfpLayout.addWidget(bfpBtn)
        self._blankFromPlateLabel = QLabel('Blank from plate:')
        self._blankFromPlateRow = bfpRow
        preprocForm.addRow(self._blankFromPlateLabel, bfpRow)

        self._updateBlankVisibility()

        preprocGroup.setLayout(preprocForm)
        layout.addWidget(preprocGroup)

        # ── Advanced (registration) — collapsed by default ──────────────────
        advGroup = _CollapsibleGroupBox('Advanced (registration)')
        advForm = QFormLayout()

        self.fftStride = QSpinBox()
        self.fftStride.setRange(1, 30)
        self.fftStride.setValue(self.state.get('fftStride', 1))
        self.fftStride.setToolTip(
            'Keyframe spacing for phase-correlation registration. 1 = register '
            'every frame (most accurate, slowest). Higher values speed up '
            'phase 1 but let sub-pixel drift accumulate between keyframes, '
            'which can cause downstream colony-label flips.'
        )
        advForm.addRow('FFT stride (keyframe step):', self.fftStride)

        self.downsample = QSpinBox()
        self.downsample.setRange(1, 16)
        self.downsample.setValue(self.state.get('downsample', 4))
        self.downsample.setToolTip(
            'Downsampling factor applied to each frame BEFORE the FFT phase '
            'correlation. 1 = full resolution (most precise, slowest). 4 '
            '(default) is a good trade-off; quadratic FFT cost means 1 is '
            '~16x slower than 4 per FFT call.'
        )
        advForm.addRow('FFT downsample factor:', self.downsample)

        self.shiftThresh = QSpinBox()
        self.shiftThresh.setRange(1, 1000)
        self.shiftThresh.setValue(self.state.get('shiftThresh', 50))
        self.shiftThresh.setToolTip(
            'Maximum per-step shift (in pixels) the registrar will accept '
            'from one FFT before rejecting it as a spurious peak. Raise if '
            'frames legitimately drift far between keyframes; lower if you '
            'have transient artifacts that fool the registrar.'
        )
        advForm.addRow('Shift threshold (px):', self.shiftThresh)

        advGroup.setLayout(advForm)
        layout.addWidget(advGroup)

        magGroup = _CollapsibleGroupBox('Per-Magnification Overrides', expanded=False)
        magLayout = QVBoxLayout()

        magHint = QLabel(
            'Save current preprocessing values as overrides for a specific magnification. '
            'Magnifications without overrides use the global values above.'
        )
        magHint.setWordWrap(True)
        magHint.setStyleSheet('color: gray; font-size: 11px;')
        magLayout.addWidget(magHint)

        magBtnRow = QHBoxLayout()
        self.magOverrideCombo = QComboBox()
        self.magOverrideCombo.setMinimumWidth(150)
        magBtnRow.addWidget(QLabel('Magnification:'))
        magBtnRow.addWidget(self.magOverrideCombo)

        saveOverrideBtn = QPushButton('Save override')
        saveOverrideBtn.clicked.connect(self._saveMagOverride)
        magBtnRow.addWidget(saveOverrideBtn)

        loadOverrideBtn = QPushButton('Load override')
        loadOverrideBtn.clicked.connect(self._loadMagOverride)
        magBtnRow.addWidget(loadOverrideBtn)

        delOverrideBtn = QPushButton('Delete')
        delOverrideBtn.clicked.connect(self._deleteMagOverride)
        magBtnRow.addWidget(delOverrideBtn)
        magBtnRow.addStretch()
        magLayout.addLayout(magBtnRow)

        self.magOverridesList = QListWidget()
        self.magOverridesList.setMaximumHeight(80)
        magLayout.addWidget(self.magOverridesList)

        magGroup.setLayout(magLayout)
        layout.addWidget(magGroup)

        self._refreshMagCombo()
        self._refreshMagOverridesList()
        self.state.changed.connect(self._onStateChangedMag)

        # Expanded by default because this group is already conditionally
        # shown only when colony tracking is enabled — if you've turned it on
        # you almost certainly want to see the parameters.
        self.colonyParamsGroup = _CollapsibleGroupBox('Colony Tracking Parameters', expanded=True)
        colonyForm = QFormLayout()

        self.minColonyArea = QSpinBox()
        self.minColonyArea.setRange(10, 5000)
        self.minColonyArea.setValue(self.state.get('minColonyAreaPx', 200))
        colonyForm.addRow('Min colony area (px):', self.minColonyArea)

        self.propRadius = QSpinBox()
        self.propRadius.setRange(1, 99999)
        self.propRadius.setValue(self.state.get('propRadiusPx', 25))
        colonyForm.addRow('Propagation radius (px):', self.propRadius)

        self.pxToUm = QDoubleSpinBox()
        self.pxToUm.setRange(0.0, 1000.0)
        self.pxToUm.setDecimals(4)
        self.pxToUm.setSingleStep(0.01)
        self.pxToUm.setSpecialValueText('Auto (TIFF metadata / px)')
        self.pxToUm.setValue(float(self.state.get('pxToUm') or 0.0))
        self.pxToUm.setToolTip(
            'Optional manual pixel-to-micron conversion (µm/px). Leave at Auto to '
            'read from TIFF metadata (Cytation, OME-TIFF, ImageJ/TIFF resolution) '
            'or fall back to explicit pixel units (_px / _px2) when absent.'
        )
        colonyForm.addRow('Pixel size (µm/px):', self.pxToUm)

        self.colonyParamsGroup.setLayout(colonyForm)
        self._updateBlankVisibility()
        self.colonyParamsGroup.setVisible(
            self.state.get('colonyTracking', False)
            or self.state.get('colonyFeats', False)
        )
        layout.addWidget(self.colonyParamsGroup)

        umapGroup = _CollapsibleGroupBox('UMAP Generation', expanded=False)
        umapForm = QFormLayout()

        umapHint = QLabel(
            'Embeds wells from master_frame_features.csv with UMAP. '
            'Coloring uses a per-plate "*layout*.csv" sidecar if present, '
            'else falls back to the Conditions tab.'
        )
        umapHint.setWordWrap(True)
        umapHint.setStyleSheet('color: gray; font-size: 11px;')
        umapForm.addRow(umapHint)

        self.umapStatic = QCheckBox('Generate static UMAP (canonical PNG + 3x3 grid)')
        self.umapStatic.setChecked(self.state.get('umapStatic', False))
        umapForm.addRow(self.umapStatic)

        self.umapInteractive = QCheckBox('Generate interactive UMAP (HTML viewer)')
        self.umapInteractive.setChecked(self.state.get('umapInteractive', False))
        umapForm.addRow(self.umapInteractive)

        self.umapColumnName = QLineEdit()
        self.umapColumnName.setPlaceholderText('blank = first non-wellId column')
        self.umapColumnName.setText(self.state.get('umapColumnName', ''))
        umapForm.addRow('Color by column:', self.umapColumnName)

        umapGroup.setLayout(umapForm)
        layout.addWidget(umapGroup)

        perfGroup = _CollapsibleGroupBox('Performance', expanded=False)
        perfForm = QFormLayout()

        cap = _maxWorkers()
        self.workers = QSpinBox()
        self.workers.setRange(1, cap)
        self.workers.setValue(min(self.state.get('workers', 4), cap))
        perfForm.addRow('Workers:', self.workers)

        coresLabel = QLabel(f'(max {cap}, from {os.cpu_count()} cores)')
        coresLabel.setStyleSheet('color: gray; font-size: 11px;')
        perfForm.addRow('', coresLabel)

        perfGroup.setLayout(perfForm)
        layout.addWidget(perfGroup)

        # ── NAS Mirror — collapsed by default ──────────────────────────────
        nasGroup = _CollapsibleGroupBox('NAS Mirror', expanded=False)
        nasLayout = QVBoxLayout()

        nasHint = QLabel(
            'Stage phase-1 outputs to a local disk during processing, then '
            'rsync each plate to the NAS mirror after that plate completes '
            'and delete the local copy. Much faster than writing directly to '
            'NAS because batched sequential transfers beat per-file SMB writes. '
            '\n\n'
            'Staging location: if outputDir is empty or appears to be on the '
            'same network mount as the NAS destination, a local staging dir is '
            'auto-created under ~/biofilm-staging-<timestamp>/ and cleaned up '
            'at the end of the run. Otherwise outputDir is used as-is.'
        )
        nasHint.setWordWrap(True)
        nasHint.setStyleSheet('color: gray; font-size: 11px;')
        nasLayout.addWidget(nasHint)

        self.nasMirrorEnabled = QCheckBox('Mirror outputs to NAS after each plate (then delete local)')
        self.nasMirrorEnabled.setChecked(self.state.get('nasMirrorEnabled', False))
        nasLayout.addWidget(self.nasMirrorEnabled)

        nasPathRow = QHBoxLayout()
        nasPathRow.addWidget(QLabel('NAS mirror dir:'))
        self.nasMirrorDir = QLineEdit()
        self.nasMirrorDir.setText(self.state.get('nasMirrorDir', ''))
        self.nasMirrorDir.setPlaceholderText('/path/to/network/share/destination')
        nasPathRow.addWidget(self.nasMirrorDir, stretch=1)
        nasBrowseBtn = QPushButton('Browse…')
        nasBrowseBtn.clicked.connect(self._browseNasMirrorDir)
        nasPathRow.addWidget(nasBrowseBtn)
        nasLayout.addLayout(nasPathRow)

        self.nasMirrorLean = QCheckBox(
            'Lean mirror: skip large intermediates on NAS '
            '(registered_raw.tif, masks.npz, trackedLabels.npz — ~halves NAS footprint; '
            'trade-off: NAS copy cannot re-run tracking / colony features)'
        )
        self.nasMirrorLean.setChecked(self.state.get('nasMirrorLean', False))
        nasLayout.addWidget(self.nasMirrorLean)

        nasGroup.setLayout(nasLayout)
        layout.addWidget(nasGroup)

        outputGroup = _CollapsibleGroupBox('Saved Outputs (Advanced)', expanded=False)
        outputForm = QFormLayout()

        # NOTE: saveRegistered IS honored — unchecking it makes the pipeline skip
        # the `_registered_raw.tif` write entirely (it is not written and then
        # deleted), which roughly halves write volume. No stage depends on it
        # (tracking reads the masks, features read _processed.tif), so it is
        # independent of the analysis checkboxes.
        # saveProcessed / saveMasks are still stored-only placeholders: both
        # artifacts are always written. Every downstream stage needs one or the
        # other, so there is no configuration in which skipping them is useful.

        self.saveRegistered = QCheckBox('Keep registered raw stacks (.tif)')
        self.saveRegistered.setChecked(self.state.get('saveRegistered', True))
        outputForm.addRow(self.saveRegistered)

        self.saveProcessed = QCheckBox('Keep processed images (.tif)')
        self.saveProcessed.setChecked(self.state.get('saveProcessed', True))
        outputForm.addRow(self.saveProcessed)

        self.saveMasks = QCheckBox('Keep binary masks (.npz)')
        self.saveMasks.setChecked(self.state.get('saveMasks', True))
        outputForm.addRow(self.saveMasks)


        outputGroup.setLayout(outputForm)
        layout.addWidget(outputGroup)

        # NO trailing addStretch() — with a QScrollArea wrapping this layout,
        # an end stretch can let groups compress instead of triggering a
        # scrollbar. Without it, the inner widget claims its natural height
        # and the scrollbar appears as expected when content overflows.

    def _connectSignals(self):
        self.saveOverlays.toggled.connect(
            lambda v: self.state.set('saveOverlays', v))
        self.wholeImage.toggled.connect(self._onWholeImage)
        self.colonyTracking.toggled.connect(self._onColonyTracking)
        self.colonyFeats.toggled.connect(self._onColonyFeats)

        self.blockDiam.valueChanged.connect(self._onBlockDiam)
        self.fixedThresh.valueChanged.connect(
            lambda v: self.state.set('fixedThresh', v))
        self.dustCorrection.toggled.connect(
            lambda v: self.state.set('dustCorrection', v))
        self.skipFirstFrame.toggled.connect(
            lambda v: self.state.set('skipFirstFrame', v))
        self.blankNFrames.valueChanged.connect(
            lambda v: self.state.set('blankNFrames', v))
        self.blankMode.currentIndexChanged.connect(self._onBlankModeChanged)
        self.blankWells.editingFinished.connect(self._onBlankWellsEdited)
        self.imaxPath.editingFinished.connect(
            lambda: self.state.set('imaxPath', self.imaxPath.text().strip()))
        self.iminPath.editingFinished.connect(
            lambda: self.state.set('iminPath', self.iminPath.text().strip()))
        self.blankFromPlate.editingFinished.connect(
            lambda: self.state.set('blankFromPlate', self.blankFromPlate.text().strip()))
        self.fftStride.valueChanged.connect(
            lambda v: self.state.set('fftStride', v))
        self.downsample.valueChanged.connect(
            lambda v: self.state.set('downsample', v))
        self.shiftThresh.valueChanged.connect(
            lambda v: self.state.set('shiftThresh', v))

        self.minColonyArea.valueChanged.connect(
            lambda v: self.state.set('minColonyAreaPx', v))
        self.propRadius.valueChanged.connect(
            lambda v: self.state.set('propRadiusPx', v))
        self.pxToUm.valueChanged.connect(
            lambda v: self.state.set('pxToUm', float(v) if v > 0 else None))

        self.umapStatic.toggled.connect(
            lambda v: self.state.set('umapStatic', v))
        self.umapInteractive.toggled.connect(
            lambda v: self.state.set('umapInteractive', v))
        self.umapColumnName.editingFinished.connect(
            lambda: self.state.set('umapColumnName', self.umapColumnName.text().strip()))

        self.workers.valueChanged.connect(
            lambda v: self.state.set('workers', v))

        self.saveRegistered.toggled.connect(
            lambda v: self.state.set('saveRegistered', v))
        self.saveProcessed.toggled.connect(
            lambda v: self.state.set('saveProcessed', v))
        self.saveMasks.toggled.connect(
            lambda v: self.state.set('saveMasks', v))
        self.saveProcessedVideo.toggled.connect(
            lambda v: self.state.set('saveProcessedVideo', v))
        self.nasMirrorEnabled.toggled.connect(
            lambda v: self.state.set('nasMirrorEnabled', v))
        self.nasMirrorDir.editingFinished.connect(
            lambda: self.state.set('nasMirrorDir', self.nasMirrorDir.text().strip()))
        self.nasMirrorLean.toggled.connect(
            lambda v: self.state.set('nasMirrorLean', v))

        self.saveProcessed.toggled.connect(self._enforceOutputDeps)
        self.saveRegistered.toggled.connect(self._enforceOutputDeps)

    def _onBlockDiam(self, val):
        if val % 2 == 0:
            self.blockDiam.setValue(val + 1)
            return
        self.state.set('blockDiam', val)

    def _onWholeImage(self, checked):
        self.state.set('wholeImageFeats', checked)
        if checked and not self.saveProcessed.isChecked():
            self.saveProcessed.setChecked(True)

    def _onColonyTracking(self, checked):
        self.state.set('colonyTracking', checked)
        if not checked and self.colonyFeats.isChecked():
            self.colonyTracking.setChecked(True)
            return
        if checked:
            if not self.saveMasks.isChecked():
                self.saveMasks.setChecked(True)
        self._updateBlankVisibility()
        self.colonyParamsGroup.setVisible(
            checked or self.colonyFeats.isChecked()
        )

    def _onColonyFeats(self, checked):
        self.state.set('colonyFeats', checked)
        if checked:
            if not self.colonyTracking.isChecked():
                self.colonyTracking.setChecked(True)
            if not self.saveMasks.isChecked():
                self.saveMasks.setChecked(True)
        self._updateBlankVisibility()
        self.colonyParamsGroup.setVisible(
            checked or self.colonyTracking.isChecked()
        )

    def _enforceOutputDeps(self):
        """Prevent unchecking outputs that active features depend on."""
        if self.wholeImage.isChecked() and not self.saveProcessed.isChecked():
            self.saveProcessed.setChecked(True)
        if self.colonyFeats.isChecked() or self.colonyTracking.isChecked():
            if not self.saveMasks.isChecked():
                self.saveMasks.setChecked(True)
        if self.colonyFeats.isChecked() and not self.colonyTracking.isChecked():
            self.colonyTracking.setChecked(True)

    def _onStateChangedMag(self):
        """Refresh mag combo when magnifications change in Setup tab."""
        self._refreshMagCombo()

    def _refreshMagCombo(self):
        magSetting = self.state.get('magnification', 'all')
        plateMeta = self.state.get('plateMeta', {})
        mags = []
        if isinstance(magSetting, list):
            mags = list(magSetting)
        elif isinstance(magSetting, str) and magSetting != 'all':
            mags = [magSetting]
        else:
            # When magnification == 'all', include every suffix detected in plateMeta
            # so users can still configure per-magnification overrides (e.g. pxToUm).
            for meta in plateMeta.values():
                for suf in meta:
                    if suf not in mags:
                        mags.append(suf)

        for m in self.state.get('magParams', {}):
            if m not in mags:
                mags.append(m)

        # Build "4x (_02)" style labels from plateMeta; when plates disagree
        # on a suffix, show "4x/10x (_02)". The combo's stored data is still
        # the bare suffix — the label is display-only.
        suffixObjs = {}
        for meta in plateMeta.values():
            for suf, m in meta.items():
                obj = m.get('objective')
                if obj is not None:
                    suffixObjs.setdefault(suf, set()).add(obj)

        manualObj = self.state.get('objective')
        prev = self.magOverrideCombo.currentData()
        self.magOverrideCombo.blockSignals(True)
        self.magOverrideCombo.clear()
        for m in sorted(set(mags)):
            objs = suffixObjs.get(m)
            if objs:
                objLabel = '/'.join(f'{o}x' for o in sorted(objs))
                label = f'{objLabel} ({m})'
            elif manualObj:
                label = f'{int(manualObj)}x ({m})'
            else:
                label = m
            self.magOverrideCombo.addItem(label, m)
        idx = self.magOverrideCombo.findData(prev)
        if idx >= 0:
            self.magOverrideCombo.setCurrentIndex(idx)
        self.magOverrideCombo.blockSignals(False)

    def _refreshMagOverridesList(self):
        self.magOverridesList.clear()
        magParams = self.state.get('magParams', {})
        for mag, params in sorted(magParams.items()):
            parts = [f'{k}={v}' for k, v in sorted(params.items())]
            self.magOverridesList.addItem(f'{mag}: {", ".join(parts)}')

    def _saveMagOverride(self):
        mag = self.magOverrideCombo.currentData()
        if not mag:
            return
        magParams = self.state.get('magParams', {})
        override = {
            'blockDiam': self.blockDiam.value(),
            'fixedThresh': self.fixedThresh.value(),
            'dustCorrection': self.dustCorrection.isChecked(),
            'minColonyAreaPx': self.minColonyArea.value(),
            'propRadiusPx': self.propRadius.value(),
        }
        if self.pxToUm.value() > 0:
            override['pxToUm'] = self.pxToUm.value()
        magParams[mag] = override
        self.state.set('magParams', magParams)
        self._refreshMagOverridesList()

    def _loadMagOverride(self):
        """Load a saved override's values into the parameter widgets for editing."""
        mag = self.magOverrideCombo.currentData()
        if not mag:
            return
        magParams = self.state.get('magParams', {})
        if mag not in magParams:
            return
        p = magParams[mag]
        for w in [self.blockDiam, self.fixedThresh, self.dustCorrection,
                  self.minColonyArea, self.propRadius, self.pxToUm]:
            w.blockSignals(True)
        self.blockDiam.setValue(p.get('blockDiam', self.state.get('blockDiam', 101)))
        self.fixedThresh.setValue(p.get('fixedThresh', self.state.get('fixedThresh', 0.04)))
        self.dustCorrection.setChecked(p.get('dustCorrection', self.state.get('dustCorrection', True)))
        self.minColonyArea.setValue(p.get('minColonyAreaPx', self.state.get('minColonyAreaPx', 200)))
        self.propRadius.setValue(p.get('propRadiusPx', self.state.get('propRadiusPx', 25)))
        self.pxToUm.setValue(float(p.get('pxToUm', self.state.get('pxToUm')) or 0.0))
        for w in [self.blockDiam, self.fixedThresh, self.dustCorrection,
                  self.minColonyArea, self.propRadius, self.pxToUm]:
            w.blockSignals(False)
        # Keep AppState in sync with the loaded widget values so Save/Start
        # never silently write the previous defaults.
        self.commitPendingEdits()

    def commitPendingEdits(self):
        """Flush any uncommitted spinbox/line-edit text into AppState."""
        from multiWellAnalysis.processing.blanking import parseBlankWellIds
        for spin in (
            self.blockDiam, self.fixedThresh, self.fftStride, self.downsample,
            self.shiftThresh, self.minColonyArea, self.propRadius, self.pxToUm, self.workers,
            self.blankNFrames,
        ):
            spin.interpretText()
        if self.blockDiam.value() % 2 == 0:
            self.blockDiam.setValue(self.blockDiam.value() + 1)

        updates = {
            'blockDiam': self.blockDiam.value(),
            'fixedThresh': self.fixedThresh.value(),
            'dustCorrection': self.dustCorrection.isChecked(),
            'skipFirstFrame': self.skipFirstFrame.isChecked(),
            'blankNFrames': self.blankNFrames.value(),
            'blankMode': self.blankMode.currentData() or 'early_frames',
            'blankWells': parseBlankWellIds(self.blankWells.text()),
            'imaxPath': self.imaxPath.text().strip(),
            'iminPath': self.iminPath.text().strip(),
            'blankFromPlate': self.blankFromPlate.text().strip(),
            'fftStride': self.fftStride.value(),
            'downsample': self.downsample.value(),
            'shiftThresh': self.shiftThresh.value(),
            'minColonyAreaPx': self.minColonyArea.value(),
            'propRadiusPx': self.propRadius.value(),
            'pxToUm': float(self.pxToUm.value()) if self.pxToUm.value() > 0 else None,
            'workers': self.workers.value(),
            'umapColumnName': self.umapColumnName.text().strip(),
            'nasMirrorDir': self.nasMirrorDir.text().strip(),
        }
        for k, v in updates.items():
            if self.state.get(k) != v:
                self.state.set(k, v)

    def _deleteMagOverride(self):
        mag = self.magOverrideCombo.currentData()
        if not mag:
            return
        magParams = self.state.get('magParams', {})
        magParams.pop(mag, None)
        self.state.set('magParams', magParams)
        self._refreshMagOverridesList()

    def _setComboByData(self, combo, value):
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _updateBlankVisibility(self):
        from multiWellAnalysis.processing.blanking import BLANK_MODE_DESCRIPTIONS
        mode = self.blankMode.currentData() or 'early_frames'
        isWells = (mode == 'blank_wells')
        isExt = (mode == 'external_ref')
        self._blankModeDesc.setText(BLANK_MODE_DESCRIPTIONS.get(mode, ''))
        self._blankNFramesLabel.setVisible(mode != 'od_free')
        self.blankNFrames.setVisible(mode != 'od_free')
        self._blankWellsLabel.setVisible(isWells)
        self.blankWells.setVisible(isWells)
        self._imaxLabel.setVisible(isExt)
        self._imaxRow.setVisible(isExt)
        self._iminLabel.setVisible(isExt)
        self._iminRow.setVisible(isExt)
        self._blankFromPlateLabel.setVisible(isExt)
        self._blankFromPlateRow.setVisible(isExt)

    def _onBlankModeChanged(self):
        mode = self.blankMode.currentData() or 'early_frames'
        self.state.set('blankMode', mode)
        self._updateBlankVisibility()
        # Disable dust correction automatically when switching away from empty frame-0 mode
        if mode != 'early_frames' and self.dustCorrection.isChecked():
            self.dustCorrection.setChecked(False)

    def _onBlankWellsEdited(self):
        from multiWellAnalysis.processing.blanking import parseBlankWellIds
        wells = parseBlankWellIds(self.blankWells.text())
        self.state.set('blankWells', wells)

    def _browseFile(self, lineEdit, stateKey, title):
        start = lineEdit.text() or self.state.get('rootDir', '') or os.path.expanduser('~')
        path, _ = QFileDialog.getOpenFileName(self, title, start, 'TIFF (*.tif *.tiff);;All (*)')
        if path:
            lineEdit.setText(path)
            self.state.set(stateKey, path)

    def _browseBlankPlateDir(self):
        start = self.blankFromPlate.text() or self.state.get('rootDir', '') or os.path.expanduser('~')
        d = QFileDialog.getExistingDirectory(self, 'Select prior-session blank plate', start)
        if d:
            self.blankFromPlate.setText(d)
            self.state.set('blankFromPlate', d)

    def _browseNasMirrorDir(self):
        start = self.nasMirrorDir.text() or self.state.get('rootDir', '') or os.path.expanduser('~')
        d = QFileDialog.getExistingDirectory(self, 'Select NAS mirror destination', start)
        if d:
            self.nasMirrorDir.setText(d)
            self.state.set('nasMirrorDir', d)

    def refreshFromState(self):
        """Sync all widgets to current state (call after loading a config)."""
        widgets = [
            self.saveOverlays, self.wholeImage, self.colonyTracking,
            self.colonyFeats, self.dustCorrection, self.saveRegistered,
            self.saveProcessed, self.saveMasks, self.saveProcessedVideo,
            self.nasMirrorEnabled, self.nasMirrorDir, self.nasMirrorLean,
            self.blockDiam, self.fixedThresh,
            self.skipFirstFrame, self.blankNFrames,
            self.blankMode, self.blankWells, self.imaxPath, self.iminPath, self.blankFromPlate,
            self.fftStride, self.downsample, self.shiftThresh,
            self.minColonyArea, self.propRadius, self.pxToUm, self.workers,
            self.umapStatic, self.umapInteractive, self.umapColumnName,
        ]
        for w in widgets:
            w.blockSignals(True)

        self.saveOverlays.setChecked(self.state.get('saveOverlays', True))
        self.wholeImage.setChecked(self.state.get('wholeImageFeats', False))
        self.colonyTracking.setChecked(self.state.get('colonyTracking', False))
        self.colonyFeats.setChecked(self.state.get('colonyFeats', False))
        self.dustCorrection.setChecked(self.state.get('dustCorrection', True))
        self.saveRegistered.setChecked(self.state.get('saveRegistered', True))
        self.saveProcessed.setChecked(self.state.get('saveProcessed', True))
        self.saveMasks.setChecked(self.state.get('saveMasks', True))
        self.saveProcessedVideo.setChecked(self.state.get('saveProcessedVideo', False))
        self.nasMirrorEnabled.setChecked(self.state.get('nasMirrorEnabled', False))
        self.nasMirrorDir.setText(self.state.get('nasMirrorDir', ''))
        self.nasMirrorLean.setChecked(self.state.get('nasMirrorLean', False))
        self.blockDiam.setValue(self.state.get('blockDiam', 101))
        self.fixedThresh.setValue(self.state.get('fixedThresh', 0.04))
        self.skipFirstFrame.setChecked(self.state.get('skipFirstFrame', False))
        self.blankNFrames.setValue(self.state.get('blankNFrames', 5))
        self._setComboByData(self.blankMode, self.state.get('blankMode', 'early_frames'))
        bw = self.state.get('blankWells') or []
        self.blankWells.setText(', '.join(bw) if isinstance(bw, list) else str(bw))
        self.imaxPath.setText(self.state.get('imaxPath', ''))
        self.iminPath.setText(self.state.get('iminPath', ''))
        self.blankFromPlate.setText(self.state.get('blankFromPlate', ''))
        self.fftStride.setValue(self.state.get('fftStride', 1))
        self.downsample.setValue(self.state.get('downsample', 4))
        self.shiftThresh.setValue(self.state.get('shiftThresh', 50))
        self.minColonyArea.setValue(self.state.get('minColonyAreaPx', 200))
        self.propRadius.setValue(self.state.get('propRadiusPx', 25))
        self.pxToUm.setValue(float(self.state.get('pxToUm') or 0.0))
        self.workers.setValue(min(self.state.get('workers', 4), _maxWorkers()))
        self.umapStatic.setChecked(self.state.get('umapStatic', False))
        self.umapInteractive.setChecked(self.state.get('umapInteractive', False))
        self.umapColumnName.setText(self.state.get('umapColumnName', ''))

        for w in widgets:
            w.blockSignals(False)

        self._updateBlankVisibility()
        self.colonyParamsGroup.setVisible(
            self.state.get('colonyTracking', False) or self.state.get('colonyFeats', False)
        )
        self._refreshMagCombo()
        self._refreshMagOverridesList()
