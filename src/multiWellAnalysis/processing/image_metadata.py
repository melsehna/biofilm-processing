#!/usr/bin/env python3
"""
Read per-image acquisition metadata from Cytation5/BioSpa TIFF files.

Cytation5 stores acquisition parameters as XML in the ImageDescription TIFF tag.
This module extracts objective magnification and pixel→micron conversion from that XML.
"""

import re
from xml.etree import ElementTree as ET

# ElementTree expands internal entities without limit, so a crafted header can
# amplify a few bytes into gigabytes and stall a run. Cytation headers are a few
# KB with no DTD, so rejecting both is cheaper than a DTD-aware parser dep.
_MAX_METADATA_BYTES = 4 * 1024 * 1024
_DOCTYPE_RE = re.compile(r'<!\s*(DOCTYPE|ENTITY)', re.IGNORECASE)


def _parseMetadataXml(xmlStr, tifPath):
    """Parse a Cytation ImageDescription payload, refusing DTD/entity content."""
    size = len(xmlStr.encode('utf-8', 'ignore')) if isinstance(xmlStr, str) else len(xmlStr)
    if size > _MAX_METADATA_BYTES:
        raise ValueError(
            f'ImageDescription metadata in {tifPath} is {size} bytes '
            f'(limit {_MAX_METADATA_BYTES}); refusing to parse.'
        )
    probe = xmlStr if isinstance(xmlStr, str) else xmlStr.decode('utf-8', 'ignore')
    if _DOCTYPE_RE.search(probe):
        raise ValueError(
            f'ImageDescription metadata in {tifPath} contains a DTD or entity '
            f'declaration; refusing to parse (Cytation headers never do).'
        )
    return ET.fromstring(xmlStr)


def readCytationMeta(tifPath):
    """Read objective magnification and px→μm from a Cytation5 TIFF.

    Reads the BTIImageMetaData XML stored in the ImageDescription tag.
    Only opens the first page; does not load pixel data.

    Parameters
    ----------
    tifPath : str
        Path to any single-frame Cytation5 TIFF.

    Returns
    -------
    dict with:
        'objective' : int   — objective magnification (e.g. 4, 10, 20, 40)
        'pxToUm'   : float  — microns per pixel (e.g. 0.697 for 10x)

    Raises
    ------
    ValueError  if the expected XML fields are missing or can't be parsed.
    """
    import tifffile

    with tifffile.TiffFile(tifPath) as tif:
        page = tif.pages[0]
        if 270 not in page.tags:
            raise ValueError(f'No ImageDescription tag in {tifPath}')
        xmlStr = page.tags[270].value

    root = _parseMetadataXml(xmlStr, tifPath)
    acq = root.find('ImageAcquisition')
    if acq is None:
        raise ValueError(f'No <ImageAcquisition> element in metadata of {tifPath}')

    def _get(elem, tag):
        node = elem.find(tag)
        if node is None:
            raise ValueError(f'Missing <{tag}> in ImageAcquisition metadata of {tifPath}')
        return node.text.strip()

    objective = int(_get(acq, 'ObjectiveSize'))
    pixelWidth = int(_get(acq, 'PixelWidth'))
    imageWidthMicrons = float(_get(acq, 'ImageWidthMicrons'))

    if pixelWidth == 0:
        raise ValueError(f'PixelWidth is 0 in {tifPath}')

    pxToUm = imageWidthMicrons / pixelWidth

    return {'objective': objective, 'pxToUm': pxToUm}


_UNIT_TO_UM = {
    'nm': 1e-3,
    'nanometer': 1e-3,
    'nanometers': 1e-3,
    'um': 1.0,
    'µm': 1.0,
    'μm': 1.0,
    'micron': 1.0,
    'microns': 1.0,
    'micrometer': 1.0,
    'micrometers': 1.0,
    'mm': 1e3,
    'millimeter': 1e3,
    'millimeters': 1e3,
    'cm': 1e4,
    'centimeter': 1e4,
    'centimeters': 1e4,
    'm': 1e6,
    'meter': 1e6,
    'meters': 1e6,
}


def _rationalToFloat(val):
    if isinstance(val, tuple) and len(val) == 2:
        num, den = val
        return float(num) / float(den) if den else 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def _readOmeMeta(omeXml, tifPath):
    root = _parseMetadataXml(omeXml, tifPath)
    pxToUm = None
    objective = None
    for elem in root.iter():
        local = elem.tag.split('}')[-1]
        if local == 'Pixels' and pxToUm is None:
            rawX = elem.attrib.get('PhysicalSizeX')
            if rawX is not None:
                val = float(rawX)
                unit = (elem.attrib.get('PhysicalSizeXUnit') or 'µm').strip().lower()
                scale = _UNIT_TO_UM.get(unit)
                if val > 0 and scale is not None:
                    pxToUm = val * scale
        elif local == 'Objective' and objective is None:
            nom = elem.attrib.get('NominalMagnification')
            if nom is not None:
                try:
                    objective = int(round(float(nom)))
                except ValueError:
                    pass
    if pxToUm is None:
        raise ValueError(f'No valid PhysicalSizeX in OME metadata of {tifPath}')
    return {'objective': objective, 'pxToUm': pxToUm}


def readTiffScaleMeta(tifPath):
    """Read pixel scale (pxToUm) and optional objective from a TIFF.

    Tries in order:
      1. Cytation5 BTIImageMetaData XML (`readCytationMeta`)
      2. OME-TIFF XML (`PhysicalSizeX` / `PhysicalSizeXUnit`)
      3. ImageJ unit + `XResolution`, or standard TIFF `XResolution` + `ResolutionUnit`
         (centimeter or inch; unitless / NONE is ignored).

    Raises ValueError if no physical pixel-scale metadata is present.
    """
    import tifffile

    try:
        return readCytationMeta(tifPath)
    except (ValueError, ET.ParseError):
        pass

    with tifffile.TiffFile(tifPath) as tif:
        page = tif.pages[0]

        omeXml = getattr(tif, 'ome_metadata', None)
        if omeXml:
            try:
                return _readOmeMeta(omeXml, tifPath)
            except Exception:
                pass
        elif 270 in page.tags:
            desc = page.tags[270].value
            if isinstance(desc, bytes):
                desc = desc.decode('utf-8', 'ignore')
            if isinstance(desc, str) and '<OME' in desc:
                try:
                    return _readOmeMeta(desc, tifPath)
                except Exception:
                    pass

        xres = _rationalToFloat(page.tags[282].value) if 282 in page.tags else 0.0
        if xres > 0:
            ijMeta = getattr(tif, 'imagej_metadata', None) or {}
            ijUnit = str(ijMeta.get('unit', '')).strip().lower()
            if ijUnit in _UNIT_TO_UM:
                return {'objective': None, 'pxToUm': _UNIT_TO_UM[ijUnit] / xres}

            resUnit = page.tags[296].value if 296 in page.tags else 1
            # TIFF ResolutionUnit: 1=NONE, 2=INCH, 3=CENTIMETER
            unitInt = int(resUnit) if hasattr(resUnit, '__int__') else 1
            if unitInt == 3:
                return {'objective': None, 'pxToUm': 1e4 / xres}
            if unitInt == 2:
                return {'objective': None, 'pxToUm': 25400.0 / xres}

    raise ValueError(f'No physical pixel-scale metadata in {tifPath}')


_OUTPUT_DIR_NAMES = {
    'processedimages', 'processed_images', 'processed_images_py',
    'numerical_data', 'numerical_data_py',
    'results_images', 'results_data',
}

# Matches raw Cytation filenames: WELL_MAGSUFFIX_... e.g. "A10_02_1_1_Bright Field_001.tif"
_SUFFIX_FROM_NAME_RE = re.compile(r'^[A-P]\d+(_\d+)_')


_SAMPLE_WELLS = [
    'A1', 'A2', 'A5', 'A10', 'B1', 'B5', 'B10',
    'C1', 'C10', 'D1', 'E1', 'F1', 'G1', 'H1', 'H12',
]
_COMMON_SUFFIXES = [f'_{i:02d}' for i in range(2, 11)]
_CHANNEL_VARIANTS = ['Bright Field', 'Bright_Field']


def _probeByTargetedStat(directory):
    """Try to find one TIFF per suffix using direct path construction.

    Uses known Cytation naming convention (WELL_SUFFIX_1_1_CHANNEL_001.tif)
    with a sample of wells. Each check is a single stat call — much faster
    than listing a 10K-entry directory on NFS.

    Returns {suffix: path} for suffixes found, or {} if naming doesn't match.
    """
    import os
    found = {}
    for suffix in _COMMON_SUFFIXES:
        for well in _SAMPLE_WELLS:
            for channel in _CHANNEL_VARIANTS:
                path = os.path.join(directory, f'{well}{suffix}_1_1_{channel}_001.tif')
                if os.path.exists(path):
                    found[suffix] = path
                    break
            if suffix in found:
                break
    return found


def probePlateMeta(plateDir, logFn=None, maxDepth=2):
    """Probe one representative TIFF per magnification suffix on a single plate.

    Uses a two-tier strategy:
    1. **Targeted stat** — constructs expected filenames for a sample of wells
       and checks existence with single stat calls. This avoids listing large
       directories on NFS (~6ms vs ~700ms for 10K entries).
    2. **Streaming scandir fallback** — if targeted stat finds nothing (non-
       standard naming, nested directories), streams directory entries lazily.

    The suffix→objective mapping is per-plate, since different microscopes
    may place different objectives in different slots.

    Parameters
    ----------
    plateDir : str
        Path to a plate directory. TIFFs may live directly here or in a
        subdirectory up to `maxDepth` levels deep. Output directories
        ('processedImages', 'numericalData', etc.) are skipped.
    logFn : callable(str), optional
        Receives human-readable progress lines.
    maxDepth : int
        Maximum subdirectory depth to recurse.

    Returns
    -------
    dict[str, dict]  suffix → {'objective': int, 'pxToUm': float}
        e.g. {'_02': {'objective': 4, 'pxToUm': 1.7440}, ...}.
        Unreadable suffixes are omitted; if no TIFFs match the pattern,
        returns an empty dict.
    """
    import os

    def log(msg):
        if logFn:
            logFn(msg)

    # Tier 1: targeted stat on known filename patterns
    suffixFile = _probeByTargetedStat(plateDir)

    # Also check subdirectories (some plates organize by date/drawer)
    if not suffixFile and maxDepth > 0:
        try:
            with os.scandir(plateDir) as it:
                for entry in it:
                    if (entry.is_dir(follow_symlinks=False)
                            and not entry.name.startswith('.')
                            and entry.name.lower() not in _OUTPUT_DIR_NAMES):
                        subResult = _probeByTargetedStat(entry.path)
                        for suf, path in subResult.items():
                            suffixFile.setdefault(suf, path)
        except (PermissionError, OSError):
            pass

    # Tier 2: streaming scandir fallback (non-standard naming)
    if not suffixFile:
        def _scan(d, depth):
            subdirs = []
            try:
                with os.scandir(d) as it:
                    for entry in it:
                        if entry.is_dir(follow_symlinks=False):
                            if (not entry.name.startswith('.')
                                    and entry.name.lower() not in _OUTPUT_DIR_NAMES):
                                subdirs.append(entry.path)
                            continue
                        if not entry.name.lower().endswith('.tif'):
                            continue
                        m = _SUFFIX_FROM_NAME_RE.match(entry.name)
                        if m:
                            suffixFile.setdefault(m.group(1), entry.path)
            except (PermissionError, OSError):
                return
            if depth < maxDepth:
                for subdir in subdirs:
                    _scan(subdir, depth + 1)

        _scan(plateDir, 0)

    if not suffixFile:
        log(f'  {os.path.basename(plateDir)}: no Cytation-pattern TIFFs found')
        return {}

    result = {}
    for suffix in sorted(suffixFile):
        tifPath = suffixFile[suffix]
        try:
            meta = readTiffScaleMeta(tifPath)
            result[suffix] = meta
            objStr = f'{meta["objective"]}x' if meta.get('objective') is not None else 'unknown mag'
            log(f'  {os.path.basename(plateDir)} {suffix}: '
                f'{objStr}, {meta["pxToUm"]:.4f} μm/px')
        except Exception as e:
            # Keep the discovered suffix even when TIFF scale metadata is absent
            # so Setup / Parameters magnification selectors still populate.
            result[suffix] = {'objective': None, 'pxToUm': None}
            log(f'  {os.path.basename(plateDir)} {suffix}: no TIFF scale metadata ({e})')

    return result
