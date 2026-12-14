import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree
from skimage.measure import regionprops, regionprops_table
from scipy.ndimage import binary_dilation
from skimage.morphology import disk


def _unitScale(pxToUm):
    """Return (lenScale, areaScale, lenSuffix, areaSuffix).

    When pxToUm is None, features remain in native pixel units with explicit
    `_px` / `_px2` column names so uncalibrated data is never mislabelled as µm.
    """
    if pxToUm is None:
        return 1.0, 1.0, 'px', 'px2'
    scale = float(pxToUm)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f'pxToUm must be positive or None, got {pxToUm!r}')
    return scale, scale ** 2, 'um', 'um2'


def addColonyNeighborFeatures(colonyDf, pxToUm=None, k=5):
    lenScale, areaScale, lenUnit, areaUnit = _unitScale(pxToUm)
    n = len(colonyDf)
    if n < 2:
        colonyDf[f'nnDistance1_{lenUnit}'] = np.nan
        colonyDf[f'nnDistanceMeanK_{lenUnit}'] = np.nan
        colonyDf[f'nnDistanceVarK_{areaUnit}'] = np.nan
        return colonyDf

    coords = colonyDf[['centroidX_px', 'centroidY_px']].values
    nNeighbors = min(k + 1, n)

    nbrs = NearestNeighbors(n_neighbors=nNeighbors, algorithm='kd_tree').fit(coords)
    dists, _ = nbrs.kneighbors(coords)

    colonyDf[f'nnDistance1_{lenUnit}'] = dists[:, 1] * lenScale
    colonyDf[f'nnDistanceMeanK_{lenUnit}'] = dists[:, 1:].mean(axis=1) * lenScale
    colonyDf[f'nnDistanceVarK_{areaUnit}'] = dists[:, 1:].var(axis=1) * areaScale

    return colonyDf


def addColonyGraphFeatures(colonyDf, pxToUm=None):
    lenScale, _, lenUnit, _ = _unitScale(pxToUm)
    n = len(colonyDf)
    if n < 2:
        colonyDf[['mstDegree', f'mstEdgeMean_{lenUnit}', f'mstEdgeMax_{lenUnit}']] = [0, np.nan, np.nan]
        return colonyDf

    coords = colonyDf[['centroidX_px', 'centroidY_px']].values
    distMat = squareform(pdist(coords))
    mst = minimum_spanning_tree(distMat).tocoo()

    degrees = np.zeros(n, dtype=int)
    edgeSums = np.zeros(n)
    edgeMax = np.zeros(n)

    for i, j, w in zip(mst.row, mst.col, mst.data):
        degrees[i] += 1
        degrees[j] += 1
        edgeSums[i] += w
        edgeSums[j] += w
        edgeMax[i] = max(edgeMax[i], w)
        edgeMax[j] = max(edgeMax[j], w)

    colonyDf['mstDegree'] = degrees
    colonyDf[f'mstEdgeMean_{lenUnit}'] = np.where(degrees > 0, (edgeSums / degrees) * lenScale, np.nan)
    colonyDf[f'mstEdgeMax_{lenUnit}'] = np.where(degrees > 0, edgeMax * lenScale, np.nan)

    return colonyDf


def extractColonyGeometry(labels, rawImg, pxToUm=None):
    lenScale, areaScale, lenUnit, areaUnit = _unitScale(pxToUm)

    props = regionprops_table(
        labels,
        intensity_image=rawImg,
        properties=[
            'label','area','perimeter','convex_area','bbox_area',
            'major_axis_length','minor_axis_length','eccentricity',
            'orientation','euler_number','centroid',
            'intensity_mean','intensity_max'
        ]
    )

    df = pd.DataFrame(props)

    df.rename(columns={
        'label': 'colonyId',
        'centroid-0': 'centroidY_px',
        'centroid-1': 'centroidX_px',
        'intensity_mean': 'meanIntensity',
        'intensity_max': 'maxIntensity'
    }, inplace=True)

    df[f'area_{areaUnit}'] = df['area'] * areaScale
    df[f'perimeter_{lenUnit}'] = df['perimeter'] * lenScale
    df[f'convexHullArea_{areaUnit}'] = df['convex_area'] * areaScale
    df[f'boundingBoxArea_{areaUnit}'] = df['bbox_area'] * areaScale
    df[f'majorAxisLength_{lenUnit}'] = df['major_axis_length'] * lenScale
    df[f'minorAxisLength_{lenUnit}'] = df['minor_axis_length'] * lenScale

    df['extent'] = df['area'] / df['bbox_area']
    df['solidity'] = df['area'] / df['convex_area']
    df['aspectRatio'] = df['major_axis_length'] / df['minor_axis_length']
    df['circularity'] = 4 * np.pi * df['area'] / (df['perimeter'] ** 2)
    df['perimeterAreaRatio'] = df['perimeter'] / df['area']

    df['integratedIntensity'] = df['meanIntensity'] * df['area']
    df['maxMeanIntensityRatio'] = df['maxIntensity'] / df['meanIntensity']

    df['nHoles'] = 1 - df['euler_number']
    df['holeAreaFraction'] = np.where(df['nHoles'] > 0, 1 - df['solidity'], 0)

    df = df.drop(columns=[
        'area','perimeter','convex_area','bbox_area',
        'major_axis_length','minor_axis_length','euler_number'
    ])

    return df


def addColonySpatialFeatures(colonyDf, pxToUm=None):
    lenScale, _, lenUnit, _ = _unitScale(pxToUm)
    if colonyDf.empty:
        colonyDf[f'distanceToCenter_{lenUnit}'] = []
        colonyDf['angleToCenter_rad'] = []
        return colonyDf

    centerX = colonyDf['centroidX_px'].mean()
    centerY = colonyDf['centroidY_px'].mean()

    dx = colonyDf['centroidX_px'] - centerX
    dy = colonyDf['centroidY_px'] - centerY

    colonyDf[f'distanceToCenter_{lenUnit}'] = np.sqrt(dx ** 2 + dy ** 2) * lenScale
    colonyDf['angleToCenter_rad'] = np.arctan2(dy, dx)

    return colonyDf


def addColonyIntensityMassFeatures(colonyDf, labels, rawImg, pxToUm=None):
    lenScale, _, lenUnit, _ = _unitScale(pxToUm)
    props = {p.label: p for p in regionprops(labels, intensity_image=rawImg)}

    colonyDf[f'centroidOffset_{lenUnit}'] = np.nan
    colonyDf['centroidOffsetNorm'] = np.nan

    for i, cid in enumerate(colonyDf['colonyId'].astype(int)):
        prop = props.get(cid)
        if prop is None:
            continue

        ys, xs = np.nonzero(prop.image)
        xs = xs + prop.bbox[1]
        ys = ys + prop.bbox[0]
        vals = prop.intensity_image[prop.image]

        if vals.size == 0:
            continue

        weights = vals.astype(float)
        cx = np.sum(xs * weights) / weights.sum()
        cy = np.sum(ys * weights) / weights.sum()

        dx = cx - prop.centroid[1]
        dy = cy - prop.centroid[0]
        off_px = np.sqrt(dx*dx + dy*dy)

        colonyDf.loc[i, f'centroidOffset_{lenUnit}'] = off_px * lenScale
        colonyDf.loc[i, 'centroidOffsetNorm'] = off_px / np.sqrt(prop.area / np.pi)

    return colonyDf


def extractBackgroundIntensityFeatures(rawImg, labels, dilateRadius=5):
    binaryColonies = labels > 0
    dilated = binary_dilation(binaryColonies, disk(dilateRadius))
    bgMask = (~dilated)
    vals = rawImg[bgMask]

    if vals.size == 0:
        return {
            'bgMeanIntensity': np.nan,
            'bgMedianIntensity': np.nan,
            'bgStdIntensity': np.nan,
            'bgP10Intensity': np.nan,
            'bgP90Intensity': np.nan,
            'bgCV': np.nan
        }

    mean = vals.mean()
    std = vals.std()

    return {
        'bgMeanIntensity': mean,
        'bgMedianIntensity': np.median(vals),
        'bgStdIntensity': std,
        'bgP10Intensity': np.percentile(vals, 10),
        'bgP90Intensity': np.percentile(vals, 90),
        'bgCV': std / mean if mean > 0 else np.nan
    }
