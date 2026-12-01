"""Official MVTec 3D-AD PRO evaluation.

Implements the MVTec released evaluation code exactly (pro_curve_util.compute_pro,
generic_util.trapezoid, evaluate_experiment integration); refer to that
repository's LICENSE for the copyright of the protocol itself.

One curve, several integration limits: compute_pro_auc integrates the SAME
exact curve at each requested FPR limit, so multiple PRO columns cost a single
curve computation. `approximate=True` downsamples maps+masks for a fast
approximate variant, clearly separate from the official numbers.
"""

from bisect import bisect

import numpy as np
from scipy.ndimage import label


def compute_pro(anomaly_maps, ground_truth_maps):
    """Exact PRO curve: FPR/PRO pairs with unique-score points, (0,0) and (1,1) ends."""
    structure = np.ones((3, 3), dtype=int)

    num_ok_pixels = 0
    num_gt_regions = 0

    shape = (len(anomaly_maps),
             anomaly_maps[0].shape[0],
             anomaly_maps[0].shape[1])
    fp_changes = np.zeros(shape, dtype=np.uint32)
    assert shape[0] * shape[1] * shape[2] < np.iinfo(fp_changes.dtype).max, \
        'Potential overflow when using np.cumsum(), consider using np.uint64.'

    pro_changes = np.zeros(shape, dtype=np.float64)

    for gt_ind, gt_map in enumerate(ground_truth_maps):
        # Binarize with the input dtype preserved (label() needs an integer-ish array).
        gt_map = (np.asarray(gt_map) > 0).astype(gt_map.dtype)

        labeled, n_components = label(gt_map, structure)
        num_gt_regions += n_components

        ok_mask = labeled == 0
        num_ok_pixels += int(np.sum(ok_mask))

        fp_change = np.zeros_like(gt_map, dtype=fp_changes.dtype)
        fp_change[ok_mask] = 1

        pro_change = np.zeros_like(gt_map, dtype=np.float64)
        for k in range(n_components):
            region_mask = labeled == (k + 1)
            region_size = int(np.sum(region_mask))
            pro_change[region_mask] = 1. / region_size

        fp_changes[gt_ind, :, :] = fp_change
        pro_changes[gt_ind, :, :] = pro_change

    anomaly_scores_flat = np.array(anomaly_maps).ravel()
    fp_changes_flat = fp_changes.ravel()
    pro_changes_flat = pro_changes.ravel()

    sort_idxs = np.argsort(anomaly_scores_flat).astype(np.uint32)[::-1]

    np.take(anomaly_scores_flat, sort_idxs, out=anomaly_scores_flat)
    anomaly_scores_sorted = anomaly_scores_flat
    np.take(fp_changes_flat, sort_idxs, out=fp_changes_flat)
    fp_changes_sorted = fp_changes_flat
    np.take(pro_changes_flat, sort_idxs, out=pro_changes_flat)
    pro_changes_sorted = pro_changes_flat

    del sort_idxs

    np.cumsum(fp_changes_sorted, out=fp_changes_sorted)
    fp_changes_sorted = fp_changes_sorted.astype(np.float32, copy=False)
    np.divide(fp_changes_sorted, num_ok_pixels, out=fp_changes_sorted)
    fprs = fp_changes_sorted

    np.cumsum(pro_changes_sorted, out=pro_changes_sorted)
    np.divide(pro_changes_sorted, num_gt_regions, out=pro_changes_sorted)
    pros = pro_changes_sorted

    # Keep only the last point of each same-score run.
    keep_mask = np.append(np.diff(anomaly_scores_sorted) != 0, np.True_)
    del anomaly_scores_sorted

    fprs = fprs[keep_mask]
    pros = pros[keep_mask]
    del keep_mask

    np.clip(fprs, a_min=None, a_max=1., out=fprs)
    np.clip(pros, a_min=None, a_max=1., out=pros)

    zero = np.array([0.])
    one = np.array([1.])
    return np.concatenate((zero, fprs, one)), np.concatenate((zero, pros, one))


def trapezoid(x, y, x_max=None):
    """Definite integral with x_max cut-off and end-point interpolation."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    finite_mask = np.logical_and(np.isfinite(x), np.isfinite(y))
    if not finite_mask.all():
        print("""WARNING: Not all x and y values passed to trapezoid(...)
                 are finite. Will continue with only the finite values.""")
    x = x[finite_mask]
    y = y[finite_mask]

    correction = 0.
    if x_max is not None:
        if x_max not in x:
            ins = bisect(x, x_max)
            assert 0 < ins < len(x)
            y_interp = y[ins - 1] + ((y[ins] - y[ins - 1]) *
                                     (x_max - x[ins - 1]) /
                                     (x[ins] - x[ins - 1]))
            correction = 0.5 * (y_interp + y[ins - 1]) * (x_max - x[ins - 1])
        mask = x <= x_max
        x = x[mask]
        y = y[mask]

    return np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])) + correction


def _downsample(masks, scores, scale):
    if scale is None or scale <= 1:
        return masks, scores
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(np.ascontiguousarray(scores))[:, None].float()
    t = F.interpolate(t, scale_factor=1.0 / float(scale), mode="bilinear",
                      align_corners=False)
    m = torch.from_numpy((masks > 0).astype(np.float32))[:, None]
    m = F.interpolate(m, size=t.shape[-2:], mode="nearest")
    return (m[:, 0] > 0.5).numpy().astype(np.float32), t[:, 0].numpy()


def compute_pro_auc(masks, scores, integration_limits=(0.01, 0.3),
                    approximate=False, approximate_scale=4):
    """AU-PRO = trapezoid-integral of the exact curve up to each FPR limit,
    divided by the limit. Returns one value per limit, in order."""
    if not isinstance(integration_limits, (list, tuple)):
        integration_limits = [integration_limits]
    integration_limits = [float(x) for x in integration_limits]
    for lim in integration_limits:
        assert 0.0 < lim <= 1.0, f"integration limit must be in (0, 1], got {lim}"

    scores = np.asarray(scores, dtype=np.float32)
    masks = np.asarray(masks)
    if approximate:
        masks, scores = _downsample(masks, scores, approximate_scale)

    fprs, pros = compute_pro(list(scores), list(masks))

    aucs = []
    for lim in integration_limits:
        au = trapezoid(fprs, pros, x_max=lim)
        aucs.append(au / lim)
    return aucs


def pro_column_names(integration_limits):
    if not isinstance(integration_limits, (list, tuple)):
        integration_limits = [integration_limits]
    if len(integration_limits) == 1:
        return ["pro_auc"]
    return [f"pro_auc_fpr{str(float(f)).replace('.', '_')}"
            for f in integration_limits]
