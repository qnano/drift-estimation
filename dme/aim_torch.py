"""
AIM (Adaptive Intersection Maximization; Ma et al., Sci. Adv. 10, eadm7765, 2024) reimplemented in PyTorch,
following github.com/YangLiuLab/AIM (AIM.m / IntersectionMax.m; the MEX intersection counter replaced by searchsorted).

  - positions quantized on a grid of `intersect_d` (paper: 20 nm = 0.2 px at 100 nm/px)
  - per segment of `interval` frames: count coinciding grid cells with the reference for all shifts in [-R, R]^2
    (R = 3 grid units), around the previous segment's estimate (adaptive tracking)
  - peak position from the phase of the first Fourier harmonic of the (2R+1)^2 count map
  - stage 1: reference = first segment; stage 2: reference = full stage-1 corrected dataset
  - drift at segment centers -> cubic spline per frame
  - 3D (IntersectionMaxZ.m): after x-y is done, z is tracked on the x-y corrected localizations. Positions are
    quantized on a 3D grid and the coinciding cells are counted for the 2R+1 shifts along z only; same two stages and
    the same first-harmonic peak. The original uses one grid distance for x, y and z (all in pixels); here z has its
    own grid distance `intersect_dz` in the units of z.
Units of positions: px (z: any unit, see intersect_dz).

Memory: the GPU is used as a streaming accelerator with a hard budget (`max_gpu_bytes`; default: the pipeline's
budget, dme_gpu.gpu_budget, i.e. GPU_MEMORY_LIMIT_GB = 4 GB minus what is already allocated, and never more than is free). The per-localization arrays (positions, grid keys, segment index) stay in host
memory; only one segment at a time is sent to the device, and the (2R+1)^2 x M lookup of a segment is processed in
chunks of columns sized to the budget. The reference table (unique cells and counts) lives on the device when it fits in
a quarter of the budget, otherwise the lookup runs on the CPU. The result does not depend on the budget.
"""
import numpy as np
import torch
from scipy.interpolate import CubicSpline

from .dme_gpu import gpu_budget

_CPU = torch.device('cpu')
_CPU_CHUNK_BYTES = 2 ** 30            # working set of one chunk when the lookup runs on the CPU


def _budget(max_gpu_bytes, dev):
    """Bytes the GPU may be used for: max_gpu_bytes if given, else the pipeline budget (dme_gpu.gpu_budget); in both
    cases at most 80% of the currently free device memory."""
    if dev.type != 'cuda':
        return 4 * 2 ** 30 if max_gpu_bytes is None else int(max_gpu_bytes)
    b = gpu_budget(dev) if max_gpu_bytes is None else int(max_gpu_bytes)
    return max(min(int(b), int(0.8 * torch.cuda.mem_get_info(dev)[0])), 32 * 2 ** 20)


def _keys(xy, d, W):
    q = torch.round(xy / d).long()
    return q[:, 1] * W + q[:, 0]


def _unique_counts(k, dev, budget):
    """Sorted unique values and counts of the 1D int64 tensor k (host or device). Sorting needs a few copies of k,
    so it runs on the device only when that fits in the budget."""
    d = dev if k.numel() * 8 * 4 <= budget else _CPU
    return torch.unique(k.to(d), return_counts=True)


def _place_reference(ru, rc, dev, budget):
    """Reference table on the device when it takes at most a quarter of the budget, else on the CPU."""
    if ru.device != dev and ru.numel() * 16 <= budget // 4:
        return ru.to(dev), rc.to(dev)
    if ru.device == dev and ru.numel() * 16 > budget // 4:
        return ru.cpu(), rc.cpu()
    return ru, rc


def _phase_peak(cc, R):
    """First-harmonic phase localization of the peak in a (2R+1)-length profile (as in AIM)."""
    L = 2 * R + 1
    f1 = np.fft.fft(cc)[1]
    ang = np.angle(f1)
    ang = ang - 2 * np.pi * (ang > 0)
    return (abs(ang) / (2 * np.pi / L) + 1) - (L + 1) / 2


def _counts(ru, rc, su, sc, offsets, budget):
    """For every key offset o: sum over the segment's cells (su, sc) of sc * (count of su + o in the reference).
    Runs where the reference table lives; the [len(offsets), M] lookup is chunked over M to stay within the budget."""
    dev = ru.device
    S = offsets.numel()
    work = budget // 2 if dev.type == 'cuda' else _CPU_CHUNK_BYTES
    m = max(1, int(work // (S * 8 * 6)))                       # q, idx, ru[idx], rc[idx], hit, product
    off = offsets.to(dev)
    out = torch.zeros(S, dtype=torch.float64, device=dev)
    for a in range(0, su.numel(), m):
        s = su[a:a + m].to(dev)
        c = sc[a:a + m].to(dev)
        q = s[None, :] + off[:, None]
        idx = torch.searchsorted(ru, q).clamp(max=len(ru) - 1)
        out += (torch.where(ru[idx] == q, rc[idx], 0) * c[None, :]).sum(1).double()
    return out.cpu().numpy()


def _segments(seg_np, nseg):
    order = np.argsort(seg_np, kind='stable')
    bounds = np.searchsorted(seg_np[order], np.arange(nseg + 1))
    return torch.as_tensor(order), bounds


def _intersection_max(xy, seg_np, nseg, ref_keys, d, W, R, dev, budget):
    ru, rc = _place_reference(*_unique_counts(ref_keys, dev, budget), dev, budget)
    wdev = ru.device
    shifts = torch.arange(-R, R + 1)
    sh2 = (shifts[:, None] * W + shifts[None, :]).reshape(-1)           # [dy, dx] -> key offset
    keys = _keys(xy, d, W)
    order, bounds = _segments(seg_np, nseg)
    drift = np.zeros((nseg, 2))
    ref = np.zeros(2)
    for s in range(1, nseg):
        k = keys[order[bounds[s]:bounds[s + 1]]]
        if len(k) == 0:
            drift[s] = drift[s - 1]
            continue
        su, sc = _unique_counts(k, wdev, budget)
        base = su.to(_CPU) + int(round(ref[1])) * W + int(round(ref[0]))
        cnt = _counts(ru, rc, base, sc.to(_CPU), sh2, budget).reshape(2 * R + 1, 2 * R + 1)
        px = _phase_peak(cnt.sum(0), R)   # profile along dx
        py = _phase_peak(cnt.sum(1), R)   # profile along dy
        ref = np.array([round(ref[0]) + px, round(ref[1]) + py])
        drift[s] = -ref
    return drift * d


def _intersection_max_z(q2, z, seg_np, nseg, ref_sel, dz, W, R, dev, budget):
    """z tracking of IntersectionMaxZ.m. q2: x-y grid key (x-y drift already removed), z: [N] in its own units.
    Counts coinciding 3D grid cells with the reference for the 2R+1 shifts along z."""
    W3 = W * W                                                          # key = qz * W^2 + (qy * W + qx)
    keys = torch.round(z / dz).long() * W3 + q2
    ru, rc = _place_reference(*_unique_counts(keys if ref_sel is None else keys[ref_sel], dev, budget), dev, budget)
    wdev = ru.device
    sh = torch.arange(-R, R + 1) * W3
    order, bounds = _segments(seg_np, nseg)
    drift = np.zeros(nseg)
    ref = 0.0
    for s in range(nseg):
        k = keys[order[bounds[s]:bounds[s + 1]]]
        if len(k) == 0:
            drift[s] = drift[s - 1] if s else 0.0
            continue
        su, sc = _unique_counts(k, wdev, budget)
        cnt = _counts(ru, rc, su.to(_CPU) + int(round(ref)) * W3, sc.to(_CPU), sh, budget)
        ref = round(ref) + _phase_peak(cnt, R)
        drift[s] = -ref
    return drift * dz


def aim(positions, framenum, interval=20, intersect_d=0.2, R=3, numframes=None, device='cuda', intersect_dz=None,
        max_gpu_bytes=None):
    """Returns per-frame drift [F, D] (zero mean), same sign convention as DME (corrected = pos - drift).
    positions [N, 2] or [N, 3]: x, y in px. With a z column the z drift is tracked too (after x-y, as in the original
    code); intersect_dz is the grid distance for z in the units of z (default intersect_d / 10: the paper's 20 nm for
    100 nm pixels and z in um). max_gpu_bytes: device memory this function may use (default: the pipeline budget, 4 GB, also capped at 80%
    of the free memory); the data is streamed through the device in segments, see the module docstring."""
    dev = torch.device(device)
    budget = _budget(max_gpu_bytes, dev)
    positions = np.asarray(positions)
    xy = torch.as_tensor(positions[:, :2], dtype=torch.float64)       # host memory; segments are streamed to the device
    fr = np.asarray(framenum).astype(np.int64)
    F = int(numframes or fr.max() + 1)
    nseg = max(2, F // interval)
    seg_np = np.minimum(fr // interval, nseg - 1)
    xy = xy - xy.min(0).values + 10 * intersect_d
    W = int((xy.max().item() + 10) / intersect_d) + 2 * R + 10
    centers = (np.arange(nseg) + 0.5) * interval

    def per_frame(ds):
        return CubicSpline(centers, ds, axis=0, bc_type='natural')(np.clip(np.arange(F), centers[0], centers[-1]))

    first = torch.as_tensor(seg_np == 0)
    d1 = per_frame(_intersection_max(xy, seg_np, nseg, _keys(xy[first], intersect_d, W), intersect_d, W, R, dev,
                                     budget))
    xy1 = xy - torch.as_tensor(d1[fr])
    d2 = per_frame(_intersection_max(xy1, seg_np, nseg, _keys(xy1, intersect_d, W), intersect_d, W, R, dev, budget))
    d = d1 + d2
    if positions.shape[1] >= 3:
        dz = float(intersect_dz if intersect_dz is not None else intersect_d / 10)
        q2 = _keys(xy - torch.as_tensor(d[fr]), intersect_d, W)
        z = torch.as_tensor(positions[:, 2], dtype=torch.float64)
        z = z - z.min() + 10 * dz
        z1 = per_frame(_intersection_max_z(q2, z, seg_np, nseg, first, dz, W, R, dev, budget)[:, None])[:, 0]
        zc = z - torch.as_tensor(z1[fr])
        z2 = per_frame(_intersection_max_z(q2, zc, seg_np, nseg, None, dz, W, R, dev, budget)[:, None])[:, 0]
        d = np.concatenate([d, (z1 + z2)[:, None]], 1)
    return (d - d.mean(0)).astype(np.float32)
