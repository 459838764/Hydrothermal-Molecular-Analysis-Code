"""Conditional MTT tests and correlation-weighted relative redistribution."""

import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests
import tomena_func as tf

def axis_pairwise_rho(L, axis, chunk=200000):
    """Calculate Spearman correlations of log signal ratios with one axis; return upper-triangle pair order."""
    r = rankdata(axis)
    c = r - r.mean()
    cn = np.sqrt((c ** 2).sum())
    iu = np.triu_indices(L.shape[0], k=1)
    out = np.empty(len(iu[0]))
    for s in range(0, len(iu[0]), chunk):
        sl = slice(s, min(s + chunk, len(iu[0])))
        D = L[iu[0][sl]] - L[iu[1][sl]]
        R = rankdata(D, axis=1)
        R = R - R.mean(axis=1, keepdims=True)
        out[sl] = R @ c / (np.sqrt((R ** 2).sum(axis=1)) * cn)
    return out

def build_pairs(X, axes, chunk=200000, verbose=True):
    """Build elemental differences and marginal pair responses. X is formula-by-sample, mass-ordered; axes contains MEDI then MDR. Positive rho favors the smaller-mass member."""
    L = np.log(X.values)
    n = L.shape[0]
    f0, f1 = np.triu_indices(n, k=1)
    if verbose:
        print(f'Formulas: {n}; samples: {L.shape[1]}; pairs: {len(f0)}.')
    if len(axes) != 2:
        raise ValueError(f'Expected exactly two axes; received {len(axes)}.')
    (k1, a1), (k2, a2) = axes.items()
    diff_strings = tf.compute_diff_strings_upper(X)
    pairs = pd.DataFrame({'AMD': [diff_strings[i, j] for i, j in zip(f0, f1)], f'rho{k1}': axis_pairwise_rho(L, a1, chunk), f'rho{k2}': axis_pairwise_rho(L, a2, chunk)})
    pairs['delta'] = pairs[f'rho{k1}'].abs() - pairs[f'rho{k2}'].abs()
    return pairs

def perm_partial_test(X, axes, pairs, target=None, min_pairs=30, B=1000, seed=0, batch=10, verbose=True, tol=1e-05):
    """Test MTT median partial Spearman responses with Freedman-Lane residual permutations and per-axis BH correction. Return the MTT summary and pair responses in original upper-triangle order. Parameters: min_pairs, minimum pairs per MTT; B, permutations; seed, random seed; tol, float32 tie tolerance."""
    t0 = time.time()
    if len(axes) != 2:
        raise ValueError(f'Expected exactly two axes; received {len(axes)}.')
    keys = list(axes)
    target = keys[1] if target is None else target
    ctrl = [k for k in keys if k != target][0]
    L = np.log(X.values)
    n, ns_ = L.shape
    f0, f1 = np.triu_indices(n, k=1)
    n_pairs = len(f0)
    assert len(pairs) == n_pairs, f'Expected {n_pairs} upper-triangle pairs; received {len(pairs)}.'
    assert len(axes[target]) == ns_ == len(axes[ctrl]), f'Axis lengths must match {ns_} samples.'
    codes = pd.factorize(pairs['AMD'])[0]
    o = np.argsort(codes, kind='stable')
    f0s, f1s = (f0[o], f1[o])
    _, starts = np.unique(codes[o], return_index=True)
    starts_ext = np.append(starts, n_pairs)
    sizes_all = np.diff(starts_ext)
    tested = np.where(sizes_all >= min_pairs)[0]
    lab = pairs['AMD'].values[o][starts][tested]
    t_starts, t_sizes = (starts_ext[tested], sizes_all[tested])
    n_g = len(tested)

    def _cr(a):
        r = rankdata(np.asarray(a, float))
        return r - r.mean()
    m, d = (_cr(axes[ctrl]), _cr(axes[target]))
    mm = float(m @ m)
    d_perp = d - d @ m / mm * m
    dn = float(np.sqrt(d_perp @ d_perp))
    m32, d32 = (m.astype(np.float32), d_perp.astype(np.float32))
    E = np.empty((n_pairs, ns_), dtype=np.float32)
    ss_E = np.empty(n_pairs)
    for s in range(0, n_pairs, 200000):
        sl = slice(s, min(s + 200000, n_pairs))
        Rc = rankdata(L[f0s[sl]] - L[f1s[sl]], axis=1)
        Rc = Rc - Rc.mean(axis=1, keepdims=True)
        Rc = Rc - np.outer(Rc @ m / mm, m)
        E[sl] = Rc
        ss_E[sl] = np.square(Rc).sum(axis=1)
    ss32, mm32, dn32 = (ss_E.astype(np.float32), np.float32(mm), np.float32(dn))
    valid = ss_E > 0.0001

    def _stat(num, s, out):
        r2 = ss32 - s * s / mm32
        np.maximum(r2, 1e-06, out=r2)
        np.sqrt(r2, out=r2)
        np.divide(num, r2, out=out)
        out /= dn32
        out[~valid] = 0.0
        np.clip(out, -1.0, 1.0, out=out)
    classes = []
    for sz in np.unique(t_sizes):
        g = np.flatnonzero(t_sizes == sz)
        classes.append((g, t_starts[g][:, None] + np.arange(sz)))

    def _gmed(V):
        out = np.empty(n_g, dtype=np.float32)
        for g, idx in classes:
            out[g] = np.median(V[idx], axis=1)
        return out
    obs = np.empty(n_pairs, dtype=np.float32)
    num0 = E @ d32
    _stat(num0, np.zeros_like(num0), obs)
    med_obs = _gmed(obs)
    rng = np.random.default_rng(seed)
    cnt_abs = np.zeros(n_g)
    V = np.empty(n_pairs, dtype=np.float32)
    done = 0
    while done < B:
        K = min(batch, B - done)
        C = np.empty((ns_, 2 * K), dtype=np.float32)
        for j in range(K):
            q = np.argsort(rng.permutation(ns_))
            C[:, j], C[:, K + j] = (d32[q], m32[q])
        P = E @ C
        for j in range(K):
            _stat(P[:, j], P[:, K + j], V)
            med = _gmed(V)
            cnt_abs += np.abs(med) >= np.abs(med_obs) - tol
        done += K
        if verbose and done % 200 == 0:
            print(f'  {done}/{B}  {time.time() - t0:.0f}s')
    p_perm = (cnt_abs + 1) / (B + 1)
    res = pd.DataFrame({'m': t_sizes, f'med_p{target}': med_obs}, index=lab)
    res[f'q_perm_p{target}'] = multipletests(p_perm, method='fdr_bh')[1]
    pair_part = np.empty(n_pairs, dtype=np.float32)
    pair_part[o] = obs
    if verbose:
        print(f'Completed {target} test controlling {ctrl}: {B} permutations and {n_g} MTTs.')
    return (res, pair_part)

def build_relation_table_amd(pairs, formulas, amd_set, amd_info=None, rho_axis=None, min_abs_rho=0.0, keys=('MEDI', 'MDR')):
    """Select MTTs and map upper-triangle pair responses to small/large formulas. delta is abs(rhoMEDI) minus abs(rhoMDR)."""
    k1, k2 = keys
    formulas = np.asarray(formulas, dtype=object)
    n = len(formulas)
    amd_set = set(amd_set)
    mask = pairs['AMD'].isin(amd_set).to_numpy()
    if rho_axis is not None and min_abs_rho > 0:
        mask &= pairs[rho_axis].abs().to_numpy() >= min_abs_rho
    f0, f1 = np.triu_indices(n, k=1)
    idx = np.flatnonzero(mask)
    sub = pairs.iloc[idx]
    rt = pd.DataFrame({'Small_molecule': formulas[f0[idx]], 'Large_molecule': formulas[f1[idx]], 'Molecular_transformation': sub['AMD'].to_numpy(), f'rho{k1}': sub[f'rho{k1}'].to_numpy(), f'rho{k2}': sub[f'rho{k2}'].to_numpy(), 'delta': sub['delta'].to_numpy()})
    cat = {a: tf.classify_amd(a) for a in rt['Molecular_transformation'].unique()}
    rt['Molecular_transformation_category'] = rt['Molecular_transformation'].map(cat)
    rt['win_axis'] = np.where(rt['delta'] > 0, k1, k2)
    rt[f'side_{k1}'] = np.where(rt[f'rho{k1}'] > 0, 'small', 'large')
    rt[f'side_{k2}'] = np.where(rt[f'rho{k2}'] > 0, 'small', 'large')
    if amd_info is not None:
        extra = amd_info.drop(columns=[c for c in amd_info.columns if c in rt.columns or c == 'category'])
        rt = rt.join(extra, on='Molecular_transformation')
    return rt.sort_values(['Molecular_transformation']).reset_index(drop=True)

def build_axis_flux(relation_table, formulas, rho_col):
    """Direct links toward the relatively increasing member: rho > 0 gives large to small. Normalize absolute rho weights to 100 within the supplied relation table. Return the augmented table, indexed edges and incoming-minus-outgoing formula net values."""
    rt = relation_table.copy()
    formulas = pd.Index(formulas)
    rho = rt[rho_col].to_numpy()
    weight = np.abs(rho)
    total = weight.sum()
    if not np.isfinite(weight).all() or total <= 0:
        raise ValueError('Correlations must be finite and their total absolute weight must be positive.')
    weight = 100 * weight / total
    small = formulas.get_indexer(rt['Small_molecule'])
    large = formulas.get_indexer(rt['Large_molecule'])
    if (small < 0).any() or (large < 0).any():
        raise ValueError('All relation-table formulas must occur in the supplied formula index.')
    source = np.where(rho > 0, large, small)
    target = np.where(rho > 0, small, large)
    rt['source'] = formulas.to_numpy()[source]
    rt['target'] = formulas.to_numpy()[target]
    rt['weight'] = weight
    flow = {'source': source, 'target': target, 'weight': weight}
    net = np.bincount(target, weights=weight, minlength=len(formulas)) - np.bincount(source, weights=weight, minlength=len(formulas))
    return (rt, flow, net)

def filter_by_covariation(rt, X, thr=0.85):
    """Keep pairs whose absolute Spearman correlation between sample signals reaches thr."""
    R = rankdata(X.values, axis=1)
    R = R - R.mean(axis=1, keepdims=True)
    R /= np.sqrt((R ** 2).sum(axis=1, keepdims=True))
    i = X.index.get_indexer(rt['Small_molecule'])
    j = X.index.get_indexer(rt['Large_molecule'])
    return rt[np.abs((R[i] * R[j]).sum(axis=1)) >= thr]
