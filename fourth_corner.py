"""Linear model-based fourth-corner analysis with conditional sample-row permutation tests."""

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

def clr_center(Y):
    """Log-transform positive sample-by-formula signals, then center rows (CLR) and columns (remove formula intercepts)."""
    L = np.log(np.asarray(Y, dtype=float))
    if not np.isfinite(L).all():
        raise ValueError('Signals must be strictly positive and finite before log transformation.')
    L = L - L.mean(axis=1, keepdims=True)
    return L - L.mean(axis=0, keepdims=True)

def _center(A):
    """Center each column."""
    A = np.asarray(A, dtype=float)
    return A - A.mean(axis=0, keepdims=True)

def _zscore(s):
    """Standardize using sample SD (ddof=1)."""
    s = pd.Series(s, dtype=float)
    return (s - s.mean()) / s.std(ddof=1)

def build_env(meta, maturity='MEDI', hydro='MDR', log_hydro=True, interaction=True):
    """Standardize MEDI and optionally log10(MDR); optionally add their product."""
    m = _zscore(meta[maturity])
    h_raw = np.log10(meta[hydro]) if log_hydro else meta[hydro]
    h_name = f'log{hydro}' if log_hydro else hydro
    h = _zscore(h_raw)
    X = pd.DataFrame({maturity: m.values, h_name: h.values}, index=meta.index)
    if interaction:
        X[f'{maturity}x{h_name}'] = X[maturity] * X[h_name]
    return X

def build_traits(info, continuous=('DBE', 'C'), class_col='cls', min_class=20, ref=None):
    """Standardize continuous traits and add class indicators. Exclude classes below min_class; default reference is the largest class. Return traits, retention mask and reference class."""
    counts = info[class_col].value_counts()
    keep_cls = counts[counts >= min_class].index
    keep = info[class_col].isin(keep_cls)
    sub = info.loc[keep]
    ref = ref or counts.index[0]
    Z = pd.DataFrame({c: _zscore(sub[c]).values for c in continuous}, index=sub.index)
    dummies = pd.get_dummies(sub[class_col], dtype=float)
    dummies = dummies.drop(columns=ref)
    Z = pd.concat([Z, dummies.add_prefix('cls_')], axis=1)
    return (Z, keep, ref)

def fit(Y, X, Z):
    """Fit positive signals against environment and traits. Internal CLR centering is applied once. Return B (conditional formula slopes), D (trait coefficients) and R2 (trait explanation of between-formula slope differences). R2 is not the explained variance of the full abundance matrix."""
    Yc = clr_center(Y)
    Xc = _center(X)
    Zc = _center(Z)
    coef, *_ = np.linalg.lstsq(Xc, Yc, rcond=None)
    B = coef.T
    D = np.linalg.solve(Zc.T @ Zc, Zc.T @ B)
    fitted = Zc @ D
    Bc = B - B.mean(axis=0, keepdims=True)
    r2 = (fitted ** 2).sum(axis=0) / (Bc ** 2).sum(axis=0)
    cols = list(X.columns)
    return {'B': pd.DataFrame(B, index=Y.columns, columns=cols), 'D': pd.DataFrame(D, index=Z.columns, columns=cols), 'R2': pd.Series(r2, index=cols)}

def permutation_test(Y, X, Z, n_perm=9999, seed=0, chunk=2000):
    """Freedman-Lane sample-row tests conditional on the other environmental terms. Return coefficient estimates with permutation p and joint BH q; term-level R2, SS and global p; and observed/null global statistics. Inputs are positive signals, not precomputed CLR values."""
    Yc = clr_center(Y)
    Xc = _center(X)
    Zc = _center(Z)
    n, K = Xc.shape
    G = Zc.T @ Zc
    H = Zc @ np.linalg.inv(G)
    U, _, _ = np.linalg.svd(Xc, full_matrices=False)
    rng = np.random.default_rng(seed)
    perms = np.array([rng.permutation(n) for _ in range(n_perm)])
    full = fit(Y, X, Z)
    tol = 1e-10
    coef_rows, term_rows, perm_stats = ([], [], {})
    for k, term in enumerate(X.columns):
        others = [c for c in range(K) if c != k]
        if others:
            Xo = Xc[:, others]
            g, *_ = np.linalg.lstsq(Xo, Xc[:, k], rcond=None)
            xk = Xc[:, k] - Xo @ g
            Bo, *_ = np.linalg.lstsq(Xo, Yc, rcond=None)
            Rres = Yc - Xo @ Bo
        else:
            xk, Rres = (Xc[:, k], Yc)
        ss_x = xk @ xk
        R_ss = (Rres ** 2).sum()
        b_obs = xk @ Rres / ss_x
        assert np.allclose(b_obs, full['B'][term].values, atol=1e-08)
        d_obs = H.T @ b_obs
        ss_obs = d_obs @ G @ d_obs
        s2_obs = R_ss - ((U.T @ Rres) ** 2).sum()
        t_obs = np.abs(d_obs) / np.sqrt(s2_obs)
        f_obs = ss_obs / s2_obs
        exceed = np.zeros_like(d_obs)
        exceed_f = 0
        f_null = np.empty(n_perm)
        for s in range(0, n_perm, chunk):
            idx = perms[s:s + chunk]
            d_perm = xk[idx] @ Rres / ss_x @ H
            UpR = np.einsum('cnk,np->ckp', U[idx], Rres)
            s2_perm = R_ss - (UpR ** 2).sum(axis=(1, 2))
            t_perm = np.abs(d_perm) / np.sqrt(s2_perm)[:, None]
            f_perm = np.einsum('ij,jk,ik->i', d_perm, G, d_perm) / s2_perm
            f_null[s:s + len(idx)] = f_perm
            exceed += (t_perm >= t_obs * (1 - tol)).sum(axis=0)
            exceed_f += (f_perm >= f_obs * (1 - tol)).sum()
        p_coef = (1 + exceed) / (n_perm + 1)
        p_glob = (1 + exceed_f) / (n_perm + 1)
        perm_stats[term] = {'observed': float(f_obs), 'null': f_null}
        for trait, d, p in zip(Z.columns, d_obs, p_coef):
            coef_rows.append({'term': term, 'trait': trait, 'd': d, 'p_perm': p})
        term_rows.append({'term': term, 'R2': full['R2'][term], 'SS': ss_obs, 'p_global': p_glob})
    coef_table = pd.DataFrame(coef_rows)
    coef_table['p_fdr'] = multipletests(coef_table['p_perm'], method='fdr_bh')[1]
    return (coef_table, pd.DataFrame(term_rows), perm_stats)
