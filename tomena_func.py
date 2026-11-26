"""Formula parsing and preprocessing utilities used in the manuscript."""

import re
import numpy as np
import pandas as pd
ELEMENT_MASS = {'C': 12.0, 'H': 1.007825, 'O': 15.994915, 'N': 14.003074, 'S': 31.972071}
ELEMENTS = ('C', 'H', 'O', 'N', 'S')
_FORMULA_RE = re.compile('([A-Z][a-z]?)(\\d*)')

def parse_formula_vector(formula, elements=ELEMENTS):
    """Return element counts in the requested element order."""
    counts = {e: 0 for e in elements}
    for sym, num in _FORMULA_RE.findall(formula):
        if sym in counts:
            counts[sym] = int(num) if num else 1
    return [counts[e] for e in elements]

def classify_class(formula, num=False):
    """Return the heteroatom family; num=True retains atom counts."""
    c, h, o, n, s = parse_formula_vector(formula)
    if num:
        parts = [f'{e}{v}' for e, v in (('N', n), ('O', o), ('S', s)) if v]
    else:
        parts = [e for e, v in (('N', n), ('O', o), ('S', s)) if v]
    return ''.join(parts) or 'CH'

def compute_mass(formula, element_mass=ELEMENT_MASS):
    """Calculate neutral monoisotopic mass from an elemental formula."""
    counts = {}
    for sym, num in _FORMULA_RE.findall(formula):
        counts[sym] = int(num) if num else 1
    return sum((counts.get(e, 0) * m for e, m in element_mass.items()))

def sort_by_mass(df, element_mass=ELEMENT_MASS):
    """Sort formula-indexed rows by increasing monoisotopic mass."""
    masses = np.array([compute_mass(f, element_mass) for f in df.index])
    return df.iloc[np.argsort(masses)]

def parse_amd(amd: str) -> np.ndarray:
    """Parse a signed elemental difference in C, H, O, N, S order."""
    d = {e: 0 for e in ELEMENTS}
    for m in re.finditer('([CHNOS])(-?\\d+)?', amd):
        d[m.group(1)] += int(m.group(2)) if m.group(2) else 1
    return np.array([d[e] for e in ELEMENTS], dtype=float)

def classify_amd(amd: str) -> str:
    """Classify the elements that differ between the two formulas."""
    d = parse_amd(amd)
    c, h, o, n, s = (x != 0 for x in d)
    if s and n and o:
        return 'SNO-bearing'
    if s and n:
        return 'SN-bearing'
    if s and o:
        return 'SO-bearing'
    if n and o:
        return 'NO-bearing'
    if s:
        return 'S-bearing'
    if n:
        return 'N-bearing'
    if o:
        return 'O-bearing'
    return 'pure-CHy'

def long_to_wide(data, sample_col, formula_col, value_col, sample_order, freq_threshold=0.5, parallel_filtering=False, intensity_threshold=0.25, normalize=True):
    """Build a formula-by-sample matrix. Normalize before sequential prevalence and total-signal quantile filtering. sample_order defines the returned column order."""
    df = data.pivot_table(index=formula_col, columns=sample_col, values=value_col, aggfunc='sum', fill_value=0)
    if normalize:
        df = df.div(df.sum(axis=0), axis=1)
    threshold_count = round(freq_threshold * df.shape[1])
    if parallel_filtering:
        frequence_mask = (df > 0).sum(axis=1) >= threshold_count
        intensity_mask = df.sum(axis=1) >= df.sum(axis=1).quantile(intensity_threshold)
        df = df.loc[frequence_mask & intensity_mask, :]
    else:
        df = df.loc[(df > 0).sum(axis=1) >= threshold_count, :]
        df = df.loc[df.sum(axis=1) >= df.sum(axis=1).quantile(intensity_threshold), :]
    df = df.reindex(columns=sample_order)
    return df

def compute_diff_strings_upper(data, elements=ELEMENTS):
    """Return signed elemental differences for all i < j pairs; input rows must be mass-ordered."""
    elem_mat = np.array([parse_formula_vector(f, elements) for f in data.index], dtype=int)
    n = elem_mat.shape[0]
    out = {}
    for i in range(n):
        for j in range(i + 1, n):
            diff = elem_mat[j] - elem_mat[i]
            out[i, j] = ''.join((f'{e}{int(c)}' for e, c in zip(elements, diff) if c != 0))
    return out
