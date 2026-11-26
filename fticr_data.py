"""Read the published neutral-formula tables; the historical module name is retained.

Signals are fractions of all assigned signal, not raw instrument intensities.
MeESI formulas in the workbook are already neutral: no further subtraction is applied.
"""
from pathlib import Path
import os
from functools import lru_cache
import numpy as np
import pandas as pd

DATA_FILE = Path(os.environ.get('SUPPLEMENTARY_DATA', Path(__file__).parent / 'data' / 'Supplementary Data.xlsx'))
ORDER = ['F1', 'F2', 'F3', 'F4', 'M1', 'M2', 'M3', 'M4', 'H1', 'H2', 'H3'] + [f'S{i}' for i in range(1, 11)]
ELEMENTS = ['C', 'H', 'N', 'O', 'S']
SHEETS = {'APPI': 'Table S2_APPI', 'MeESI': 'Table S3_MeESI'}

@lru_cache(maxsize=None)
def _read(sheet):
    return pd.read_excel(DATA_FILE, sheet_name=sheet)

def read_formulas(mode):
    """Return the complete published formula table for one ionization mode."""
    return _read(SHEETS[mode]).copy()

def load_samples(order=ORDER):
    """Return published sample metadata and indicator values in analysis order."""
    table = _read('Table S1_Samples').set_index('sample_id').loc[order].copy()
    table = table.rename(columns={'depth_top_m': 'depth_top', 'depth_bottom_m': 'depth_bot', 'GOR_m3_m3': 'gor'})
    table['log_gor'] = np.log10(table['gor'])
    return table

def load_long(mode):
    """Return positive assigned signals as a sample/formula long table.

    The intensity alias equals relative signal for compatibility with the original
    preprocessing interface. Reclosing it preserves the published normalization.
    """
    table = read_formulas(mode).rename(columns={'class': 'cls'})
    columns = [f'signal_{sample}' for sample in ORDER]
    table = table.melt(id_vars=['formula'] + ELEMENTS + ['DBE', 'cls'], value_vars=columns,
                       var_name='sample_id', value_name='rel')
    table['sample_id'] = table['sample_id'].str.removeprefix('signal_')
    table = table.loc[table['rel'] > 0].copy()
    table['intensity'] = table['rel']
    table['mode'] = mode
    table['area'] = table['sample_id'].map(load_samples()['area'])
    return table

def wide(df, value='rel', min_prevalence=1, order=ORDER):
    """Build a sample-by-formula matrix; zero denotes non-detection."""
    matrix = df.pivot_table(index='sample_id', columns='formula', values=value, aggfunc='sum').fillna(0)
    matrix = matrix.reindex(order).fillna(0)
    return matrix.loc[:, (matrix > 0).sum(axis=0) >= min_prevalence]

def supporting_table(section):
    """Read a named result block from Table S6, excluding its title and notes."""
    # Reload without a header: Table S6 contains multiple rectangular blocks.
    raw = pd.read_excel(DATA_FILE, sheet_name='Table S6_Supporting', header=None)
    matches = raw.index[raw.iloc[:, 0].eq(section)]
    if len(matches) != 1:
        raise ValueError(f'Expected one supporting section: {section}')
    header = int(matches[0]) + 3
    rows = raw.iloc[header + 1:]
    blank = rows.isna().all(axis=1)
    if blank.any():
        rows = rows.loc[:blank.index[blank][0] - 1]
    columns = raw.iloc[header].notna()
    result = rows.loc[:, columns].copy()
    result.columns = raw.iloc[header, columns.to_numpy()].tolist()
    return result.reset_index(drop=True).infer_objects()
