#
# libDataLoadersUKDALE.py
# UK-DALE dataset loader for SSHMM
#

import pandas as pd
import numpy as np


# ============================================================================
# UKDALE CSV LOADER
# ============================================================================

def dataset_loader(fn, ids, precision, denoised=False):

    print('\n' + '='*70)
    print('UKDALE DATASET LOADER')
    print('='*70)

    print('\nLoading file:')
    print(fn)

    # ========================================================================
    # LOAD CSV
    # ========================================================================

    df = pd.read_csv(fn)

    print('\nColumns detected:')
    print(df.columns.tolist())

    # ========================================================================
    # TIMESTAMP
    # ========================================================================

    if 'TimeStamp' in df.columns:

        print('\nParsing timestamps...')

        df['TimeStamp'] = pd.to_datetime(
            df['TimeStamp']
        )

    # ========================================================================
    # CHECK AGGREGATE
    # ========================================================================

    print('\nCreating aggregate from:')

    for a in ids:
        print('  ', a)

    df['aggregate'] = df[ids].sum(axis=1)

    print(
        'Aggregate stats:',
        df['aggregate'].min(),
        df['aggregate'].max()
    )

    # ========================================================================
    # CHECK APPLIANCE COLUMNS
    # ========================================================================

    missing = []

    for appliance in ids:

        if appliance not in df.columns:

            missing.append(appliance)

    if len(missing) > 0:

        raise Exception(
            f'\nERROR: Missing appliance columns: {missing}'
        )

    # ========================================================================
    # KEEP ONLY REQUIRED COLUMNS
    # ========================================================================

    cols = []

    if 'TimeStamp' in df.columns:

        cols.append('TimeStamp')

    cols.append('aggregate')

    cols.extend(ids)

    df = df[cols]

    # ========================================================================
    # FILL MISSING
    # ========================================================================

    print('\nFilling missing values...')

    df = df.fillna(0)

    # ========================================================================
    # REMOVE NEGATIVE VALUES
    # ========================================================================

    print('\nRemoving negative values...')

    numeric_cols = ['aggregate'] + ids

    for c in numeric_cols:

        df[c] = df[c].clip(lower=0)

    
    
# ========================================================
# QUANTIZATION TO INTEGER BINS
# ========================================================

    print('\nApplying integer quantization...')

    for c in numeric_cols:

        # ================================================
        # Example:
        # precision=10
        # 12.3 -> 123
        # ================================================

        df[c] = (
            df[c] * precision
        ).round().astype(int)

        # ==================================
    # POWER BINNING 100W
    # ==================================

        df[c] = (
            np.round(df[c] / 100.0)
            * 100
        ).astype(int)

    # ========================================================================
    # DEBUG INFO
    # ========================================================================

    print('\nDataset summary')
    print('-'*50)

    print(f'Shape = {df.shape}')

    print('\nStatistics')

    for c in numeric_cols:

        print(
            f'{c:15s} | '
            f'min={df[c].min():8.2f} | '
            f'max={df[c].max():8.2f} | '
            f'mean={df[c].mean():8.2f}'
        )

    # ========================================================================
    # SPARSITY ANALYSIS
    # ========================================================================

    print('\nSparsity analysis')
    print('-'*50)

    for c in ids:

        off_ratio = (
            (df[c] == 0).sum()
            /
            len(df)
        ) * 100

        print(
            f'{c:15s} | '
            f'OFF ratio = {off_ratio:6.2f}%'
        )

    # ========================================================================
    # PREVIEW
    # ========================================================================

    print('\nDataset preview')
    print('-'*50)

    print(df.head())

    print('\nDataset loaded successfully.')

    return df
