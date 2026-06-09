#!/usr/bin/env python3

import os
import pandas as pd

# ============================================================
# CONFIG
# ============================================================

UKDALE_DIR = r'D:\Dataset\uk-dale\house_1'

OUTPUT_FILE = r'D:\SparseNILM\UKDALE\house1_1min1.csv'

TARGET_APPLIANCES = [
    'kettle',
    'fridge',
    'microwave'
]

RESAMPLE_RULE = '1min'

THRESHOLDS = {
    'kettle': 20,
    'fridge': 20,
    'microwave': 20
}

# ============================================================
# LOAD LABELS
# ============================================================

labels = {}

with open(os.path.join(UKDALE_DIR, 'labels.dat')) as f:

    for line in f:

        parts = line.strip().split()

        if len(parts) >= 2:

            labels[' '.join(parts[1:])] = int(parts[0])

# ============================================================
# LOAD APPLIANCES
# ============================================================

dfs = []

for appliance in TARGET_APPLIANCES:

    channel = labels[appliance]

    fn = os.path.join(
        UKDALE_DIR,
        f'channel_{channel}.dat'
    )

    print(f'\nLoading {appliance}')
    print(fn)

    df = pd.read_csv(
        fn,
        sep=r'\s+',
        header=None,
        names=['timestamp', appliance]
    )

    df['timestamp'] = pd.to_datetime(
        df['timestamp'],
        unit='s'
    )

    df = df.set_index('timestamp')

    # =====================================================
    # RESAMPLING
    # =====================================================

    if appliance in ['kettle', 'microwave']:

        df = df.resample(
            RESAMPLE_RULE
        ).max()

    else:

        df = df.resample(
            RESAMPLE_RULE
        ).mean()

    df = df.fillna(0)

    # =====================================================
    # REMOVE STANDBY POWER
    # =====================================================

    df.loc[
        df[appliance] < THRESHOLDS[appliance],
        appliance
    ] = 0

    print(df.head())

    print(
        f'{appliance} non-zero:',
        (df[appliance] > 0).sum()
    )

    dfs.append(df)

# ============================================================
# INTERSECTION OF TIMESTAMPS
# ============================================================

print('\nMerging...')

merged = pd.concat(
    dfs,
    axis=1,
    join='inner'
)

merged = merged.fillna(0)

# ============================================================
# AGGREGATE
# ============================================================

merged['aggregate'] = merged.sum(axis=1)

# ============================================================
# DEBUG
# ============================================================

print('\nFINAL DATASET CHECK')

for c in TARGET_APPLIANCES:

    print('\n' + '='*50)

    print(c)

    print(
        merged[c].describe()
    )

    print(
        merged[c].value_counts().head(20)
    )

# ============================================================
# SAVE
# ============================================================

merged = merged.reset_index()

merged.rename(
    columns={
        'timestamp': 'TimeStamp'
    },
    inplace=True
)

cols = [
    'TimeStamp',
    'aggregate'
] + TARGET_APPLIANCES

merged = merged[cols]

merged.to_csv(
    OUTPUT_FILE,
    index=False
)

print('\nSaved:')
print(OUTPUT_FILE)

print('\nShape:')
print(merged.shape)

for df,name in zip(dfs,TARGET_APPLIANCES):

    print(
        name,
        df.index.min(),
        df.index.max()
    )