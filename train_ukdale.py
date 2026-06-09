#!/usr/bin/env python3
#
# Debug version of Super-state hidden Markov model trainer
# Modified to show data at each stage
#

import sys, json, os
from statistics import mean
from time import time
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
#from libDataLoaders import dataset_loader
from libFolding import Folding
from libPMFuk import EmpiricalPMF
from libSSHMMuk import SuperStateHMM, frange
from libDataLoadersUKDALE import dataset_loader

np.set_printoptions(
    precision=10,
    suppress=True,
    linewidth=200
)

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
# Tambahkan DEBUG flag
DEBUG = True
DEBUG_DIR = './debug_output/'

# Buat direktori debug jika belum ada
if DEBUG and not os.path.exists(DEBUG_DIR):
    os.makedirs(DEBUG_DIR)

def debug_print(title, data, max_display=50):
    """Fungsi helper untuk menampilkan data debug dengan rapi"""
    if not DEBUG:
        return
    
    print(f"\n{'='*70}")
    print(f"🔍 DEBUG: {title}")
    print(f"{'='*70}")
    
    if isinstance(data, pd.DataFrame):
        print(f"Shape: {data.shape}")
        print(f"Columns: {list(data.columns)}")
        print(f"\nFirst {min(max_display, len(data))} rows:")
        print(data.head(max_display))
        print(f"\nStatistical summary:")
        print(data.describe())
        
        # Simpan ke file CSV untuk analisis lebih lanjut
        safe_title = title.replace(' ', '_').replace('/', '_')
        data.to_csv(f"{DEBUG_DIR}{safe_title}.csv", index=True)
        print(f"💾 Saved to: {DEBUG_DIR}{safe_title}.csv")
        
    elif isinstance(data, (list, np.ndarray)):
        print(f"Length: {len(data)}")
        print(f"Type: {type(data)}")
        if len(data) > 0:
            print(f"First {min(max_display, len(data))} values:")
            for i, val in enumerate(data[:max_display]):
                print(f"  [{i}] = {val}")
            if len(data) > max_display:
                print(f"  ... and {len(data) - max_display} more values")
        print(f"\nStatistics:")
        print(f"  Min: {min(data) if data else 'N/A'}")
        print(f"  Max: {max(data) if data else 'N/A'}")
        print(f"  Mean: {np.mean(data) if data else 'N/A':.4f}")
        print(f"  Std: {np.std(data) if data else 'N/A':.4f}")
        
        # Simpan ke file
        safe_title = title.replace(' ', '_').replace('/', '_')
        with open(f"{DEBUG_DIR}{safe_title}.txt", 'w') as f:
            f.write(f"Length: {len(data)}\n")
            f.write(f"Values: {data}\n")
        print(f"💾 Saved to: {DEBUG_DIR}{safe_title}.txt")
        
    elif isinstance(data, dict):
        print(f"Keys: {list(data.keys())}")
        for key, value in list(data.items())[:max_display]:
            if isinstance(value, (list, np.ndarray)):
                print(f"  {key}: {len(value)} items, first few: {value[:5]}")
            else:
                print(f"  {key}: {value}")
                
    else:
        print(data)

def debug_inspect_pmf(pmf, title):
    """Inspeksi objek EmpiricalPMF"""
    if not DEBUG:
        return
    
    print(f"\n📊 PMF Inspection: {title}")
    print(f"{'='*50}")
    
    # Cek semua atribut yang mungkin ada
    print(f"Available attributes: {[attr for attr in dir(pmf) if not attr.startswith('_')]}")
    
    # Coba akses berbagai kemungkinan atribut
    if hasattr(pmf, 'pmf'):
        print(f"pmf attribute exists, length: {len(pmf.pmf)}")
        # Tampilkan nilai non-zero pertama
        non_zero = [(i, val) for i, val in enumerate(pmf.pmf) if val > 0][:20]
        print(f"Non-zero values (first 20): {non_zero}")
    elif hasattr(pmf, 'distribution'):
        print(f"distribution attribute exists: {pmf.distribution}")
    elif hasattr(pmf, 'histogram'):
        print(f"histogram attribute exists: {pmf.histogram}")
    
    # Cek states
    if hasattr(pmf, 'states'):
        print(f"\nStates found: {len(pmf.states)}")
        for i, state in enumerate(pmf.states):
            print(f"  State {i}: {state}")
    elif hasattr(pmf, 'quantized_states'):
        print(f"Quantized states: {pmf.quantized_states}")
    
    # Cek data mentah
    if hasattr(pmf, 'data'):
        print(f"\nRaw data sample (first 50): {pmf.data[:50]}")
        print(f"Data statistics - min: {min(pmf.data)}, max: {max(pmf.data)}, mean: {np.mean(pmf.data):.2f}")
    
    # Simpan ke file
    safe_title = title.replace(' ', '_').replace('/', '_')
    with open(f"{DEBUG_DIR}{safe_title}_inspection.txt", 'w') as f:
        f.write(f"PMF Inspection: {title}\n")
        f.write(f"{'='*50}\n")
        if hasattr(pmf, 'states'):
            f.write(f"\nStates:\n")
            for i, state in enumerate(pmf.states):
                f.write(f"  S{i}: {state}\n")
        if hasattr(pmf, 'data'):
            f.write(f"\nData statistics:\n")
            f.write(f"  Total samples: {len(pmf.data)}\n")
            f.write(f"  Min: {min(pmf.data)}\n")
            f.write(f"  Max: {max(pmf.data)}\n")
            f.write(f"  Mean: {np.mean(pmf.data):.2f}\n")
            f.write(f"  Std: {np.std(pmf.data):.2f}\n")

def debug_inspect_sshmm(sshmm, title):
    """Inspeksi objek SuperStateHMM"""
    if not DEBUG:
        return
    
    print(f"\n🏗️ SSHMM Inspection: {title}")
    print(f"{'='*50}")
    
    # Atribut dasar
    print(f"Available attributes: {[attr for attr in dir(sshmm) if not attr.startswith('_')]}")
    
    # Informasi struktur
    if hasattr(sshmm, 'M'):
        print(f"M (number of loads): {sshmm.M}")
    if hasattr(sshmm, 'K'):
        print(f"K (super-states): {sshmm.K}")
    if hasattr(sshmm, 'Km'):
        print(f"Km (states per load): {sshmm.Km}")
    if hasattr(sshmm, 'N'):
        print(f"N (observations): {sshmm.N}")
    if hasattr(sshmm, 'loads'):
        print(f"Load labels: {sshmm.loads}")
    
    # Matriks
    if hasattr(sshmm, 'P0'):
        print(f"\nP0 matrix size: {sshmm.P0.size() if hasattr(sshmm.P0, 'size') else 'N/A'}")
        if hasattr(sshmm.P0, 'nonzero'):
            print(f"P0 non-zero: {sshmm.P0.nonzero()}")
    
    if hasattr(sshmm, 'A'):
        print(f"A matrix size: {sshmm.A.size() if hasattr(sshmm.A, 'size') else 'N/A'}")
        if hasattr(sshmm.A, 'nonzero'):
            print(f"A non-zero: {sshmm.A.nonzero()}")
    
    if hasattr(sshmm, 'B'):
        print(f"B matrix size: {sshmm.B.size() if hasattr(sshmm.B, 'size') else 'N/A'}")
        if hasattr(sshmm.B, 'nonzero'):
            print(f"B non-zero: {sshmm.B.nonzero()}")



def debug_save_priors(priors, fold_num):

    if not DEBUG:
        return

    print('\n' + '='*70)
    print(f'📊 Priors statistics for fold {fold_num}')
    print('='*70)

    # =========================================================
    # CONVERT TO DATAFRAME
    # =========================================================

    df = pd.DataFrame(priors)

    # =========================================================
    # SAVE CSV
    # =========================================================

    out_file = f"{DEBUG_DIR}Fold{fold_num}_priors.csv"

    df.to_csv(
        out_file,
        index=False
    )

    print(f'\n💾 Priors saved to:')
    print(out_file)

    # =========================================================
    # COLUMN ANALYSIS
    # =========================================================

    for col in df.columns:

        print('\n' + '-'*50)

        print(f'COLUMN: {col}')

        print(f'DTYPE : {df[col].dtype}')

        # =====================================================
        # NON NUMERIC
        # =====================================================

        if not pd.api.types.is_numeric_dtype(df[col]):

            print('NON-NUMERIC COLUMN')

            try:

                print(
                    f'FIRST VALUE: {df[col].iloc[0]}'
                )

            except:

                pass

            continue

        # =====================================================
        # NUMERIC STATS
        # =====================================================

        col_min = float(df[col].min())

        col_max = float(df[col].max())

        col_mean = float(df[col].mean())

        non_zero = int((df[col] > 0).sum())

        zero_count = int((df[col] == 0).sum())

        off_ratio = (
            zero_count / len(df)
        ) * 100

        print(f'MIN        : {col_min:.2f}')

        print(f'MAX        : {col_max:.2f}')

        print(f'MEAN       : {col_mean:.2f}')

        print(f'NON-ZERO   : {non_zero}')

        print(f'ZERO COUNT : {zero_count}')

        print(f'OFF RATIO  : {off_ratio:.2f}%')

    print('\n' + '='*70)




ε = 0.00021

print()
print('='*70)
print('🐛 DEBUG MODE ENABLED - SSHMM Training with Detailed Output')
print('='*70)
print()

if len(sys.argv) != 9:
    print()
    print('USAGE: %s [modeldb] [dataset] [precision] [max obs] [denoised] [max states] [folds] [ids]' % (sys.argv[0]))
    print()
    exit(1)

print()
print('Parameters:', sys.argv[1:])
(modeldb, dataset, precision, max_obs, denoised, max_states, folds, ids) = sys.argv[1:]
precision = float(precision)
max_obs = float(max_obs)
denoised = denoised == 'denoised'
max_states = int(max_states)
folds = int(folds)
ids = ids.split(',')
datasets_dir = './datasets/%s.csv'
logs_dir = './logs/%s.log'
models_dir = './models/%s.json'

# ========== TAHAP 1: LOAD DATASET ==========
print("\n" + "="*70)
print("📂 TAHAP 1: MEMBACA DATASET")
print("="*70)

raw_data = dataset_loader(datasets_dir % dataset, ids, precision, denoised)
print("\nDATASET CHECK")

for c in ids:

    print("\n", c)

    print(
        raw_data[c].value_counts().head(10)
    )
debug_print("Raw Dataset Loaded", raw_data)

def plot_signals(df, ids, save_dir, sample_start=0, sample_len=2000):
    """
    Plot aggregate dan masing-masing appliance
    """

    if not DEBUG:
        return

    os.makedirs(save_dir, exist_ok=True)

    sample_end = min(sample_start + sample_len, len(df))

    df_plot = df.iloc[sample_start:sample_end]

    # =========================================================
    # 1. Plot masing-masing appliance
    # =========================================================

    fig, axes = plt.subplots(len(ids), 1,
                             figsize=(14, 2.5 * len(ids)),
                             sharex=True)

    if len(ids) == 1:
        axes = [axes]

    for i, appliance in enumerate(ids):
        axes[i].plot(df_plot.index,
                     df_plot[appliance],
                     linewidth=0.8)

        axes[i].set_ylabel(appliance)
        axes[i].grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time")

    plt.suptitle("Individual Appliance Signals")

    plt.tight_layout()

    filename = f"{save_dir}/individual_signals.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')

    print(f"💾 Saved: {filename}")

    plt.close()

    # =========================================================
    # 2. Plot aggregate signal
    # =========================================================

    aggregate = df_plot[ids].sum(axis=1)

    plt.figure(figsize=(14,4))

    plt.plot(df_plot.index,
             aggregate,
             linewidth=1.0)

    plt.title("Aggregate Signal")
    plt.ylabel("Power")
    plt.xlabel("Time")

    plt.grid(True, alpha=0.3)

    filename = f"{save_dir}/aggregate_signal.png"

    plt.savefig(filename, dpi=300, bbox_inches='tight')

    print(f"💾 Saved: {filename}")

    plt.close()

    # =========================================================
    # 3. Plot aggregate + components
    # =========================================================

    plt.figure(figsize=(15,6))

    plt.plot(df_plot.index,
             aggregate,
             linewidth=2.0,
             label='Aggregate')

    for appliance in ids:
        plt.plot(df_plot.index,
                 df_plot[appliance],
                 linewidth=0.8,
                 alpha=0.7,
                 label=appliance)

    plt.title("Aggregate and Appliance Signals")

    plt.ylabel("Power")
    plt.xlabel("Time")

    plt.legend()

    plt.grid(True, alpha=0.3)

    filename = f"{save_dir}/aggregate_with_components.png"

    plt.savefig(filename, dpi=300, bbox_inches='tight')

    print(f"💾 Saved: {filename}")

    plt.close()

    # =========================================================
    # 4. Stack plot
    # =========================================================

    plt.figure(figsize=(15,6))

    plt.stackplot(
        range(len(df_plot)),
        *[df_plot[a] for a in ids],
        labels=ids,
        alpha=0.8
    )

    plt.title("Stacked Appliance Contribution")

    plt.xlabel("Sample")
    plt.ylabel("Power")

    plt.legend(loc='upper left')

    filename = f"{save_dir}/stacked_contribution.png"

    plt.savefig(filename, dpi=300, bbox_inches='tight')

    print(f"💾 Saved: {filename}")

    plt.close()

plot_signals(
    raw_data,
    ids,
    DEBUG_DIR,
    sample_start=0,
    sample_len=3000
)

# ========== TAHAP 2: MEMBUAT FOLD ==========
print("\n" + "="*70)
print("✂️ TAHAP 2: MEMBUAT CROSS-VALIDATION FOLDS")
print("="*70)

folds_obj = Folding(raw_data, folds)

print(f"Created {folds_obj.folds} folds")
for i, (fold_num, priors, testing) in enumerate(folds_obj, 1):
    print(f"  Fold {i}: priors={len(priors) if hasattr(priors, '__len__') else 'N/A'}, testing={len(testing) if hasattr(testing, '__len__') else 'N/A'}")

sshmms = []
train_times = []
fold_details = []

# ========== TAHAP 3: PROSES SETIAP FOLD ==========
for fold_idx, (fold_num, priors, testing) in enumerate(folds_obj, 1):
    tm_start = time()
    
    print(f"\n{'='*70}")
    print(f"🔁 TAHAP 3.{fold_idx}: VALIDATION ROUND {fold_num}/{folds_obj.folds}")
    print(f"{'='*70}")
    
    # Debug: Simpan data priors
    debug_save_priors(priors, fold_num)
    
    # Debug: Lihat sample data
    if hasattr(priors, 'head'):
        debug_print(f"Fold {fold_num} - Training Data Sample", priors.head(20))
    
    # ========== TAHAP 4: MEMBUAT PMF UNTUK SETIAP LOAD ==========
    print(f"\n📊 TAHAP 3.{fold_idx}.1: Membuat PMF untuk setiap perangkat")
    
    pmfs = []
    for id in ids:
        print(f"\n  🔍 Processing load: {id}")
        
        # Ambil data untuk load ini
        load_data = list(priors[id])
        print(f"     Data length: {len(load_data)}")
        print(f"     Data sample (first 20): {load_data[:20]}")
        print(f"     Unique values: {len(set(load_data))}")
        print(f"     Value range: {min(load_data)} to {max(load_data)}")
        
        # Buat PMF
        pmf = EmpiricalPMF(id, max_obs * precision, load_data)
        
        # Inspeksi PMF sebelum kuantisasi
        debug_inspect_pmf(pmf, f"Fold{fold_num}_{id}_before_quantize")
        

        print("\nRAW LOAD DISTRIBUTION")

        unique_vals = sorted(set(load_data))

        print("Min =", min(load_data))
        print("Max =", max(load_data))

        print("Largest values:")
        print(unique_vals[-20:])

        vals = pd.Series(load_data)
        print(vals[vals > 0].value_counts().head(20))

        print("\nPMF INTERNAL CHECK")

        print("pmf.maxobs =", pmf.maxobs)

        print("hist[16000] =", pmf.histogram[16000])

        print("hist[15900] =", pmf.histogram[15900])

        print("hist[15800] =", pmf.histogram[15800])

        print("hist[200] =", pmf.histogram[200])

        print("hist[1600] =", pmf.histogram[1600])
        # Kuantisasi
        pmf.quantize(max_states, ε)

        print("\n" + "="*60)
        print("PMF DEBUG")
        print("="*60)

        print("Appliance =", id)

        print("max_obs =", max_obs)
        print("precision =", precision)
        print("max_states =", max_states)
        print("epsilon =", ε)

        try:
            print("Km =", pmf.K)
        except:
            pass

        try:
            print("bin_peaks =", pmf.bin_peaks)
        except:
            pass

        try:
            print("bins =", pmf.bins)
        except:
            pass
        
        # Inspeksi PMF setelah kuantisasi
        debug_inspect_pmf(pmf, f"Fold{fold_num}_{id}_after_quantize")
        
        pmfs.append(pmf)
    
    # <-- TAMBAHKAN DI SINI

    print("\nFINAL PMF SUMMARY")
    print("="*60)

    for pmf in pmfs:

        print(
            pmf.label,
            "states =",
            pmf.bin_count,
            "peaks =",
            pmf.bin_peaks
        )


    
    # ========== TAHAP 5: MEMBUAT SSHMM ==========
    print(f"\n🏗️ TAHAP 3.{fold_idx}.2: Membangun SSHMM")
    
    incro = 1 / precision
    observation_space = [i for i in frange(0, max_obs + incro, incro)]
    print(f"  Observation space size: {len(observation_space)}")
    print(f"  Observation range: {observation_space[0]} to {observation_space[-1]}")
    print(f"  Sample observations: {observation_space[:10]}")
    
    sshmm = SuperStateHMM(pmfs, observation_space)
    
    # Inspeksi SSHMM awal
    debug_inspect_sshmm(sshmm, f"Fold{fold_num}_initial")
    
    # ========== TAHAP 6: KONVERSI DATA KE OBS/HIDDEN ==========
    print(f"\n🔄 TAHAP 3.{fold_idx}.3: Konversi data ke format observasi/hidden")
    
    obs_id = list(priors)[0]
    obs = list(priors[obs_id])

   
# =========================================================
# USE AGGREGATE AS OBSERVATION
# =========================================================

    obs_id = 'aggregate'

    obs = list(priors[obs_id])


    hidden = [i for i in priors[ids].to_records(index=False)]
    
    print(f"  Observation sequence length: {len(obs)}")
    print(f"  Observation sample (first 50): {obs[:50]}")
    print(f"  Observation stats - min: {min(obs)}, max: {max(obs)}, mean: {np.mean(obs):.2f}")
    
    print(f"  Hidden states shape: {len(hidden)} x {len(ids)}")
    print(f"  Hidden sample (first 10): {hidden[:10]}")
    
    # ========== TAHAP 7: BUILD MODEL (P0, A, B) ==========
    print(f"\n📐 TAHAP 3.{fold_idx}.4: Menghitung matriks P0, A, B")
    
    print("\nSSHMM STATE INFO")

    print("labels =", sshmm.labels)

    
    print("\nDATA CHECK")

    print("max(obs) =", max(obs))
    print("min(obs) =", min(obs))

    print("len(obs) =", len(obs))
    print("len(hidden) =", len(hidden))

    print("sshmm.K =", sshmm.K)
    print("sshmm.Km =", sshmm.Km)

    print("\nOBS RANGE")

    print("max(obs) =", max(obs))
    print("min(obs) =", min(obs))

    sshmm.build(obs, hidden)
    
    # Inspeksi SSHMM setelah build
    debug_inspect_sshmm(sshmm, f"Fold{fold_num}_after_build")
    

    # =========================================================
# DEBUG PRINT MATRICES
# =========================================================

    def print_matrix_info(name, matrix_obj, max_entries=500):

        print(f"\n{'='*70}")
        print(f"MATRIX: {name}")
        print(f"{'='*70}")

        # =====================================================
        # Basic info
        # =====================================================

        if hasattr(matrix_obj, 'rows'):
            print(f"Rows : {matrix_obj.rows}")

        if hasattr(matrix_obj, 'cols'):
            print(f"Cols : {matrix_obj.cols}")

        if hasattr(matrix_obj, 'size'):
            print(f"Size : {matrix_obj.size()}")

        if hasattr(matrix_obj, 'nonzero'):
            print(f"Non-zero : {matrix_obj.nonzero()}")

        if hasattr(matrix_obj, 'sparsity'):
            try:
                print(f"Sparsity : {matrix_obj.sparsity():.6f}")
            except:
                pass

        # =====================================================
        # VECTOR CASE
        # =====================================================

        if hasattr(matrix_obj, 'keys') and hasattr(matrix_obj, '__iter__'):

            print("\nVECTOR ENTRIES:\n")

            count = 0

            try:

                for i, val in enumerate(matrix_obj):

                    if val != 0:

                        print(f"[{i}] = {val}")

                        count += 1

                        if count >= max_entries:
                            break

            except Exception as e:

                print(f"Vector iteration error: {e}")

# =====================================================
# MATRIX CASE
# =====================================================

        if hasattr(matrix_obj, 'vectors'):

            print("\nSPARSE MATRIX ENTRIES:\n")

            total = 0

            for row_idx, row_vector in enumerate(matrix_obj.vectors):

                if row_vector is None:
                    continue

                print(f"\nROW {row_idx}")

                try:

                    # convert generator/object ke list
                    row_items = list(row_vector)

                    # -----------------------------------------
                    # kosong
                    # -----------------------------------------

                    if len(row_items) == 0:

                        print("EMPTY")

                        continue

                    # -----------------------------------------
                    # print isi row
                    # -----------------------------------------

                    for item in row_items:

                        # kasus tuple normal
                        if isinstance(item, tuple):

                            print(item)

                        # kasus nested compressed vector
                        elif hasattr(item, '__iter__') and not isinstance(item, (str, bytes)):

                            try:

                                nested = list(item)

                                print(f"Nested: {nested}")

                            except:

                                print(item)

                        else:

                            print(item)

                        total += 1

                        if total >= max_entries:

                            print(f"\n... reached max_entries={max_entries}")

                            return

                except Exception as e:

                    print(f"Row {row_idx} error: {e}")
        


    # =========================================================
    # PRINT P0
    # =========================================================

    if hasattr(sshmm, 'P0'):

        print_matrix_info(
            "P0_Initial_Probabilities",
            sshmm.P0
        )

    # =========================================================
    # PRINT A
    # =========================================================

    if hasattr(sshmm, 'A'):

        print_matrix_info(
            "A_Transition_Matrix",
            sshmm.A
        )

    # =========================================================
    # PRINT B
    # =========================================================

    if hasattr(sshmm, 'B'):

        print_matrix_info(
            "B_Emission_Matrix",
            sshmm.B
        )
    
    
    # Simpan detail fold ini
    fold_details.append({
        'fold': fold_num,
        'K': sshmm.K if hasattr(sshmm, 'K') else 0,
        'Km': sshmm.Km if hasattr(sshmm, 'Km') else [],
        'P0_nonzero': sshmm.P0.nonzero() if hasattr(sshmm, 'P0') and hasattr(sshmm.P0, 'nonzero') else 0,
        'A_nonzero': sshmm.A.nonzero() if hasattr(sshmm, 'A') and hasattr(sshmm.A, 'nonzero') else 0,
        'B_nonzero': sshmm.B.nonzero() if hasattr(sshmm, 'B') and hasattr(sshmm.B, 'nonzero') else 0,
    })
    
    sshmms.append(sshmm)
    train_times.append((time() - tm_start) / 60)
    
    print(f"\n✅ Fold {fold_num} selesai dalam {train_times[-1]:.2f} menit")

# ========== TAHAP 8: SIMPAN MODEL ==========
print("\n" + "="*70)
print("💾 TAHAP 8: MENYIMPAN MODEL KE JSON")
print("="*70)

fn = models_dir % modeldb
print(f'Converting model {modeldb} to JSON for storage in {fn}...')

fp = open(fn, 'w')
json.dump(sshmms, fp, default=(lambda o: o._asdict()), sort_keys=True, indent=None, separators=(',', ':'))
fp.close()
print(f"✅ Model saved to {fn}")

# ========== TAHAP 9: LAPORAN AKHIR ==========
print("TRAIN LABELS")
print(sshmm.labels)
print("\n" + "="*70)
print("📊 TAHAP 9: LAPORAN AKHIR")
print("="*70)

print(f'\nTrain Time was {round(sum(train_times), 2)} min (avg {round(sum(train_times) / len(train_times), 2)} min/fold).')

# Simpan laporan detail ke file
report_file = f"{DEBUG_DIR}training_report.txt"
with open(report_file, 'w') as f:
    f.write("SSHMM TRAINING REPORT\n")
    f.write("="*70 + "\n\n")
    f.write(f"Model: {modeldb}\n")
    f.write(f"Dataset: {dataset}\n")
    f.write(f"Parameters: precision={precision}, max_states={max_states}, folds={folds}\n")
    f.write(f"Devices: {ids}\n\n")
    
    f.write("FOLD DETAILS:\n")
    f.write("-"*50 + "\n")
    for detail in fold_details:
        f.write(f"\nFold {detail['fold']}:\n")
        f.write(f"  K (super-states): {detail['K']}\n")
        f.write(f"  Km per device: {detail['Km']}\n")
        f.write(f"  Non-zero values: P0={detail['P0_nonzero']}, A={detail['A_nonzero']}, B={detail['B_nonzero']}\n")

print(f"\n📝 Laporan detail disimpan di: {report_file}")
print(f"📁 Semua output debug disimpan di: {DEBUG_DIR}")

print()
print('End Time = ', datetime.now(), '(local time)')
print()
print('🐛 DEBUG MODE: DONE!!!')
print(f'📁 Check {DEBUG_DIR} for all intermediate files')
print()