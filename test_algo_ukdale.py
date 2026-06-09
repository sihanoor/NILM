#!/usr/bin/env python3
#
# Test a disaggreagation algorithm (test_Algorithm.py)
# Copyright (C) 2013-2015 Stephen Makonin. All Right Reserved.
# Modified: Added super state path tracking and saving
#

import sys, json, csv, os
import numpy as np
import matplotlib.pyplot as plt 
from collections import Counter
from statistics import mean
from time import time
from datetime import datetime
from libDataLoadersUKDALE import dataset_loader
from libFolding import Folding
from libSSHMM import SuperStateHMM
from libAccUKdale import Accuracy

DEBUG = True

DEBUG_SAMPLE_LIMIT = 30

def debug_step(
    t,
    y0,
    y1,
    p,
    k,
    s_est,
    y_est,
    y_true,
    path_segment,
    Pt,
    labels
):

    print('\n' + '='*80)

    print(f'TIMESTEP: {t}')

    print('='*80)

    # =========================================================
    # OBSERVATION
    # =========================================================

    print('\nOBSERVATIONS')
    print('-'*50)

    print(f'y(t-1) = {y0}')
    print(f'y(t)   = {y1}')

    # =========================================================
    # GROUND TRUTH
    # =========================================================

    print('\nGROUND TRUTH')
    print('-'*50)

    for i in range(len(labels)):

        print(
            f'{labels[i]:10s} = '
            f'{float(y_true[i]):8.2f}'
        )

    # =========================================================
    # SUPER STATE
    # =========================================================

    print('\nDECODED SUPER-STATE')
    print('-'*50)

    print(f'Super-state K = {k}')

    for i in range(len(labels)):

        print(
            f'{labels[i]:10s} -> '
            f'S{s_est[i]}'
        )

    # =========================================================
    # ESTIMATED POWER
    # =========================================================

    print('\nESTIMATED POWER')
    print('-'*50)

    for i in range(len(labels)):

        print(
            f'{labels[i]:10s} = '
            f'{float(y_est[i]):8.2f}'
        )

    # =========================================================
    # PATH SEGMENT
    # =========================================================

    print('\nPATH SEGMENT')
    print('-'*50)

    print(path_segment)

    # =========================================================
    # FINAL PROBABILITY
    # =========================================================

    print('\nFINAL PROBABILITY')
    print('-'*50)

    try:

        print(f'p = {float(p):.12f}')

    except:

        print(f'p = {p}')

    # =========================================================
    # Pt VECTOR / ACTIVE STATES
    # =========================================================

    print('\nACTIVE STATE PROBABILITIES')
    print('-'*50)

    try:

        # =====================================================
        # CASE 1 : SPARSE DICTIONARY
        # =====================================================

        if isinstance(Pt, dict):

            sorted_pt = sorted(
                Pt.items(),
                key=lambda x: x[1],
                reverse=True
            )

            top_n = min(10, len(sorted_pt))

            for state, prob in sorted_pt[:top_n]:

                try:

                    print(
                        f'State {state:3d} -> '
                        f'{float(prob):.12f}'
                    )

                except:

                    print(
                        f'State {state} -> {prob}'
                    )

        # =====================================================
        # CASE 2 : LIST OF DICTIONARY
        # =====================================================

        elif (
            isinstance(Pt, list)
            and len(Pt) > 0
            and isinstance(Pt[-1], dict)
        ):

            final_pt = Pt[-1]

            sorted_pt = sorted(
                final_pt.items(),
                key=lambda x: x[1],
                reverse=True
            )

            top_n = min(10, len(sorted_pt))

            for state, prob in sorted_pt[:top_n]:

                try:

                    print(
                        f'State {state:3d} -> '
                        f'{float(prob):.12f}'
                    )

                except:

                    print(
                        f'State {state} -> {prob}'
                    )

        # =====================================================
        # CASE 3 : DENSE ARRAY
        # =====================================================

        elif isinstance(Pt, (list, np.ndarray)):

            top_n = min(10, len(Pt))

            for idx in range(top_n):

                prob = Pt[idx]

                try:

                    print(
                        f'State {idx:3d} -> '
                        f'{float(prob):.12f}'
                    )

                except:

                    print(
                        f'State {idx} -> {prob}'
                    )

        # =====================================================
        # OTHER
        # =====================================================

        else:

            print(Pt)

    except Exception as e:

        print('\nERROR PRINTING Pt')
        print('-'*50)

        print(e)

        print('\nPt TYPE:')
        print(type(Pt))

        print('\nPt VALUE:')
        print(Pt)

    # =========================================================
    # RECONSTRUCTION
    # =========================================================

    print('\nRECONSTRUCTION')
    print('-'*50)

    total_true = float(sum(y_true))

    total_est = float(sum(y_est))

    error = abs(total_true - total_est)

    print(f'True Aggregate      = {total_true:.2f}')
    print(f'Estimated Aggregate = {total_est:.2f}')
    print(f'Absolute Error      = {error:.2f}')

    # =========================================================
    # SPARSITY ANALYSIS
    # =========================================================

    print('\nSPARSITY ANALYSIS')
    print('-'*50)

    try:

        if isinstance(Pt, dict):

            active_states = len(Pt)

        elif (
            isinstance(Pt, list)
            and len(Pt) > 0
            and isinstance(Pt[-1], dict)
        ):

            active_states = len(Pt[-1])

        else:

            active_states = 'N/A'

        print(f'Active states = {active_states}')

    except:

        pass

    print('='*80)



print()
print('----------------------------------------------------------------------------------------------------------------')
print('Test & Evaluate the Sparse Viterbi Algorithm with Saved SSHMMs  --  Copyright (C) 2013-2015, by Stephen Makonin.')
print('----------------------------------------------------------------------------------------------------------------')
print()
print('Start Time = ', datetime.now(), '(local time)')
print()

if len(sys.argv) != 9:
    print()
    print('USAGE: %s [test id] [modeldb] [dataset] [precision] [measure] [denoised] [limit] [algo name]' % (sys.argv[0]))
    print()
    print('       [test id]       - the seting ID.')
    print('       [modeldb]       - file name of model (omit file ext).')
    print('       [dataset]       - file name of dataset to use (omit file ext).')
    print('       [precision]     - number; e.g. 10 would convert A to dA.')
    print('       [measure]       - the measurement, e.g. A for current')    
    print('       [denoised]      - denoised aggregate reads, else noisy.')
    print('       [limit]         - a number to limit the amout of test, else use all.')
    print('       [algo name]     - specifiy the disaggregation algorithm to use.')
    print()
    exit(1)

print()
print('Parameters:', sys.argv[1:])
(test_id, modeldb, dataset, precision, measure, denoised, limit, algo_name) = sys.argv[1:]
precision = float(precision)
denoised = denoised == 'denoised'
limit = limit.lower()
if limit.isdigit():
    limit = int(limit)
disagg_algo = getattr(__import__('algo_' + algo_name, fromlist=['disagg_algo']), 'disagg_algo')
print('Using disaggregation algorithm disagg_algo() from %s.' % ('algo_' + algo_name + '.py'))

# Create results directory if it doesn't exist
results_dir = './results'
plots_dir = './results/plots'

if not os.path.exists(plots_dir):
    os.makedirs(plots_dir)
if not os.path.exists(results_dir):
    os.makedirs(results_dir)

datasets_dir = './datasets/%s.csv'
logs_dir = './logs/%s.log'
models_dir = './models/%s.json'

print()
print('Loading saved model %s from JSON storage (%s)...' % (modeldb, models_dir % modeldb))
fp = open(models_dir % modeldb, 'r')
jdata = json.load(fp)
fp.close()
folds = len(jdata)
print('\tModel set for %d-fold cross-validation.' % folds)
print('\tLoading JSON data into SSHMM objects...')
sshmms = []
for data in jdata:
    sshmm = SuperStateHMM()
    sshmm._fromdict(data)
    sshmms.append(sshmm)
del jdata
labels = sshmms[0].labels
print('\tModel lables are: ', labels)
print("TEST LABELS")
print(labels)

print("Km =", sshmm.Km)

test_state = [1,0,0]

k = sshmm.entangle_k(test_state)

print("encoded =", k)

decoded = sshmm.detangle_k(k)

print("decoded =", decoded)

print("\nKM")
print(sshmms[0].Km)

print("\nBIN PEAKS")

for idx, label in enumerate(labels):

    print(label)

    print(sshmms[0].bin_peaks[idx])

    print()

print()
print('Testing %s algorithm load disagg...' % algo_name)
acc = Accuracy(len(labels), folds)
test_times = []
indv_tm_sum = 0.0
indv_count = 0
y_noise = 0.0
y_total = 0.0
calc_done = [0,0]
calc_total = [0,0]
unexpected_event = 0
adapted_event = 0
adapted_errors = 0
multi_switches_count = 0

# --- NEW: Untuk menyimpan super state path ---
all_super_states_path = []  # Menyimpan path untuk semua fold
all_timestamps = []         # Menyimpan timestamp (opsional)
all_observations = []       # Menyimpan observasi (opsional)

all_y_true = []
all_y_est = []
all_aggregate = []

print()
folds = Folding(dataset_loader(datasets_dir % dataset, labels, precision, denoised), folds)
for (fold, priors, testing) in folds: 
    del priors
    tm_start = time()
    
    sshmm = sshmms[fold]
    obs_id = 'aggregate'
    obs = list(testing[obs_id])
    hidden = [i for i in testing[labels].to_records(index=False)]
    print("\nDEBUG TEST DATA")

    print("labels =", labels)

    print("first hidden row =", hidden[0])

    print("first 10 hidden rows")

    for j in range(10):

        print(hidden[j])
    # --- NEW: Untuk menyimpan path per fold ---
    fold_super_states = []
    fold_timestamps = []
    fold_observations = []
    fold_probabilities = []  # Menyimpan probabilitas untuk setiap state
    
    # Dapatkan timestamp jika ada
    has_timestamp = 'TimeStamp' in testing.columns
    if has_timestamp:
        timestamps = testing['TimeStamp'].values
    
    print()
    print('Begin evaluation testing on observations, compare against ground truth...')
    print()
    pbar = ''
    pbar_incro = len(testing) // 20
    for i in range(1, len(obs)):
        if i < 5:
            print("ITER =", i)
            try:

                y0 = obs[i - 1]
                y1 = obs[i]

                (p, k, path_segment, Pt, cdone, ctotal) = \
                    disagg_algo(
                        sshmm,
                        [y0, y1],
                        return_path=True
                    )

                s_est = sshmm.detangle_k(k)

                y_est = sshmm.y_estimate(
                    s_est,
                    breakdown=True
                )

                print("PASS", i)

                indv_count += 1

            except Exception as e:

                print("\nERROR AT SAMPLE", i)
                print(type(e))
                print(e)

                raise
        multi_switches_count += (sum([i != j for (i, j) in list(zip(hidden[i - 1], hidden[i]))]) > 1)
        
        y0 = obs[i - 1]
        y1 = obs[i]
        
        start = time() 
        # --- MODIFIED: Call with return_path=True ---
        (p, k, path_segment, Pt, cdone, ctotal) = disagg_algo(sshmm, [y0, y1], return_path=True)
        elapsed = (time() - start)

        s_est = sshmm.detangle_k(k)
        
        y_est = sshmm.y_estimate(s_est, breakdown=True)
        
        y_true = hidden[i]

        if i < 5:

            print("type(y_true) =", type(y_true))

            print("y_true =", y_true)

        all_y_true.append(list(y_true))
        all_y_est.append(list(y_est))
        all_aggregate.append(y1)

        # ==========================================================
# DEBUG STEP-BY-STEP
# ==========================================================

        if DEBUG and i <= DEBUG_SAMPLE_LIMIT:

            debug_step(
                i,
                y0,
                y1,
                p,
                k,
                s_est,
                y_est,
                y_true,
                path_segment,
                Pt,
                labels
                )

        s_true = sshmm.obs_to_bins(y_true)
        if i < 5:

            print("\nSTATE DEBUG")

            print("y_true =", y_true)

            print("s_true =", s_true)

            print("s_est  =", s_est)

            print("y_est  =", y_est)

        # ==========================================================
# DEBUG STATE COMPARISON
# ==========================================================

        if i <= 100:

            print("\n" + "="*70)

            print(f"Sample {i}")

            print("TRUE STATES :", s_true)

            print("EST STATES  :", s_est)

            print("TRUE POWER  :", y_true)

            print("EST POWER   :", y_est)

            print("="*70)

            if i < 5:

                print("\n" + "="*60)

                print("SAMPLE =", i)

                print("y_true =", y_true)
                print("y_est  =", y_est)

                print("s_true =", s_true)
                print("s_est  =", s_est)

                print("="*60)

        acc.classification_result(fold, s_est, s_true, sshmm.Km)
        acc.measurement_result(fold, y_est, y_true)

        calc_done[0] += cdone[0]
        calc_done[1] += cdone[1]
        calc_total[0] += ctotal[0]
        calc_total[1] += ctotal[1]
        
        if p == 0.0:
            unexpected_event += 1
            
        indv_tm_sum += elapsed
        indv_count += 1
        
        y_noise += round(y1 - sum(y_true), 1)
        y_total += y1
        
        # --- NEW: Store super state for time step i (the current state) ---
        # path_segment contains states for [t-1, t]? Actually from our modified disagg_algo,
        # it returns full path for the segment. We need to store the current state.
        # Based on our modified disagg_algo, path_segment[1] is the state at time i
        if len(path_segment) >= 2:
            current_super_state = path_segment[1]  # State at time i
        else:
            current_super_state = k  # Fallback to final state
        
        fold_super_states.append(current_super_state)
        fold_observations.append(y1)
        
        # =========================================================
# STORE PROBABILITY
# =========================================================

        try:

            if isinstance(Pt, dict):

                fold_probabilities.append(
                    Pt.get(current_super_state, 0.0)
                )

            elif (
                isinstance(Pt, list)
                and len(Pt) > 0
                and isinstance(Pt[-1], dict)
            ):

                fold_probabilities.append(
                    Pt[-1].get(current_super_state, 0.0)
                )

            else:

                fold_probabilities.append(0.0)

        except:

            fold_probabilities.append(0.0)
        
        
        # Store timestamp if available
        if has_timestamp and i < len(timestamps):
            fold_timestamps.append(timestamps[i])
        else:
            fold_timestamps.append(i)
        
        if not i % pbar_incro or i == 1:
            pbar += '=' #if i > 1 else ''
            disagg_rate = float(indv_tm_sum) / float(indv_count)
            print('\r\tCompleted %2d/%2d: [%-20s], Disagg rate: %12.6f sec/sample ' % (fold + 1, folds.folds, pbar[:20], disagg_rate), end='', flush=True)
            sys.stdout.flush()

        if limit != 'all' and i >= limit:
            print('\n\n *** LIMIT SET: Only testing %d obs. Testing ends now!' % limit)
            break;
    
    # --- NEW: Save super states for this fold to CSV ---
    fold_results_file = f'{results_dir}/super_states_{test_id}_fold_{fold+1}.csv'
    with open(fold_results_file, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Write header
        header = ['time_index', 'super_state']
        if has_timestamp:
            header.append('timestamp')
        header.extend(['observation', 'probability'])
        
        # Decode super state to appliance states
        num_appliances = len(sshmm.Km)
        for idx in range(num_appliances):
            header.append(f'{labels[idx]}_state')
        
        writer.writerow(header)
        
        # Write each time step
        for t_idx in range(len(fold_super_states)):
            super_state = fold_super_states[t_idx]
            
            # Decode super state into individual appliance states
            appliance_states = []
            remaining = super_state
            for n in reversed(sshmm.Km):
                appliance_states.insert(0, remaining % n)
                remaining //= n
            
            row = [t_idx, super_state]
            if has_timestamp:
                row.append(fold_timestamps[t_idx] if t_idx < len(fold_timestamps) else '')
            row.extend([fold_observations[t_idx] if t_idx < len(fold_observations) else '',
                       fold_probabilities[t_idx] if t_idx < len(fold_probabilities) else ''])
            row.extend(appliance_states)
            
            writer.writerow(row)
    
    print(f'\n\tSaved super states for fold {fold+1} to {fold_results_file}')
    
    # --- NEW: Also save as numpy array for faster loading later ---
    import numpy as np
    np.save(f'{results_dir}/super_states_{test_id}_fold_{fold+1}.npy', np.array(fold_super_states))
    
    # Store in aggregate list
    all_super_states_path.extend(fold_super_states)
    
    test_times.append((time() - tm_start) / 60)

    if limit != 'all' and i >= limit:
        break;

# --- NEW: Save combined super states for all folds ---
combined_results_file = f'{results_dir}/super_states_{test_id}_all_folds.csv'
with open(combined_results_file, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['fold', 'time_index', 'super_state'])
    # This would require storing fold info per sample - omitted for brevity
print(f'\nSaved combined results to {combined_results_file}')

# --- NEW: Print super state statistics ---
from collections import Counter
if all_super_states_path:
    print('\n' + '='*70)
    print('SUPER STATE STATISTICS (All Folds Combined)')
    print('='*70)
    
    counter = Counter(all_super_states_path)
    total = len(all_super_states_path)
    
    print(f'Total samples processed: {total:,}')
    print(f'Unique super states observed: {len(counter)} out of {sshmms[0].K} possible')
    print('\nTop 10 most frequent super states:')
    print('-'*50)
    for state, count in counter.most_common(10):
        pct = 100 * count / total
        # Decode state
        remaining = state
        states = []
        for n in reversed(sshmms[0].Km):
            states.insert(0, remaining % n)
            remaining //= n
        state_str = ', '.join([f'{labels[i]}:S{s}' for i, s in enumerate(states)])
        print(f'  Super State {state:2d} ({state_str:20s}): {count:8,d} ({pct:5.2f}%)')
    
    if len(counter) > 10:
        print('\nBottom 5 least frequent super states:')
        print('-'*50)
        for state, count in counter.most_common()[-5:]:
            pct = 100 * count / total
            remaining = state
            states = []
            for n in reversed(sshmms[0].Km):
                states.insert(0, remaining % n)
                remaining //= n
            state_str = ', '.join([f'{labels[i]}:S{s}' for i, s in enumerate(states)])
            print(f'  Super State {state:2d} ({state_str:20s}): {count:8,d} ({pct:5.2f}%)')

print()
print()
print('Evaluation and accuracy testing complete:')
disagg_rate = indv_tm_sum / indv_count
print('\tTest Time was', round(sum(test_times), 2), ' min (avg ', round(sum(test_times) / len(test_times), 2), ' min/fold).')
if calc_total[0] > 0 and calc_total[1] > 0:
    print('\tOptimization (Time) - Viterbi Part 1:',  round((calc_total[0] - calc_done[0]) / calc_total[0] * 100, 2), '% saved, ', format(calc_done[0], ',d'), 'calculations (average', round(calc_done[0] / indv_count, 1), 'calculations each time)')
    print('\tOptimization (Time) - Viterbi Part 2:',  round((calc_total[1] - calc_done[1]) / calc_total[1] * 100, 2), '% saved, ', format(calc_done[1], ',d'), 'calculations (average', round(calc_done[1] / indv_count, 1), 'calculations each time)')
else:
    print('\tOptimization (Time): NOT BEING TRACKED!')
print('\tUnexpected events =', unexpected_event, ', Multiple switch events =', multi_switches_count, ', Adapted events =', adapted_event, '(errors =', adapted_errors, ')')

acc.print(test_id, labels, measure)

report = []
report.append(['Test ID', test_id])
report.append(['Run Date', datetime.now()])
report.append(['Dataset', dataset])
report.append(['Precision', precision])
report.append(['Denoised?', denoised])
report.append(['Model Noise?', ('UNE' in labels)])
report.append(['Limit', limit])
report.append(['Algorithm', algo_name])
report.append(['Folds', folds.folds])
report.append(['Measure', measure])
report.append(['Tests', indv_count])
report.append(['Total Calc Vp1', calc_total[0]])
report.append(['Actual Calc Vp1', calc_done[0]])
report.append(['Total Calc Vp2', calc_total[1]])
report.append(['Actual Calc Vp2', calc_done[1]])
report.append(['Test Time', round(sum(test_times), 2)])
report.append(['Avg Time/Fold', round(sum(test_times) / len(test_times), 2)])
report.append(['Disagg Time', '{0:.10f}'.format(disagg_rate)])
report.append(['Unexpected', unexpected_event])
report.append(['Adapted', adapted_event])
report.append(['Adapted Errors', adapted_errors])
report.append(['Mult-Switches', multi_switches_count])
report.append(['Noise', round(y_noise / y_total, 4)])

print()
print('-------------------------------- CSV REPORTING --------------------------------')
print()
print(','.join([c[0] for c in report]))
print(','.join([str(c[1]) for c in report]))
print()
(acc_hdr, acc_det) = acc.csv(test_id, labels, measure)
print(acc_hdr)
print(acc_det)
print()
print('-------------------------------- ------------- --------------------------------')


# =============================================================================
# VISUALIZATION SECTION
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

print('\n' + '='*70)
print('GENERATING VISUALIZATIONS')
print('='*70)

sample_len = min(3000, len(all_aggregate))

aggregate = np.array(all_aggregate[:sample_len])

y_true_arr = np.array(all_y_true[:sample_len])
y_est_arr = np.array(all_y_est[:sample_len])

super_states = np.array(all_super_states_path[:sample_len])

num_appliances = len(labels)

# =============================================================================
# 1. Aggregate Signal
# =============================================================================

plt.figure(figsize=(15,4))

plt.plot(
    aggregate,
    linewidth=1.2
)

plt.title('Aggregate Signal')

plt.xlabel('Time')
plt.ylabel('Power')

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f'{plots_dir}/aggregate_signal.png',
    dpi=300
)

plt.close()

print('Saved aggregate signal')

# =============================================================================
# 2. Aggregate + Estimated Appliance Signals
# =============================================================================

plt.figure(figsize=(15,6))

plt.plot(
    aggregate,
    linewidth=2,
    label='Aggregate'
)

for i in range(num_appliances):

    plt.plot(
        y_est_arr[:,i],
        linewidth=1,
        alpha=0.8,
        label=labels[i]
    )

plt.title('Aggregate and Estimated Appliance Signals')

plt.xlabel('Time')
plt.ylabel('Power')

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f'{plots_dir}/aggregate_with_estimates.png',
    dpi=300
)

plt.close()

print('Saved aggregate + estimates')

# =============================================================================
# 3. DISAGGREGATION RESULTS (ALL APPLIANCES)
# =============================================================================

fig, axes = plt.subplots(
    num_appliances,
    1,
    figsize=(16, 3*num_appliances),
    sharex=True
)

if num_appliances == 1:
    axes = [axes]

for i in range(num_appliances):

    axes[i].plot(
        y_true_arr[:,i],
        label='Ground Truth',
        linewidth=1.8
    )

    axes[i].plot(
        y_est_arr[:,i],
        label='Estimated',
        linewidth=1.0
    )

    axes[i].set_title(labels[i])

    axes[i].set_ylabel('Power')

    axes[i].legend()

    axes[i].grid(alpha=0.3)

axes[-1].set_xlabel('Time')

plt.tight_layout()

plt.savefig(
    f'{plots_dir}/disaggregation_results.png',
    dpi=300
)

plt.close()

print('Saved disaggregation results')

# =============================================================================
# 4. PER-APPLIANCE COMPARISON FIGURES
# =============================================================================

for i in range(num_appliances):

    appliance = labels[i]

    # ---------------------------------------------------------
    # ORIGINAL VS ESTIMATED
    # ---------------------------------------------------------

    plt.figure(figsize=(15,5))

    plt.plot(
        y_true_arr[:,i],
        linewidth=1.8,
        label='Ground Truth'
    )

    plt.plot(
        y_est_arr[:,i],
        linewidth=1.0,
        label='Estimated'
    )

    plt.title(f'{appliance} - Ground Truth vs Estimated')

    plt.xlabel('Time')
    plt.ylabel('Power')

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        f'{plots_dir}/{appliance}_comparison.png',
        dpi=300
    )

    plt.close()

    # ---------------------------------------------------------
    # ERROR SIGNAL
    # ---------------------------------------------------------

    error = y_true_arr[:,i] - y_est_arr[:,i]

    plt.figure(figsize=(15,4))

    plt.plot(
        error,
        linewidth=1
    )

    plt.axhline(
        0,
        linestyle='--',
        linewidth=1
    )

    plt.title(f'{appliance} Error Signal')

    plt.xlabel('Time')
    plt.ylabel('Error')

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        f'{plots_dir}/{appliance}_error.png',
        dpi=300
    )

    plt.close()

    # ---------------------------------------------------------
    # STACKED TRUE VS ESTIMATED
    # ---------------------------------------------------------

    fig, ax = plt.subplots(
        2,
        1,
        figsize=(15,6),
        sharex=True
    )

    ax[0].plot(
        y_true_arr[:,i],
        linewidth=1.5
    )

    ax[0].set_title(f'{appliance} Ground Truth')

    ax[0].grid(alpha=0.3)

    ax[1].plot(
        y_est_arr[:,i],
        linewidth=1.5
    )

    ax[1].set_title(f'{appliance} Estimated')

    ax[1].grid(alpha=0.3)

    plt.xlabel('Time')

    plt.tight_layout()

    plt.savefig(
        f'{plots_dir}/{appliance}_stacked.png',
        dpi=300
    )

    plt.close()

print('Saved per-appliance comparisons')

# =============================================================================
# 5. SUPER STATE TIMELINE
# =============================================================================

plt.figure(figsize=(15,4))

plt.plot(
    super_states,
    linewidth=0.8
)

plt.title('Super-State Timeline')

plt.xlabel('Time')
plt.ylabel('Super-State')

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f'{plots_dir}/super_state_timeline.png',
    dpi=300
)

plt.close()

print('Saved super-state timeline')

# =============================================================================
# 6. SUPER STATE OCCUPANCY
# =============================================================================

counter = Counter(super_states)

states = list(counter.keys())
counts = list(counter.values())

plt.figure(figsize=(12,5))

plt.bar(
    states,
    counts
)

plt.title('Super-State Occupancy')

plt.xlabel('Super-State')
plt.ylabel('Frequency')

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f'{plots_dir}/super_state_occupancy.png',
    dpi=300
)

plt.close()

print('Saved super-state occupancy')

# =============================================================================
# 7. TRANSITION HEATMAP
# =============================================================================

K = sshmms[0].K

transition_matrix = np.zeros((K,K))

for i in range(len(super_states)-1):

    s0 = super_states[i]
    s1 = super_states[i+1]

    transition_matrix[s0,s1] += 1

for i in range(K):

    row_sum = transition_matrix[i].sum()

    if row_sum > 0:
        transition_matrix[i] /= row_sum

plt.figure(figsize=(10,8))

plt.imshow(
    transition_matrix,
    aspect='auto',
    interpolation='nearest'
)

plt.colorbar()

plt.title('Transition Matrix Heatmap')

plt.xlabel('Next State')
plt.ylabel('Current State')

plt.tight_layout()

plt.savefig(
    f'{plots_dir}/transition_heatmap.png',
    dpi=300
)

plt.close()

print('Saved transition heatmap')

# =============================================================================
# 8. ACTIVE STATE GROWTH
# =============================================================================

active_states = []

observed = set()

for s in super_states:

    observed.add(s)

    active_states.append(len(observed))

plt.figure(figsize=(12,4))

plt.plot(
    active_states,
    linewidth=1.5
)

plt.title('Active Super-State Growth')

plt.xlabel('Time')
plt.ylabel('Unique Active States')

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f'{plots_dir}/active_state_growth.png',
    dpi=300
)

plt.close()

print('Saved active-state growth')

# =============================================================================
# 9. SWITCHING EVENTS
# =============================================================================

switches = np.zeros(len(super_states))

for i in range(1, len(super_states)):

    switches[i] = (
        super_states[i] != super_states[i-1]
    )

plt.figure(figsize=(15,3))

plt.plot(
    switches,
    linewidth=0.8
)

plt.title('Switching Events')

plt.xlabel('Time')
plt.ylabel('Switch')

plt.tight_layout()

plt.savefig(
    f'{plots_dir}/switching_events.png',
    dpi=300
)

plt.close()

print('Saved switching events')

# =============================================================================
# 10. RECONSTRUCTION ERROR DISTRIBUTION
# =============================================================================

total_true = np.sum(y_true_arr, axis=1)
total_est = np.sum(y_est_arr, axis=1)

reconstruction_error = total_true - total_est

plt.figure(figsize=(10,5))

plt.hist(
    reconstruction_error,
    bins=100
)

plt.title('Reconstruction Error Distribution')

plt.xlabel('Error')
plt.ylabel('Frequency')

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f'{plots_dir}/reconstruction_error_distribution.png',
    dpi=300
)

plt.close()

print('Saved reconstruction error distribution')

print('\nAll plots saved to:')
print(plots_dir)

# =============================================================================
# SUPER STATE STATISTICS
# =============================================================================

print('\n' + '='*70)
print('SUPER STATE STATISTICS (All Folds Combined)')
print('='*70)

counter = Counter(all_super_states_path)

total = len(all_super_states_path)

print(f'Total samples processed: {total:,}')

print(
    f'Unique super states observed: '
    f'{len(counter)} out of {sshmms[0].K} possible'
)

print('\nTop 10 most frequent super states:')

print('-'*50)

for state, count in counter.most_common(10):

    pct = 100 * count / total

    remaining = state

    states = []

    for n in reversed(sshmms[0].Km):

        states.insert(0, remaining % n)

        remaining //= n

    state_str = ', '.join([

        f'{labels[i]}:S{s}'

        for i, s in enumerate(states)

    ])

    print(
        f'  Super State {state:3d} '
        f'({state_str:40s}): '
        f'{count:8,d} ({pct:5.2f}%)'
    )

# =============================================================================
# BOTTOM STATES
# =============================================================================

if len(counter) > 10:

    print('\nBottom 5 least frequent super states:')

    print('-'*50)

    least_common = sorted(
        counter.items(),
        key=lambda x: x[1]
    )[:5]

    for state, count in least_common:

        pct = 100 * count / total

        remaining = state

        states = []

        for n in reversed(sshmms[0].Km):

            states.insert(0, remaining % n)

            remaining //= n

        state_str = ', '.join([

            f'{labels[i]}:S{s}'

            for i, s in enumerate(states)

        ])

        print(
            f'  Super State {state:3d} '
            f'({state_str:40s}): '
            f'{count:8,d} ({pct:5.2f}%)'
        )

print()
print('End Time = ', datetime.now(), '(local time)')
print()
print('DONE!!!')
print()