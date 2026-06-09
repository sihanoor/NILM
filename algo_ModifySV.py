#
# Alogirhtm/Module: the sparse Viterbi alorithm (algo_SparseViterbi.py)
# Copyright (C) 2013-2015 Stephen Makonin. All Right Reserved.
# Modified: Added full path tracking for super state extraction
#

def dict_argmax(d):
    m_idx = m_val = 0
    
    for (idx, val) in d.items():
        if val > m_val:
            m_val = val
            m_idx = idx

    return (m_val, m_idx)


def disagg_algo(hmm, y, return_path=False):  
    """
    Sparse Viterbi algorithm for load disaggregation.
    
    Parameters:
        hmm: SSHMM model object
        y: list/array of observations (aggregate power)
        return_path: if True, returns full state path and probabilities
        
    Returns:
        If return_path=False: (max_prob, final_state, Pt_last, cdone, ctotal)
        If return_path=True: (max_prob, final_state, path, all_Pt, cdone, ctotal)
    """
    T = len(y)
    K = hmm.K
    
    P0 = hmm.P0
    A = hmm.A
    B = hmm.B
    
    cdone = [0, 0]
    ctotal = [K, K * K]
    
    # For storing all time steps' probability dictionaries
    all_Pt = []  # Will store Pt for each time step
    
    # For backtracking: store previous state for each current state at each time
    # Structure: prev_state[t][current_state] = previous_state
    prev_state = []  # List of dicts
    
    # --- Initialization (t=0) ---
    Pt_curr = {}
    prev_curr = {}
    
    for (j, p_b) in B[y[0]]:
        if P0[j] == 0:
            continue        
        Pt_curr[j] = P0[j] * p_b
        prev_curr[j] = -1  # No previous state for t=0
        cdone[0] += 1
    
    all_Pt.append(Pt_curr.copy())
    prev_state.append(prev_curr.copy())
    
    # --- Recursion (t=1 to T-1) ---
    for t in range(1, T):
        Pt_next = {}
        prev_next = {}
        
        for (j, p_b) in B[y[t]]:
            best_prob = -1
            best_i = -1
            
            # Iterate over possible previous states i that transition to j
            for (i, p_a) in A[j]:
                if i not in Pt_curr:
                    continue
                
                prob = Pt_curr[i] * p_a * p_b
                cdone[1] += 1
                
                if prob > best_prob:
                    best_prob = prob
                    best_i = i
            
            if best_i != -1:
                Pt_next[j] = best_prob
                prev_next[j] = best_i
        
        # Store for this time step
        all_Pt.append(Pt_next.copy())
        prev_state.append(prev_next.copy())
        Pt_curr = Pt_next
    
    # --- Termination ---
    max_prob, final_state = dict_argmax(Pt_curr)
    
    if not return_path:
        # Original return format for backward compatibility
        return (max_prob, final_state, Pt_curr, cdone, ctotal)
    
    # --- Backtracking to get full path ---
    path = [0] * T
    path[T-1] = final_state
    
    # Backtrack from t = T-1 down to 0
    for t in range(T-1, 0, -1):
        current_state = path[t]
        if current_state in prev_state[t]:
            path[t-1] = prev_state[t][current_state]
        else:
            # Should not happen if state is valid, but handle gracefully
            path[t-1] = 0
    
    return (max_prob, final_state, path, all_Pt, cdone, ctotal)


# Optional: Helper function to decode super state into appliance states
def decode_super_state(super_state_id, num_states_per_appliance=[4, 4]):
    """
    Decode super state ID into individual appliance states.
    
    Parameters:
        super_state_id: integer from 0 to product(num_states_per_appliance)-1
        num_states_per_appliance: list of number of states for each appliance
                                 e.g., [4, 4] for FGE and HPE
    
    Returns:
        List of appliance states
    """
    states = []
    remaining = super_state_id
    for n in reversed(num_states_per_appliance):
        states.insert(0, remaining % n)
        remaining //= n
    return states


# Example usage function to save results
def save_disaggregation_results(hmm, observations, output_file, appliance_names=['FGE', 'HPE']):
    """
    Run disaggregation and save super state path to file.
    
    Parameters:
        hmm: SSHMM model
        observations: list/array of aggregate power readings
        output_file: path to save results (CSV format)
        appliance_names: names of appliances for column headers
    """
    import csv
    
    # Run Viterbi with path tracking
    max_prob, final_state, path, all_Pt, cdone, ctotal = disagg_algo(hmm, observations, return_path=True)
    
    # Determine number of appliances from model's Km
    num_appliances = len(hmm.Km) if hasattr(hmm, 'Km') else 2
    states_per_appliance = hmm.Km if hasattr(hmm, 'Km') else [4, 4]
    
    # Write to CSV
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Write header
        header = ['time_step', 'super_state']
        for i, name in enumerate(appliance_names):
            header.append(f'{name}_state')
        header.append('probability')
        writer.writerow(header)
        
        # Write each time step
        for t, super_state in enumerate(path):
            appliance_states = decode_super_state(super_state, states_per_appliance)
            
            # Get probability for this state at this time (if available)
            prob = all_Pt[t].get(super_state, 0) if t < len(all_Pt) else 0
            
            row = [t, super_state] + appliance_states + [prob]
            writer.writerow(row)
    
    print(f"Results saved to {output_file}")
    print(f"Total super states: {len(path)}")
    print(f"Unique super states: {len(set(path))}")
    
    return path, all_Pt


# Example: Function to get super state statistics
def get_super_state_statistics(path):
    """
    Calculate statistics of super state occurrences.
    
    Parameters:
        path: list of super state IDs
    
    Returns:
        Dictionary with statistics
    """
    from collections import Counter
    
    total = len(path)
    counter = Counter(path)
    
    stats = {
        'total_samples': total,
        'unique_states': len(counter),
        'most_common': counter.most_common(5),
        'least_common': counter.most_common()[-5:] if len(counter) >= 5 else counter.most_common(),
        'distribution': dict(counter)
    }
    
    print(f"\n--- Super State Statistics ---")
    print(f"Total samples: {total}")
    print(f"Unique super states: {stats['unique_states']}")
    print(f"\nTop 5 most common super states:")
    for state, count in stats['most_common']:
        pct = 100 * count / total
        print(f"  State {state:2d}: {count:8d} ({pct:5.2f}%)")
    
    return stats