# src/iterative_optimizer.py
from logger import log
import copy

def run_iterative_improvement(physical_schedule, unassigned_routes, nodes_df, iterations=3):
    """
    Upgraded Phase 13: Large Neighborhood Search (LNS).
    Instead of just checking ends, it searches for gaps 'inside' existing routes.
    """
    log.info(f"Starting Advanced LNS Loop. Iterations: {iterations}")
    
    current_schedule = copy.deepcopy(physical_schedule)
    orphans = copy.deepcopy(unassigned_routes)
    min_tat = 35 # Client standard
    
    for i in range(iterations):
        if not orphans:
            log.info("Optimization converged: All flights assigned.")
            break
            
        still_orphaned = []
        for orphan_chain in orphans:
            success = False
            o_first = nodes_df[nodes_df['Unique_Flight_ID'] == orphan_chain[0]].iloc[0]
            o_last = nodes_df[nodes_df['Unique_Flight_ID'] == orphan_chain[-1]].iloc[0]

            for tail, assigned_chain in current_schedule.items():
                # --- STRATEGY: INTERNAL SANDWICH ---
                # Look at every gap between Flight J and Flight J+1
                for idx in range(len(assigned_chain) - 1):
                    f_prev = nodes_df[nodes_df['Unique_Flight_ID'] == assigned_chain[idx]].iloc[0]
                    f_next = nodes_df[nodes_df['Unique_Flight_ID'] == assigned_chain[idx+1]].iloc[0]
                    
                    # 1. Check Space Continuity (Airport matching)
                    if (f_prev['Off Point'] == o_first['Board Point']) and \
                       (o_last['Off Point'] == f_next['Board Point']):
                        
                        # 2. Check Time Continuity (Turnaround buffer)
                        gap_start = (o_first['Departure Datetime'] - f_prev['Arrival Datetime']).total_seconds() / 60
                        gap_end = (f_next['Departure Datetime'] - o_last['Arrival Datetime']).total_seconds() / 60
                        
                        if gap_start >= min_tat and gap_end >= min_tat:
                            # SUCCESS: Insert orphan into the middle of the chain
                            new_chain = assigned_chain[:idx+1] + orphan_chain + assigned_chain[idx+1:]
                            current_schedule[tail] = new_chain
                            success = True
                            log.info(f"LNS: Sandwiched orphan into Tail {tail} between {assigned_chain[idx]} and {assigned_chain[idx+1]}")
                            break
                
                if success: break
                
                # --- FALLBACK: APPEND/PREPEND ---
                # (Keep the existing logic for ends as a backup)
                t_first = nodes_df[nodes_df['Unique_Flight_ID'] == assigned_chain[0]].iloc[0]
                t_last = nodes_df[nodes_df['Unique_Flight_ID'] == assigned_chain[-1]].iloc[0]
                
                if (t_last['Off Point'] == o_first['Board Point']) and \
                   ((o_first['Departure Datetime'] - t_last['Arrival Datetime']).total_seconds() / 60 >= min_tat):
                    assigned_chain.extend(orphan_chain)
                    success = True; break
                
                if (o_last['Off Point'] == t_first['Board Point']) and \
                   ((t_first['Departure Datetime'] - o_last['Arrival Datetime']).total_seconds() / 60 >= min_tat):
                    current_schedule[tail] = orphan_chain + assigned_chain
                    success = True; break

            if not success:
                still_orphaned.append(orphan_chain)
        
        orphans = still_orphaned
        log.info(f"Iteration {i+1} complete. Remaining orphans: {len(orphans)}")

    return current_schedule