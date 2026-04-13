# src/iterative_optimizer.py
from logger import log
import copy

def _build_flight_lookup(nodes_df):
    lookup = {}
    for _, row in nodes_df.iterrows():
        lookup[row['Unique_Flight_ID']] = {
            'dep': row['Departure Datetime'], 'arr': row['Arrival Datetime'],
            'from': row['Board Point'], 'to': row['Off Point'],
            'type': row.get('Aircraft_Type', 'NARROW'),
        }
    return lookup

def run_iterative_improvement(physical_schedule, unassigned_routes, nodes_df, iterations=3):
    """ Advanced LNS: Sandwiches orphans into the layover gaps of the 350 physical planes. """
    log.info(f"Starting Advanced LNS Loop. Iterations: {iterations}")
    current_schedule = copy.deepcopy(physical_schedule)
    orphans = copy.deepcopy(unassigned_routes)
    lookup = _build_flight_lookup(nodes_df)
    min_tat = 35 
    
    for i in range(iterations):
        if not orphans: break
        still_orphaned = []
        
        for orphan_chain in orphans:
            success = False
            o_first, o_last = lookup[orphan_chain[0]], lookup[orphan_chain[-1]]
            o_type = o_first['type']

            for tail, assigned_chain in current_schedule.items():
                if lookup[assigned_chain[0]]['type'] != o_type: continue # STRICT TYPE CHECK
                
                # Try internal sandwich
                for idx in range(len(assigned_chain) - 1):
                    f_prev, f_next = lookup[assigned_chain[idx]], lookup[assigned_chain[idx+1]]
                    
                    if (f_prev['to'] == o_first['from']) and (o_last['to'] == f_next['from']):
                        gap_start = (o_first['dep'] - f_prev['arr']).total_seconds() / 60
                        gap_end = (f_next['dep'] - o_last['arr']).total_seconds() / 60
                        
                        if gap_start >= min_tat and gap_end >= min_tat:
                            current_schedule[tail] = assigned_chain[:idx+1] + orphan_chain + assigned_chain[idx+1:]
                            success = True; break
                if success: break
                
                # Try appending to end
                t_last = lookup[assigned_chain[-1]]
                if (t_last['to'] == o_first['from']) and ((o_first['dep'] - t_last['arr']).total_seconds() / 60 >= min_tat):
                    assigned_chain.extend(orphan_chain)
                    success = True; break

            if not success: still_orphaned.append(orphan_chain)
        orphans = still_orphaned
        log.info(f"Iteration {i+1} complete. Remaining orphans: {len(orphans)}")

    # Force any remaining orphans onto SPARE tails so the OCC can see them
    spare_count = 1
    for orphan in orphans:
        current_schedule[f"SPARE_{spare_count:03d}"] = orphan
        spare_count += 1

    return current_schedule