# src/exporter.py
import pandas as pd
import os
import config
from logger import log


def validate_final_schedule(physical_schedule: dict, nodes_df: pd.DataFrame):
    """
    Post-pipeline constraint validator.

    FIX — Run this BEFORE exporting so the OCC never receives an infeasible
    schedule. Catches:
      1. Duplicate flight assignments (same flight on two different tails)
      2. Airport continuity violations (plane teleports between flights)
      3. TAT violations (turnaround < 35 min)
      4. Aircraft type mismatches (NARROW tail assigned WIDE flight)

    If any violation is found, it is logged as ERROR (not raised) so the
    export still completes — the OCC gets the schedule with a clear audit
    trail of exactly which legs are problematic.
    """
    log.info("Running post-pipeline schedule validator...")

    flight_count = {}
    violations   = []
    min_tat      = config.MIN_TAT_MINUTES

    # Build a lookup for fast access
    lookup = nodes_df.set_index('Unique_Flight_ID').to_dict('index')

    for tail, chain in physical_schedule.items():
        for fid in chain:
            flight_count[fid] = flight_count.get(fid, 0) + 1

        for i in range(len(chain) - 1):
            f1 = lookup.get(chain[i])
            f2 = lookup.get(chain[i + 1])
            if f1 is None or f2 is None:
                violations.append(f"[UNKNOWN_FLIGHT] Tail {tail}: {chain[i]} or {chain[i+1]} not in nodes_df")
                continue

            # Airport continuity
            if f1['Off Point'] != f2['Board Point']:
                violations.append(
                    f"[AIRPORT_BREAK] Tail {tail}: "
                    f"{chain[i]} lands {f1['Off Point']} but "
                    f"{chain[i+1]} departs {f2['Board Point']}"
                )

            # TAT
            tat = (f2['Departure Datetime'] - f1['Arrival Datetime']).total_seconds() / 60
            if tat < min_tat:
                violations.append(
                    f"[TAT_VIOLATION] Tail {tail}: "
                    f"{chain[i]}->{chain[i+1]}: TAT={tat:.1f} min < {min_tat} min"
                )

            # Type mismatch
            t1 = f1.get('Aircraft_Type', 'NARROW')
            t2 = f2.get('Aircraft_Type', 'NARROW')
            if t1 != t2:
                violations.append(
                    f"[TYPE_MISMATCH] Tail {tail}: "
                    f"{chain[i]} is {t1} but {chain[i+1]} is {t2}"
                )

    # Duplicate flights
    duplicates = {f: c for f, c in flight_count.items() if c > 1}
    for fid, cnt in duplicates.items():
        violations.append(f"[DUPLICATE] Flight {fid} assigned to {cnt} tails")

    if violations:
        log.error(
            "SCHEDULE VALIDATION FAILED — %d violation(s) found:", len(violations)
        )
        for v in violations:
            log.error("  %s", v)
    else:
        total_flights = sum(len(c) for c in physical_schedule.values())
        log.info(
            "Schedule validation PASSED: %d tails, %d flights, 0 violations.",
            len(physical_schedule), total_flights
        )

    return violations


def export_schedule_to_csv(physical_schedule: dict, nodes_df: pd.DataFrame):
    """
    Translate the mathematical schedule into a human-readable OCC-ready CSV.

    FIX — SPARE tail flagging:
    The LNS can assign flights to synthetic 'SPARE_NNN' tails when no slot
    exists in the 350-physical-tail schedule. Previously these appeared
    identical to real registrations in the CSV. Now we add an 'Assignment_Type'
    column ('PHYSICAL' or 'SPARE_REQUIRED') so the OCC immediately knows
    which rows need manual intervention (ferry flight, crew swap, etc.).

    FIX — Run validator first so any infeasibilities are logged before export.
    """
    log.info("Translating math variables to operational schedule format...")

    # Run validator first — errors logged but export continues
    validate_final_schedule(physical_schedule, nodes_df)

    lookup = nodes_df.set_index('Unique_Flight_ID').to_dict('index')
    operational_rows = []

    spare_tails    = [t for t in physical_schedule if t.startswith("SPARE")]
    physical_tails = [t for t in physical_schedule if not t.startswith("SPARE")]

    for tail in physical_tails + spare_tails:
        chain          = physical_schedule[tail]
        is_spare       = tail.startswith("SPARE")
        assignment_type = "SPARE_REQUIRED" if is_spare else "PHYSICAL"
        sequence_num   = 1

        for fid in chain:
            fd = lookup.get(fid)
            if fd is None:
                log.warning("Flight %s not found in nodes_df — skipping export row.", fid)
                continue

            operational_rows.append({
                'Aircraft Registration':          tail,
                'Assignment_Type':                assignment_type,
                'Routing Sequence':               sequence_num,
                'Flight Number':                  fd['Flight Number'],
                'Date':                           fd['Departure Datetime'].strftime('%Y-%m-%d'),
                'Origin':                         fd['Board Point'],
                'Destination':                    fd['Off Point'],
                'STD (Scheduled Time of Departure)': fd['Departure Datetime'].strftime('%H:%M'),
                'STA (Scheduled Time of Arrival)':   fd['Arrival Datetime'].strftime('%H:%M'),
                'Capacity':                       fd['Capacity'],
                'Aircraft_Type':                  fd.get('Aircraft_Type', 'UNKNOWN'),
            })
            sequence_num += 1

    final_df = pd.DataFrame(operational_rows)
    final_df = final_df.sort_values(
        by=['Assignment_Type', 'Aircraft Registration', 'Routing Sequence']
    )

    output_path = os.path.join(config.OUTPUT_DIR, "Final_Operational_Schedule.csv")
    final_df.to_csv(output_path, index=False)

    # ── Summary stats for OCC handoff ────────────────────────────────────
    total_flights  = len(final_df)
    spare_flights  = len(final_df[final_df['Assignment_Type'] == 'SPARE_REQUIRED'])
    phys_flights   = total_flights - spare_flights

    log.info("SUCCESS: Operational schedule saved to: %s", output_path)
    log.info(
        "Coverage: %d flights on physical tails | %d flights on spare tails | "
        "%d total (%.1f%% physical coverage)",
        phys_flights, spare_flights, total_flights,
        100 * phys_flights / total_flights if total_flights else 0
    )

    if spare_tails:
        log.warning(
            "OCC ACTION REQUIRED: %d spare tail(s) used for %d flight(s). "
            "Review SPARE_REQUIRED rows in the output CSV.",
            len(spare_tails), spare_flights
        )