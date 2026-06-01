import pandas as pd
import os

# ── Paths ─────────────────────────────────────────────────────────────────────
CSV_PATH      = '/home/vikash/Documents/imar_project/joint_error_analysis_report.csv'
LOOKUP_CSV    = '/home/vikash/Documents/imar_project/joint_error_ranked_lookup.csv'

# ── Load CSV and sort by max_error_mm ─────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
df_sorted = df.sort_values('max_error_mm').reset_index(drop=True)

# Add rank column (1-indexed)
df_sorted.insert(0, 'rank', range(1, len(df_sorted) + 1))

# Select key columns for lookup
lookup_df = df_sorted[['rank', 'file', 'max_error_mm', 'mean_error_mm', 'n_bad_joints', 'failed']]

# Save to CSV
lookup_df.to_csv(LOOKUP_CSV, index=False)
print(f"Lookup CSV saved → {LOOKUP_CSV}")
print(f"\nFormat: rank, file, max_error_mm, mean_error_mm, n_bad_joints, failed")
print(f"Total entries: {len(lookup_df)}\n")

# ── Interactive lookup ────────────────────────────────────────────────────────
print("="*100)
print("INTERACTIVE LOOKUP: Enter a rank (1-746) to find the filename and errors")
print("="*100)

while True:
    try:
        user_input = input("\nEnter rank (or 'quit' to exit): ").strip()
        
        if user_input.lower() == 'quit':
            print("Exiting.")
            break
        
        rank = int(user_input)
        
        if rank < 1 or rank > len(lookup_df):
            print(f"ERROR: Rank must be between 1 and {len(lookup_df)}")
            continue
        
        # Get the row (rank is 1-indexed, so subtract 1 for 0-indexed access)
        row = lookup_df.iloc[rank - 1]
        
        print(f"\n{'─'*100}")
        print(f"Rank {rank}:")
        print(f"  File:          {row['file']}")
        print(f"  Max error:     {row['max_error_mm']:.2f} mm")
        print(f"  Mean error:    {row['mean_error_mm']:.2f} mm")
        print(f"  Bad joints:    {row['n_bad_joints']}")
        print(f"  Status:        {'FAILED' if row['failed'] else 'PASSED'}")
        print(f"{'─'*100}")
        
    except ValueError:
        print("ERROR: Please enter a valid integer or 'quit'")
    except Exception as e:
        print(f"ERROR: {e}")

print(f"\nFor batch lookups, use the CSV file: {LOOKUP_CSV}")
