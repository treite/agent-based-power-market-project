import pandas as pd
from pathlib import Path
import re

def filter_csv(source_path, target_path, columns, start_time=None, end_time=None):
    df = pd.read_csv(source_path, sep=';')
    if start_time or end_time:
        df['DateTime'] = pd.to_datetime(df['DateTime'])
        if start_time:
            df = df[df['DateTime'] >= pd.to_datetime(start_time)]
        if end_time:
            df = df[df['DateTime'] <= pd.to_datetime(end_time)]
    filtered_df = df[columns]
    filtered_df.to_csv(target_path, index=False)

def do_filtering():
    source_file = Path(__file__).resolve().parent.parent.parent / 'data' / 'day0' / 'Volue Insight.csv'
    target_dir = Path(__file__).resolve().parent.parent.parent / 'data' / 'day0' / 'Volue Insight filtered.csv'
    filter_csv(
        source_path=source_file,
        target_path=target_dir,
        columns=['DateTime', 'EC00 12 Sep', 'EC00Ens 12 Sep'],
    )

def filter_week34_data():
    """Filter all CSV files in the data/week34 directory"""
    week34_dir = Path(__file__).resolve().parent.parent.parent / 'data' / 'week34'
    
    # Check if week34 directory exists
    if not week34_dir.exists():
        print(f"Week34 directory not found: {week34_dir}")
        return

    # Find all CSV files in week34 directory
    csv_files = list(week34_dir.glob('*.csv'))

    if not csv_files:
        print(f"No CSV files found in {week34_dir}")
        return
    
    for csv_file in csv_files:
        # Skip already filtered files
        if 'filtered' in csv_file.name:
            continue
        
        # Extract date number from filename (e.g., "14" from "Volue Insight 14.csv")
        match = re.search(r'Volue Insight (\d+)', csv_file.name)
        if not match:
            print(f"Skipping {csv_file.name} - doesn't match expected pattern")
            continue
            
        date_number = match.group(1)
        
        # Create filtered filename
        filtered_filename = csv_file.stem + ' filtered.csv'
        target_path = week34_dir / filtered_filename
        
        try:
            # Create dynamic column names based on the date number
            columns = ['DateTime', f'EC00 {date_number} Aug', f'EC00Ens {date_number} Aug']
            
            # Apply filtering with dynamic column names
            filter_csv(
                source_path=csv_file,
                target_path=target_path,
                columns=columns,
            )
            print(f"Filtered {csv_file.name} -> {filtered_filename} (date: {date_number})")
            
        except Exception as e:
            print(f"Error filtering {csv_file.name}: {e}")

def filter_all_data():
    """Filter both day0 and week38 data"""
    print("Filtering day0 data...")
    do_filtering()

    print("Filtering week34 data...")
    filter_week34_data()

def combine_actuals_data():
    """Combine actuals data from all CSV files in week34 directory into one continuous dataset"""
    week34_dir = Path(__file__).resolve().parent.parent.parent / 'data' / 'week34'

    if not week34_dir.exists():
        print(f"Week34 directory not found: {week34_dir}")
        return

    # Find all CSV files in week34 directory
    csv_files = list(week34_dir.glob('*.csv'))

    if not csv_files:
        print(f"No CSV files found in {week34_dir}")
        return
    
    all_actuals = []
    
    for csv_file in csv_files:
        # Skip already filtered/combined files
        if 'filtered' in csv_file.name or 'actuals' in csv_file.name or 'combined' in csv_file.name:
            continue
        
        try:
            # Read the CSV file
            df = pd.read_csv(csv_file, sep=';')
            
            # Check if Actuals column exists
            if 'Actuals' not in df.columns:
                print(f"No 'Actuals' column in {csv_file.name}")
                continue
            
            # Convert DateTime column
            df['DateTime'] = pd.to_datetime(df['DateTime'])
            
            # Extract only DateTime and Actuals columns
            actuals_df = df[['DateTime', 'Actuals']].copy()
            
            # Remove any rows with missing data
            actuals_df = actuals_df.dropna()
            
            all_actuals.append(actuals_df)
            print(f"Processed {len(actuals_df)} records from {csv_file.name}")
            
        except Exception as e:
            print(f"Error processing {csv_file.name}: {e}")
    
    if not all_actuals:
        print("No actuals data found to combine")
        return
    
    # Concatenate all DataFrames
    combined_df = pd.concat(all_actuals, ignore_index=True)
    
    # Remove duplicates (keep first occurrence for overlapping timestamps)
    combined_df = combined_df.drop_duplicates(subset=['DateTime'], keep='first')
    
    # Sort by DateTime
    combined_df = combined_df.sort_values('DateTime')
    
    # Reset index
    combined_df = combined_df.reset_index(drop=True)
    
    # Save combined actuals file
    output_path = week34_dir / 'combined_actuals.csv'
    combined_df.to_csv(output_path, index=False)
    print(f"Combined actuals saved to: {output_path}")
    print(f"Total records: {len(combined_df)}")
    print(f"Date range: {combined_df['DateTime'].min()} to {combined_df['DateTime'].max()}")

if __name__ == "__main__":
    filter_all_data()
    print("\nCombining actuals data...")
    combine_actuals_data()