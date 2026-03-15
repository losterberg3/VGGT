import csv

input_file = 't6_vggt_unscaled.csv'  # Change this to your actual filename
output_file = '/home/larsosterberg/msl/orb_ws/euroc/vggt_traj.txt'

with open(input_file, 'r') as f_in, open(output_file, 'w') as f_out:
    # Use DictReader to handle the header
    reader = csv.DictReader(f_in)
    
    # Optional: Write a comment line at the top
    f_out.write("# timestamp tx ty tz qx qy qz qw\n")
    
    count = 0
    for row in reader:
        # Only process rows where type is 'P'
        if row['type'] == 'P':
            # Extract values based on header names
            line = f"{row['timestamp']} {row['x']} {row['y']} {row['z']} " \
                   f"{row['qx']} {row['qy']} {row['qz']} {row['qw']}\n"
            f_out.write(line)
            count += 1

print(f"Conversion complete. Extracted {count} poses to {output_file}")