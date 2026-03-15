import numpy as np
from scipy.spatial.transform import Rotation as R
import csv

# Umeyama Parameters
s = 3.360425702380998
rot_mtx = np.array([
    [-0.47433261, 0.30029016, -0.82754722],
    [0.87134827, 0.02609103, -0.48997086],
    [-0.12554187, -0.953491, -0.27403314]
])
t_align = np.array([2.04120148, 0.48718718, 1.13547461])
r_align = R.from_matrix(rot_mtx)

def transform_point_or_pose(row):
    try:
        ts = row[0]
        p_type = row[1]
        # Raw Position (x, y, z)
        p_raw = np.array([float(row[2]), float(row[3]), float(row[4])])
        
        # 1. Apply Similarity Transform to Position: s * (R * p) + t
        p_aligned = s * (rot_mtx @ p_raw) + t_align
        
        # 2. Handle Orientation based on Type
        if p_type == 'P':
            # Rotate the camera orientation
            q_raw = [float(row[5]), float(row[6]), float(row[7]), float(row[8])]
            r_raw = R.from_quat(q_raw)
            q_aligned = (r_align * r_raw).as_quat()
        else:
            # Map points (M) don't have orientation, keep as 0s
            q_aligned = [0, 0, 0, 0]
            
        return [f"{ts}", p_type, 
                f"{p_aligned[0]:.6f}", f"{p_aligned[1]:.6f}", f"{p_aligned[2]:.6f}",
                f"{q_aligned[0]:.6f}", f"{q_aligned[1]:.6f}", f"{q_aligned[2]:.6f}", f"{q_aligned[3]:.6f}"]
    except (ValueError, IndexError):
        return None

# Process the file using CSV module for robustness
input_file = "t1_vggt_unscaled.csv"
output_file = "t1_vggt.csv"

with open(input_file, 'r') as f_in, open(output_file, 'w', newline='') as f_out:
    reader = csv.reader(f_in)
    writer = csv.writer(f_out)
    
    header = next(reader) # Skip header
    writer.writerow(header)
    
    count_p = 0
    count_m = 0
    
    for row in reader:
        transformed = transform_point_or_pose(row)
        if transformed:
            writer.writerow(transformed)
            if transformed[1] == 'P': count_p += 1
            else: count_m += 1

print(f"Alignment complete!")
print(f"Processed {count_p} Poses and {count_m} Map Points.")