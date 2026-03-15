import os
import glob
import time
import argparse
import csv
from scipy.spatial.transform import Rotation as R

import numpy as np
import torch
from torchvision.transforms.functional import to_pil_image
from tqdm.auto import tqdm
import cv2

import vggt_slam.slam_utils as utils
from vggt_slam.solver import Solver
from vggt.models.vggt import VGGT

# Add the parser back for stand-alone execution
parser = argparse.ArgumentParser(description="VGGT-SLAM demo")
parser.add_argument("--image_folder", type=str, required=True)
parser.add_argument("--log_results", action="store_true")
parser.add_argument("--log_path", type=str, default="vggt_slam_t1.csv")
parser.add_argument("--min_disparity", type=float, default=10)
parser.add_argument("--submap_size", type=int, default=16)
parser.add_argument("--overlapping_window_size", type=int, default=1)
parser.add_argument("--max_loops", type=int, default=1)
parser.add_argument("--conf_threshold", type=float, default=25.0)
parser.add_argument("--lc_thres", type=float, default=0.95)
parser.add_argument("--vis_voxel_size", type=float, default=None)
parser.add_argument("--run_os", action="store_true")

def main():
    args = parser.parse_args()

    # SSH Safety: Strictly no GUIs
    args.vis_map = False 
    args.vis_flow = False
    use_optical_flow_downsample = True
    device = "cuda" if torch.cuda.is_available() else "cpu"

    solver = Solver(
        init_conf_threshold=args.conf_threshold,
        lc_thres=args.lc_thres,
        vis_voxel_size=args.vis_voxel_size,
    )

    # Setup Open-Set models if requested
    clip_model, clip_preprocess, clip_tokenizer, processor = None, None, None, None
    if args.run_os:
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        import core.vision_encoder.pe as pe
        import core.vision_encoder.transforms as transforms
        
        sam3_model = build_sam3_image_model()
        processor = Sam3Processor(sam3_model, confidence_threshold=0.50)
        clip_model = pe.CLIP.from_config("PE-Core-L14-336", pretrained=True).cuda()
        clip_tokenizer = transforms.get_text_tokenizer(clip_model.context_length)
        clip_preprocess = transforms.get_image_transform(clip_model.image_size)

    # Load Model
    model = VGGT()
    ckpt_path = "/home/larsosterberg/msl/StreamVGGT/ckpt/checkpoints.pth"
    if os.path.exists(ckpt_path):
        print(f"Loading local checkpoint: {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))

    model.eval()
    model = model.to(torch.bfloat16).to(device)

    # Image loading and timestamp capture
    image_names = sorted(glob.glob(os.path.join(args.image_folder, "*.png")))
    image_names = utils.sort_images_by_number(image_names)
    
    timestamps_dict = {}
    for name in image_names:
        base = os.path.basename(name).split('.')
        # Handles "seconds.microseconds.png"
        timestamps_dict[name] = float(f"{base[0]}.{base[1]}")

    print(f"Processing {len(image_names)} images...")

    image_names_subset = []
    image_count = 0
    total_time_start = time.time()
    
    for image_name in tqdm(image_names):
        if use_optical_flow_downsample:
            img = cv2.imread(image_name)
            if solver.flow_tracker.compute_disparity(img, args.min_disparity, False):
                image_names_subset.append(image_name)
                image_count += 1
        else:
            image_names_subset.append(image_name)

        # Process Submap
        if len(image_names_subset) == args.submap_size + args.overlapping_window_size or image_name == image_names[-1]:
            predictions = solver.run_predictions(image_names_subset, model, args.max_loops, clip_model, clip_preprocess)
            solver.add_points(predictions)
            solver.graph.optimize()
            image_names_subset = image_names_subset[-args.overlapping_window_size:]

    if args.log_results:
        from scipy.spatial.transform import Rotation as R
        print(f"Logging trajectory and unique points to {args.log_path}...")
        
        VOXEL_SIZE = 0.05
        occupied_voxels = set()
        submap_ids = sorted(solver.map.submaps.keys())
        
        def extract_ts(data):
            # If the submap already gave us a number, just return it
            if isinstance(data, (float, int)):
                return float(data)
            
            # If it's a string/path, parse the filename
            try:
                fn = os.path.basename(str(data)).rsplit('.', 1)[0]
                return float(fn)
            except (ValueError, TypeError):
                return 0.0

        with open(args.log_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "type", "x", "y", "z", "qx", "qy", "qz", "qw"])
            
            for sid in submap_ids:
                submap = solver.map.get_submap(sid)
                world_poses = submap.get_all_poses_world(solver.graph)
                
                # Try all possible path/id sources
                frame_source = []
                if hasattr(submap, 'get_frame_ids'):
                    frame_source = submap.get_frame_ids()
                elif hasattr(submap, 'img_names'):
                    frame_source = submap.img_names
                
                # 1. Log Poses (Type P)
                for i, item in enumerate(frame_source):
                    ts_val = extract_ts(item)
                    T = world_poses[i]
                    t = T[:3, 3]
                    q = R.from_matrix(T[:3, :3]).as_quat() 
                    
                    # Apply the 3.64 scale here if you want them to match your other file
                    # t = t * 3.64 
                    
                    writer.writerow([f"{ts_val:.9f}", "P", t[0], t[1], t[2], q[0], q[1], q[2], q[3]])

                # 2. Log Points (Type M)
                world_pts = submap.get_points_in_world_frame(solver.graph)
                submap_ts = extract_ts(frame_source[0]) if len(frame_source) > 0 else 0.0

                if world_pts is not None and len(world_pts) > 0:
                    for pt in world_pts:
                        voxel_coords = tuple((pt / VOXEL_SIZE).astype(int))
                        if voxel_coords not in occupied_voxels:
                            occupied_voxels.add(voxel_coords)
                            # t_pt = pt * 3.64 # Optional scaling
                            writer.writerow([f"{submap_ts:.9f}", "M", pt[0], pt[1], pt[2], 0, 0, 0, 0])

if __name__ == "__main__":
    main()