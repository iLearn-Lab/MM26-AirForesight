import json
import os
import sys
import numpy as np
import torch
import open3d as o3d
from tqdm import tqdm
import multiprocessing as mp
from PIL import Image

sys.path.insert(0, './tools_generate_map')
from tools.topdown_map_utils import (
    global_class_name_to_id, 
    semantic_color_dict_global, 
)
from generate_pointcloud_4views import GlobalHeightCache, XY_QUANTIZE_DECIMALS

debug = False

DATA_NAME='train_dataset_collect_waypoint'

# Build the ID-to-semantic-name mapping.
id_to_semantic_name = {idx: name for name, idx in global_class_name_to_id.items()}

# Load category colors and names.
with open("./tools_generate_map/tools/semantic_category_color_map.json", "r", encoding="utf-8") as f:
    category_color_mapping = json.load(f)

# Assign alphabetical IDs from 1; 0 is background.
all_categories = sorted(list(category_color_mapping.keys()))
category_to_id = {cat: idx + 1 for idx, cat in enumerate(all_categories)}

print(f"{len(all_categories)} categories")
print("\nCategory IDs:")
print("0: Background")
for cat, cat_id in category_to_id.items():
    print(f"{cat_id}: {cat}")


def read_pointcloud_from_ply(ply_path):
    if not os.path.exists(ply_path):
        print(f"[WARN] Point cloud file not found: {ply_path}")
        return np.empty((0, 4), dtype=np.float32)
    
    pcd = o3d.io.read_point_cloud(ply_path)
    points = np.asarray(pcd.points)  # (N, 3)
    
    if len(points) == 1 and np.allclose(points[0], [0, 0, 0]):
        return np.empty((0, 4), dtype=np.float32)
    
    # Recover category IDs from colors.
    colors = np.asarray(pcd.colors)  # (N, 3) RGB in [0, 1]
    
    if not hasattr(read_pointcloud_from_ply, '_color_to_id_cache'):
        color_to_id = {}
        for category, color_info in category_color_mapping.items():
            rgb = color_info['rgb']  # Category color.
            if isinstance(rgb, (list, tuple)):
                rgb_rounded = tuple(np.round(rgb, 2))
            else:
                rgb_rounded = tuple(np.round(list(rgb), 2))
            
            # Get the category ID.
            category_id = category_to_id.get(category, -1)
            if category_id != -1:  # Add valid categories only.
                color_to_id[rgb_rounded] = category_id
        
        read_pointcloud_from_ply._color_to_id_cache = color_to_id
        print(f"[Info] Cached colors for {len(color_to_id)} categories")
    
    color_to_id = read_pointcloud_from_ply._color_to_id_cache
    
    class_ids = np.full(len(points), -1, dtype=np.int32)
    
    colors_rounded = np.round(colors, 2)
    for i in range(len(colors_rounded)):
        color_key = tuple(colors_rounded[i])
        if color_key not in color_to_id:
            continue
        class_ids[i] = color_to_id[color_key]
    
    valid_mask = class_ids >= 0
    points_valid = points[valid_mask]
    class_ids_valid = class_ids[valid_mask]
    
    pointcloud = np.column_stack([points_valid, class_ids_valid])
    return pointcloud.astype(np.float32)


def map_class_to_category(class_id):
    if class_id < 0:
        return None
    
    # Find the category name by ID.
    for category, cat_id in category_to_id.items():
        if cat_id == class_id:
            return category
    
    return None  # Unknown category ID.


def transform_to_local_coordinates(points, drone_pos, drone_orientation):
    if points.size == 0:
        return points
    
    world_coords = points[:, :3]  # (N, 3)
    class_ids = points[:, 3]      # (N,)
    
  
    translated_coords = world_coords - drone_pos
    
    traj_dir_2d = np.array(drone_orientation[:2], dtype=np.float32)
    norm = np.linalg.norm(traj_dir_2d)
    if norm < 1e-6:
        traj_dir_2d = np.array([1.0, 0.0], dtype=np.float32)
    else:
        traj_dir_2d = traj_dir_2d / norm
    
    forward = traj_dir_2d  # shape (2,)
    right = np.array([-forward[1], forward[0]], dtype=np.float32)  # 90° counterclockwise.
    
    horiz = translated_coords[:, :2]          # (N, 2)
    z_local = translated_coords[:, 2]         # (N,)

    x_local = horiz @ forward   # (N,)
    y_local = horiz @ right     # (N,)
    
    local_coords = np.stack([x_local, y_local, z_local], axis=1)
    
    transformed_points = np.column_stack([local_coords, class_ids])
    
    return transformed_points


def save_semantic_mask(
    points,
    mask_output_path,
    drone_position,
    drone_orientation,
    traj_direction_2d,
    map_size=224,
    map_range=200,
):
    semantic_mask = np.full((map_size, map_size, 1), 0, dtype=np.int16)
    local_points = transform_to_local_coordinates(points, drone_position, np.array([traj_direction_2d[0], traj_direction_2d[1], 0.0, 1.0], dtype=np.float32))
    
    if debug:
        import open3d as o3d
        if local_points.size > 0:
            xyz = local_points[:, :3]
            cls = local_points[:, 3].astype(int)
            
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz)
            
            if len(cls) > 0:
                color_values = np.ones((len(cls), 3), dtype=np.float32)
                
                for i, class_id in enumerate(cls):
                    category_name = map_class_to_category(class_id)
                    if category_name and category_name in category_color_mapping:
                        color = category_color_mapping[category_name]["rgb"]
                        color_values[i] = color
                
                pcd.colors = o3d.utility.Vector3dVector(color_values)
            
            local_pcd_path = mask_output_path.replace('.npy', '_local_pointcloud.ply')
            o3d.io.write_point_cloud(local_pcd_path, pcd)
            print(f"[debug] Saved local pointcloud to {local_pcd_path}")
    
    half_range = map_range / 2.0
    x_min = -half_range
    x_max = half_range
    y_min = -half_range
    y_max = half_range
    
    if local_points.size > 0 and len(local_points) > 0:
        x = local_points[:, 0]  
        y = local_points[:, 1]  
        z = local_points[:, 2]
        class_ids = local_points[:, 3].astype(int)
        
        valid_mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        x = x[valid_mask]
        y = y[valid_mask]
        z = z[valid_mask]
        class_ids = class_ids[valid_mask]
        
        # Keep points within half the map range.
        range_mask = (
            (x >= x_min) & (x <= x_max) &
            (y >= y_min) & (y <= y_max)
        )
        
        x = x[range_mask]
        y = y[range_mask]
        z = z[range_mask]
        class_ids = class_ids[range_mask]
        
        valid_class_mask = class_ids > 0
        
        # Keep labeled points only.
        if np.any(valid_class_mask):
            x_valid = x[valid_class_mask]
            y_valid = y[valid_class_mask]
            class_ids_valid = class_ids[valid_class_mask]
            
            pixel_y_vec = ((y_max - x_valid) / map_range * map_size).astype(int)  
            pixel_x_vec = ((y_valid - x_min) / map_range * map_size).astype(int) 
            
            coord_valid_mask = (
                (pixel_x_vec >= 0) & (pixel_x_vec < map_size) &
                (pixel_y_vec >= 0) & (pixel_y_vec < map_size)
            )
            
            pixel_x_final = pixel_x_vec[coord_valid_mask]
            pixel_y_final = pixel_y_vec[coord_valid_mask]
            class_ids_final = class_ids_valid[coord_valid_mask]
            
            semantic_mask[pixel_y_final, pixel_x_final, 0] = class_ids_final.astype(np.uint8)
    
    
    from scipy import ndimage  # Import here since it's used for morphological operations
    structure = np.array([[1, 1, 1],
                         [1, 1, 1],
                         [1, 1, 1]])
    
    original_mask = semantic_mask[:, :, 0].copy()
    dilated_mask = ndimage.binary_dilation(original_mask > 0, structure=structure)
    
    expanded_region = dilated_mask & (~ (original_mask > 0))
    
    if np.any(expanded_region):
        from scipy.ndimage import binary_dilation
        
        final_expansion = np.zeros_like(original_mask)
        
        for cat_id in np.unique(original_mask[original_mask > 0]):
            cat_mask = (original_mask == cat_id)
            dilated_cat = binary_dilation(cat_mask, structure=structure)
            cat_expansion = dilated_cat & (~ (original_mask > 0)) & expanded_region
            final_expansion[cat_expansion] = cat_id
        
        expansion_pixels = final_expansion != 0
        if np.any(expansion_pixels):
            semantic_mask[expansion_pixels, 0] = final_expansion[expansion_pixels]

    np.save(mask_output_path, semantic_mask)
    print(f"[semantic mask] Saved mask (center: {drone_position[0]:.1f}, {drone_position[1]:.1f}) -> {mask_output_path}")

    # if debug:
    # White represents background class 0.
    vis_image = np.ones((map_size, map_size, 3), dtype=np.uint8) * 255
    
    max_cat_id = max(category_to_id.values()) if category_to_id else 0
    color_lookup = np.zeros((max_cat_id + 1, 3), dtype=np.uint8)
    
    for cat_name, cat_id in category_to_id.items():
        if cat_id <= max_cat_id:
            color_lookup[cat_id] = category_color_mapping[cat_name]["rgb_255"]
    
    expanded_mask_nonzero = semantic_mask[:, :, 0] > 0
    if np.any(expanded_mask_nonzero):
        expanded_category_ids = semantic_mask[expanded_mask_nonzero, 0].astype(int)
        vis_image[expanded_mask_nonzero] = color_lookup[expanded_category_ids]

    vis_output_path = mask_output_path.replace('.npy', '_vis.png')
    Image.fromarray(vis_image).save(vis_output_path)
    print(f"[visualization] Saved mask visualization -> {vis_output_path}")


def save_future_trajectory_combined(
    drone_position,
    future_positions,
    traj_direction_2d,
    trajectory_output_path=None,  # Optional: path for visualization image
    trajectory_mask_output_path=None,  # Optional: path for mask file
    map_size=224,
    map_range=200,
):
    
    if future_positions is None or len(future_positions) == 0:
        # Save blank outputs when no future positions exist.
        if trajectory_output_path and debug:
            vis_image = np.ones((map_size, map_size, 3), dtype=np.uint8) * 255
            Image.fromarray(vis_image).save(trajectory_output_path)
            print(f"[trajectory] No future positions, saved blank trajectory image -> {trajectory_output_path}")
        
        if trajectory_mask_output_path:
            trajectory_mask = np.zeros((map_size, map_size, 1), dtype=np.int16)
            np.save(trajectory_mask_output_path, trajectory_mask)
            print(f"[trajectory mask] No future positions, saved blank trajectory mask -> {trajectory_mask_output_path}")
        
        return
    
    half_range = map_range / 2.0
    
    local_future_positions = transform_to_local_coordinates(
        np.column_stack([future_positions, np.zeros((len(future_positions), 2))]),
        drone_position,
        np.array([traj_direction_2d[0], traj_direction_2d[1], 0.0, 1.0], dtype=np.float32)
    )[:, :2]  # Keep XY coordinates only.
    
    local_x = local_future_positions[:, 0] 
    local_y = local_future_positions[:, 1]  
    
    # Convert to pixel coordinates using the same logic as before
    pixel_y = ((half_range - local_x) / map_range * map_size)  
    pixel_x = ((local_y + half_range) / map_range * map_size)  
    
    valid_mask = (pixel_x >= 0) & (pixel_x < map_size) & (pixel_y >= 0) & (pixel_y < map_size)
    pixel_x = pixel_x[valid_mask]
    pixel_y = pixel_y[valid_mask]
    
    trajectory_mask = np.zeros((map_size, map_size, 1), dtype=np.int16)
    
    if len(pixel_x) > 0:
        from scipy.ndimage import binary_dilation
        trajectory_binary_mask = np.zeros((map_size, map_size), dtype=bool)
        
        pixel_x_int = np.clip(pixel_x.astype(int), 0, map_size - 1)
        pixel_y_int = np.clip(pixel_y.astype(int), 0, map_size - 1)
        trajectory_binary_mask[pixel_y_int, pixel_x_int] = True
        
        if len(pixel_x) > 1:
            x_coords = pixel_x.astype(int)
            y_coords = pixel_y.astype(int)
            
            start_indices = np.arange(len(x_coords) - 1)
            end_indices = start_indices + 1
            
            x0_vals = x_coords[start_indices]
            y0_vals = y_coords[start_indices]
            x1_vals = x_coords[end_indices]
            y1_vals = y_coords[end_indices]
            
            segment_lengths = np.maximum(np.abs(x1_vals - x0_vals), np.abs(y1_vals - y0_vals)) + 1
            
            all_line_coords = []
            
            for idx in range(len(x0_vals)):
                x0, y0 = x0_vals[idx], y0_vals[idx]
                x1, y1 = x1_vals[idx], y1_vals[idx]
                
                num_points = segment_lengths[idx]
                if num_points > 1:
                    line_x = np.linspace(x0, x1, num_points, dtype=int)
                    line_y = np.linspace(y0, y1, num_points, dtype=int)
                    
                    line_x = np.clip(line_x, 0, map_size - 1)
                    line_y = np.clip(line_y, 0, map_size - 1)
                    
                    all_line_coords.append(np.column_stack([line_y, line_x]))
            
            if all_line_coords:
                all_coords = np.vstack(all_line_coords)
                trajectory_binary_mask[all_coords[:, 0], all_coords[:, 1]] = True
        
        line_width = 3  
        if np.any(trajectory_binary_mask):
            structure = np.ones((line_width, line_width), dtype=bool)
            dilated_trajectory = binary_dilation(trajectory_binary_mask, structure=structure)
            
            trajectory_mask[dilated_trajectory, 0] = 1
        
        # if debug:
        vis_image = np.ones((map_size, map_size, 3), dtype=np.uint8) * 255
        
        trajectory_mask_nonzero = trajectory_mask[:, :, 0] == 1
        if np.any(trajectory_mask_nonzero):
            # Draw the trajectory in red.
            trajectory_color = [255, 0, 0]
            vis_image[trajectory_mask_nonzero] = trajectory_color
    
    if trajectory_mask_output_path:
        np.save(trajectory_mask_output_path, trajectory_mask)
        print(f"[trajectory mask] Saved future trajectory mask (center: {drone_position[0]:.1f}, {drone_position[1]:.1f}) -> {trajectory_mask_output_path}")
    
    if trajectory_output_path:
        Image.fromarray(vis_image).save(trajectory_output_path)
        print(f"[trajectory] Saved future trajectory visualization (center: {drone_position[0]:.1f}, {drone_position[1]:.1f}) -> {trajectory_output_path}")


def load_trajectory_info(traj_dir):
    # Read merged_data.json from train_dataset.
    merged_data_path = traj_dir.replace('train_dataset_collect_waypoint', 'train_dataset')
    merged_data_path = os.path.join(merged_data_path, 'merged_data.json')
    # import ipdb;ipdb.set_trace()
    if not os.path.exists(merged_data_path):
        return None
    
    with open(merged_data_path, 'r', encoding='utf-8') as f:
        merged_data = json.load(f)
        trajs = []
        for traj in merged_data["trajectory_raw"]:
            position = traj['position']
            orientation = traj['orientation']
            trajs.append(position + orientation)
    
    return trajs


def process_trajectory(traj_dir, device):
    camera_views = ['frontcamera', 'rearcamera', 'leftcamera', 'rightcamera']
    
    output_dir = os.path.join(traj_dir, "topdown_map_4views_local_align_traj")
    os.makedirs(output_dir, exist_ok=True)
    
    trajs = load_trajectory_info(traj_dir)
    if trajs is None:
        print(f"[SKIP] {traj_dir}: merged_data.json not found")
        return
    
    all_ply_files = []
    for camera_view in camera_views:
        camera_pointcloud_dir = os.path.join(traj_dir, f"{camera_view}_semantic_pointcloud")
        if os.path.exists(camera_pointcloud_dir):
            ply_files = sorted([f for f in os.listdir(camera_pointcloud_dir) if f.endswith('.ply')])
            all_ply_files.append(ply_files)
        else:
            print(f"[WARN] {camera_pointcloud_dir} not found; skipping view")
            continue
    
    if len(all_ply_files) == 0:
        print(f"[SKIP] {traj_dir}: no point clouds found")
        return
    
    min_file_count = min(len(files) for files in all_ply_files) if all_ply_files else 0
    
    if min_file_count == 0:
        print(f"[SKIP] {traj_dir}: insufficient point-cloud files")
        return
    
    start_pos = np.array(trajs[0][:2], dtype=np.float32)
    end_pos = np.array(trajs[-1][:2], dtype=np.float32)
    traj_direction_2d = end_pos - start_pos
    norm_dir = np.linalg.norm(traj_direction_2d)
    if norm_dir < 1e-6:
        traj_direction_2d = np.array([1.0, 0.0], dtype=np.float32)
    else:
        traj_direction_2d = traj_direction_2d / norm_dir
    
    for idx in range(min_file_count):
        combined_points = []
        
        for i, camera_view in enumerate(camera_views):
            camera_pointcloud_dir = os.path.join(traj_dir, f"{camera_view}_semantic_pointcloud")
            ply_file = all_ply_files[i][idx]
            ply_path = os.path.join(camera_pointcloud_dir, ply_file)
            
            frame_points = read_pointcloud_from_ply(ply_path)
            if frame_points.size > 0 and len(frame_points) > 0:
                combined_points.append(frame_points)
        
        if combined_points:
            points_for_map = np.vstack(combined_points)
        else:
            points_for_map = np.empty((0, 4), dtype=np.float32)
        
        global_xy_height_map = GlobalHeightCache(
            precision=XY_QUANTIZE_DECIMALS,
            device=device,
        )
        global_xy_height_map.update(points_for_map)
        points_for_map = global_xy_height_map.to_array()
        
        drone_pose = trajs[idx]  # [x, y, z, qx, qy, qz, qw]
        drone_position = np.array(drone_pose[:3], dtype=np.float32)
        drone_orientation = np.array(drone_pose[3:], dtype=np.float32)
        
        reference_ply_file = all_ply_files[0][idx]  # Use front camera as reference
        mask_name = reference_ply_file.replace('.ply', '_mask.npy')
        mask_output_path = os.path.join(output_dir, mask_name)
        
        save_semantic_mask(
            points_for_map,
            mask_output_path,
            drone_position=drone_position,
            drone_orientation=drone_orientation,
            traj_direction_2d=traj_direction_2d,
            map_size=224,        # 224x224 pixels.
            map_range=200.0,     # 200m x 200m coverage.
        )
        
        current_pos = np.array(trajs[idx][:2], dtype=np.float32)
        
        future_steps = 10
        end_idx = min(idx + 1 + future_steps, len(trajs))
        if end_idx > idx + 1:
            future_positions = np.array([trajs[i][:2] for i in range(idx + 1, end_idx)], dtype=np.float32)
        else:
            future_positions = np.empty((0, 2), dtype=np.float32)
        
        trajectory_image_path = mask_output_path.replace('.npy', '_trajectory.png')
        trajectory_mask_path = mask_output_path.replace('.npy', '_trajectory_mask.npy')
        
        save_future_trajectory_combined(
            drone_position=drone_position,
            future_positions=future_positions,
            traj_direction_2d=traj_direction_2d,
            trajectory_output_path=trajectory_image_path,
            trajectory_mask_output_path=trajectory_mask_path,
            map_size=224,        # 224x224 pixels.
            map_range=200.0,     # 200m x 200m coverage.
        )


def process_trajectory_batch(trajectory_paths, gpu_id):
    gpu_id = int(gpu_id)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"
    
    for traj_dir in tqdm(trajectory_paths, desc="Processing trajectories in batch"):
        try:
            process_trajectory(traj_dir, device)
        except Exception as e:
            with open("./topdown_4views_local_error.log", "a") as f:
                f.write(f"{traj_dir}\n")
                f.write(f"{e}\n")
            print(f"\n[ERROR] {traj_dir}: {e}")
            import traceback
            traceback.print_exc()


def main():
    root_dir = f"./data/{DATA_NAME}"
    train_json_path = './data/uav_dataset/trainset.json'
    
    with open(train_json_path, "r") as f:
        list_data_dict = json.load(f)
    
    trajectory_dirs = set()
    for item in list_data_dict:
        if debug:
            traj_name = 'NYCEnvironmentMegapa/8f52a878-1f16-44bc-9881-c462380289cd'
            trajectory_dirs.add(os.path.join(root_dir,traj_name))
            break
        
        traj_name = item['json'].replace("merged_data.json", "").strip('/')
        traj_dir = os.path.join(root_dir, traj_name)
        
        output_dir = os.path.join(traj_dir, "topdown_map_4views_local_align_traj")
        pointcloud_dir = os.path.join(traj_dir, "frontcamera_semantic_pointcloud")
        if os.path.exists(output_dir):
            mask_files = [f for f in os.listdir(output_dir) if f.endswith('trajectory_mask.npy')]
            if len(mask_files) == len(os.listdir(pointcloud_dir)):
                continue  
        
        trajectory_dirs.add(traj_dir)
    
    trajectory_dirs = list(trajectory_dirs)
    print(f"\n{len(trajectory_dirs)} trajectories to process")
    
    if debug:
        gpu_id = 0  
        device = f"cuda:{gpu_id}"
        success_count = 0
        for traj_dir in tqdm(trajectory_dirs, desc="Processing trajectories"):
            try:
                process_trajectory(traj_dir, device)
                success_count += 1
            except Exception as e:
                print(f"\n[ERROR] {traj_dir}: {e}")
                import traceback
                traceback.print_exc()
        print(f"Processed {success_count}/{len(trajectory_dirs)} trajectories")
    else:
        gpu_ids = [ 0,1,2,3,4, 5, 6, 7]
        processes_per_gpu = 15
        num_processes = len(gpu_ids) * processes_per_gpu
        print(f"Using {num_processes} processes on GPUs {gpu_ids}")
        
        batch_size = (len(trajectory_dirs) + num_processes - 1) // num_processes
        batches = [trajectory_dirs[i:i + batch_size] for i in range(0, len(trajectory_dirs), batch_size)]
        
        tasks = []
        for i, batch in enumerate(batches):
            gpu_id = gpu_ids[i % len(gpu_ids)]
            tasks.append((batch, gpu_id))
        
        with mp.Pool(processes=num_processes) as pool:
            results = list(tqdm(pool.starmap(process_trajectory_batch, tasks), total=len(tasks)))


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
