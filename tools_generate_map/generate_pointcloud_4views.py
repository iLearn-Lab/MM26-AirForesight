import json
import os
import signal
import sys
import tqdm
import multiprocessing as mp
import torch
import numpy as np
from tools.semantic_map_utils import SemanticSegmentationPipeline
from tools.topdown_map_utils import *
import cv2
import open3d as o3d
from scipy.spatial.transform import Rotation as R
debug = False
DATASET_NAME = 'train_dataset_collect_waypoint'

pool_instance = None

XY_QUANTIZE_DECIMALS = 0
MAX_POINTCLOUD_SIZE=5000000


def signal_handler(signum, frame):
    global pool_instance
    print(f"\nReceived signal {signum}; shutting down...")
    
    if pool_instance is not None:
        try:
            pool_instance.terminate()
            pool_instance.join()
            print("All processes stopped")
        except Exception as e:
            print(f"Failed to stop process pool: {e}")
    
    print("Shutdown complete")
    sys.exit(0)

CAMERA_CONFIGS = {
    'frontcamera': {'X': 1, 'Y': 0, 'Z': 0, 'Pitch': 0, 'Roll': 0, 'Yaw': 0},
    'rearcamera': {'X': -1, 'Y': 0, 'Z': 0, 'Pitch': 0, 'Roll': 0, 'Yaw': 180},
    'leftcamera': {'X': 0, 'Y': -1, 'Z': 0, 'Pitch': 0, 'Roll': 0, 'Yaw': -90},
    'rightcamera': {'X': 0, 'Y': 1, 'Z': 0, 'Pitch': 0, 'Roll': 0, 'Yaw': 90},
    # 'downcamera': {'X': 0, 'Y': 0, 'Z': 0, 'Pitch': -90, 'Roll': 0, 'Yaw': 0},
}

# ID-to-semantic-name mapping.
id_to_semantic_name = {idx: name for name, idx in global_class_name_to_id.items()}

# Load semantic-to-category mappings.
semantic_category_list_path = "./tools_generate_map/tools/semantic_label_category_map.json"
if os.path.exists(semantic_category_list_path):
    with open(semantic_category_list_path, "r", encoding="utf-8") as f:
        semantic_to_category = json.load(f)
else:
    print(f"[WARN] semantic_label_category_map.json not found at {semantic_category_list_path}, using empty mapping")
    semantic_to_category = {}

# Load category colors and names.
category_color_mapping_path = "./tools_generate_map/tools/semantic_category_color_map.json"
if os.path.exists(category_color_mapping_path):
    with open(category_color_mapping_path, "r", encoding="utf-8") as f:
        category_color_mapping = json.load(f)
    # Assign alphabetical IDs from 1; 0 is background.
    all_categories = sorted(list(category_color_mapping.keys()))
    category_to_id = {cat: idx + 1 for idx, cat in enumerate(all_categories)}
    print(f"[Info] Loaded {len(all_categories)} categories")
else:
    print(f"[WARN] semantic_category_color_map.json not found at {category_color_mapping_path}, using original class IDs")
    category_to_id = {}
    all_categories = []


def map_class_to_category_id(class_id):
    """
    Map a semantic class ID to a category ID.
    
    Args:
        class_id: Semantic class ID from global_class_name_to_id.
    
    Returns:
        Category ID from 1; 0 means background or unmapped.
    """
    if class_id < 0 or class_id not in id_to_semantic_name:
        return 0  # Invalid class.
    
    semantic_name = id_to_semantic_name[class_id]
    category = semantic_to_category.get(semantic_name, "")
    
    if not category or category not in category_to_id:
        return 0  # Unmapped class.
    
    return category_to_id[category]

class GlobalHeightCache:
    def __init__(self, precision=XY_QUANTIZE_DECIMALS, device=None):
        self.precision = precision
        self.factor = float(10 ** precision)
        self.device = torch.device(device) if device is not None else None
        base_device = self.device if self.device is not None else torch.device("cpu")
        self.xy_keys = torch.empty((0, 2), dtype=torch.long, device=base_device)
        self.z = torch.empty((0,), dtype=torch.float32, device=base_device)
        self.cls = torch.empty((0,), dtype=torch.long, device=base_device)

    def _move_buffers_to(self, target_device):
        if target_device == self.device:
            return
        self.xy_keys = self.xy_keys.to(target_device, non_blocking=True)
        self.z = self.z.to(target_device, non_blocking=True)
        self.cls = self.cls.to(target_device, non_blocking=True)
        self.device = target_device

    def update(self, semantic_points):
        if semantic_points is None:
            return

        if isinstance(semantic_points, torch.Tensor):
            pts = semantic_points.to(dtype=torch.float32)
            target_device = pts.device
        else:
            pts = torch.as_tensor(
                semantic_points,
                dtype=torch.float32,
            )
            target_device = self.device if self.device is not None else pts.device

        if pts.numel() == 0:
            return

        if self.device is None:
            self._move_buffers_to(target_device)
        pts = pts.to(self.device, non_blocking=True)

        xy_scaled = torch.round(pts[:, :2] * self.factor).to(dtype=torch.long)
        z_vals = pts[:, 2]
        cls_vals = pts[:, 3].to(dtype=torch.long)

        if self.xy_keys.numel() == 0:
            combined_xy = xy_scaled
            combined_z = z_vals
            combined_cls = cls_vals
        else:
            combined_xy = torch.cat((self.xy_keys, xy_scaled), dim=0)
            combined_z = torch.cat((self.z, z_vals), dim=0)
            combined_cls = torch.cat((self.cls, cls_vals), dim=0)

        unique_xy, inverse_indices = torch.unique(combined_xy, dim=0, return_inverse=True)
        num_unique = unique_xy.shape[0]

        if num_unique == 0:
            self.xy_keys = torch.empty((0, 2), dtype=torch.long, device=self.device)
            self.z = torch.empty((0,), dtype=torch.float32, device=self.device)
            self.cls = torch.empty((0,), dtype=torch.long, device=self.device)
            return

        best_z = torch.full(
            (num_unique,),
            float("inf"),
            dtype=torch.float32,
            device=self.device,
        )
        best_z = best_z.scatter_reduce(
            0,
            inverse_indices,
            combined_z,
            reduce="amin",
            include_self=True,
        )

        all_idx = torch.arange(combined_z.shape[0], device=self.device, dtype=torch.long)
        cand = torch.where(
            combined_z == best_z[inverse_indices],
            all_idx,
            torch.full_like(all_idx, -1, dtype=torch.long),
        )
        best_idx = torch.full((num_unique,), -1, dtype=torch.long, device=self.device)
        best_idx = best_idx.scatter_reduce(
            0,
            inverse_indices,
            cand,
            reduce="amax",
            include_self=True,
        )

        valid = best_idx >= 0
        if not torch.all(valid):
            unique_xy = unique_xy[valid]
            best_z = best_z[valid]
            best_idx = best_idx[valid]

        self.xy_keys = unique_xy
        self.z = best_z
        self.cls = combined_cls[best_idx]
        
        # Sample point clouds that exceed the size limit.
        if MAX_POINTCLOUD_SIZE > 0 and self.xy_keys.shape[0] > MAX_POINTCLOUD_SIZE:
            print(f"[WARN] Point cloud size ({self.xy_keys.shape[0]}) exceeds limit ({MAX_POINTCLOUD_SIZE}), sampling...")
            indices = torch.randperm(self.xy_keys.shape[0], device=self.device)[:MAX_POINTCLOUD_SIZE]
            self.xy_keys = self.xy_keys[indices]
            self.z = self.z[indices]
            self.cls = self.cls[indices]
            del indices
        
        # Release temporary tensors.
        del combined_xy, combined_z, combined_cls, unique_xy, inverse_indices
        del best_z, all_idx, cand, best_idx, valid
        del xy_scaled, z_vals, cls_vals, pts

    def to_array(self):
        if self.xy_keys.shape[0] == 0:
            return np.empty((0, 4), dtype=np.float32)

        xy = self.xy_keys.to(torch.float32) / self.factor
        z = self.z.unsqueeze(-1)
        cls = self.cls.to(torch.float32).unsqueeze(-1)
        arr = torch.cat((xy, z, cls), dim=1).detach().cpu().numpy().astype(np.float32)
        return arr


def euler_to_quaternion(pitch, roll, yaw, degrees=True):
    """
    Args:
        pitch, roll, yaw: Euler angles.
        degrees: Whether angles are in degrees.
    
    Returns:
        quaternion: [x, y, z, w]
    """
    if degrees:
        pitch = np.deg2rad(pitch)
        roll = np.deg2rad(roll)
        yaw = np.deg2rad(yaw)
    
    rotation = R.from_euler('xyz', [pitch, roll, yaw], degrees=False)
    quat = rotation.as_quat()  # [x, y, z, w]
    return quat


def compute_camera_pose(drone_pose, camera_name, device="cuda"):
    if camera_name not in CAMERA_CONFIGS:
        raise ValueError(f"Unknown camera name: {camera_name}")
    
    config = CAMERA_CONFIGS[camera_name]
    
    if isinstance(drone_pose, torch.Tensor):
        drone_pose_tensor = drone_pose.to(device).float()
    else:
        drone_pose_tensor = torch.tensor(drone_pose, dtype=torch.float32, device=device)
    
    # The front camera uses the drone pose directly.
    if camera_name == 'frontcamera':
        return drone_pose_tensor
    
    drone_pose_np = drone_pose_tensor.detach().cpu().numpy()
    drone_pos = drone_pose_np[:3]
    drone_quat_xyzw = drone_pose_np[3:7]  # [qx, qy, qz, qw]
    
    drone_rot = R.from_quat(drone_quat_xyzw)  # SciPy uses XYZW order.
    
    cam_rel_pos = np.array([config['X'], config['Y'], config['Z']], dtype=np.float32)
    
    # Transform the camera offset to world coordinates.
    cam_world_pos = drone_pos + drone_rot.apply(cam_rel_pos)
    
    pitch = config['Pitch']
    roll = config['Roll']
    yaw = config['Yaw']
    
    pitch_z_down = -pitch
    roll_z_down = -roll
    yaw_z_down = yaw
    
    cam_rel_rot = R.from_euler('xyz', [pitch_z_down, roll_z_down, yaw_z_down], degrees=True)
    cam_world_rot = drone_rot * cam_rel_rot
    cam_world_quat_xyzw = cam_world_rot.as_quat()  # [x, y, z, w]
    camera_pose = np.concatenate([cam_world_pos, cam_world_quat_xyzw])
    
    return torch.tensor(camera_pose, dtype=torch.float32, device=device)

def process_trajectory(trajectory_path, root_dir, semantic_seg_model, device):
    path_parts = trajectory_path.strip('/').split('/')
    map_name, traj_name = path_parts[-3], path_parts[-2]
    traj_dir = os.path.join(root_dir, map_name, traj_name)

    # --- Load semantic classes from instruction_info.json. ---
    instruction_path = os.path.join(traj_dir.replace(DATASET_NAME, 'train_dataset'), 'instruction_info.json')
    with open(instruction_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
        instruction_info = data['surroundings']

    # --- Load poses from merged_data.json. ---
    trajs = []
    merged_data_path = os.path.join(traj_dir.replace(DATASET_NAME, 'train_dataset'), 'merged_data.json')
    
    with open(merged_data_path, 'r', encoding='utf-8') as f:
        merged_data = json.load(f)
        for traj in merged_data["trajectory_raw"]:
            position = traj['position']
            orientation = traj['orientation']
            trajs.append(position + orientation)

    # Use front-camera filenames as the shared frame list.
    frontcamera_dir = os.path.join(traj_dir, "frontcamera")
    if not os.path.exists(frontcamera_dir):
        print(f"[WARN] Frontcamera directory not found: {frontcamera_dir}")
        return
    images = sorted(os.listdir(frontcamera_dir))

    camera_views = ['frontcamera', 'leftcamera', 'rightcamera', 'rearcamera']
    camera_intrinsics = calculate_camera_intrinsics(256, 256, 90)

    for img_idx, image_name in enumerate(images):
        drone_pose = torch.as_tensor(trajs[img_idx]).to(device)
        
        for camera_name in camera_views:
            camera_dir = os.path.join(traj_dir, camera_name)
            camera_depth_dir = os.path.join(traj_dir, f"{camera_name}_depth")
            
            if not os.path.exists(camera_dir) or not os.path.exists(camera_depth_dir):
                print(f"[WARN] Camera directory not found: {camera_dir} or {camera_depth_dir}, skipping...")
                continue
            
            image_path = os.path.join(camera_dir, image_name)
            if not os.path.exists(image_path):
                print(f"[WARN] Image not found: {image_path}, skipping...")
                continue
            
            image_np = cv2.imread(image_path)
            if image_np is None:
                print(f"[WARN] Failed to read image: {image_path}, skipping...")
                continue
            
            # --- Semantic segmentation. ---
            mask_list, name_list = semantic_seg_model.generate_semantic_map(
                image=image_np,
                captions=instruction_info,
                box_threshold=0.3,
                text_threshold=0.25
            )

            # --- Build and save the semantic mask. ---
            semantic_mask_dir = os.path.join(traj_dir, f"{camera_name}_semanticmask")
            os.makedirs(semantic_mask_dir, exist_ok=True)
            
            H, W = image_np.shape[:2]
            semantic_map = np.zeros((H, W, 3), dtype=np.uint8)
            semantic_mask = np.zeros((H, W), dtype=np.uint16)

            for mask, cname in zip(mask_list, name_list):
                if mask.shape != (H, W):
                    mask_resized = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
                else:
                    mask_resized = mask.astype(np.uint8)

                # Get the semantic class ID.
                global_id = global_class_name_to_id[cname]
                
                # Map it to a category ID.
                if category_to_id:
                    category_id = map_class_to_category_id(global_id)
                    if category_id <= 0:
                        # Skip unmapped classes.
                        continue
                    # Use the category color.
                    if category_id <= len(all_categories):
                        category_name = all_categories[category_id - 1]
                        if category_name in category_color_mapping:
                            rgb = category_color_mapping[category_name]["rgb"]
                            color_rgb = tuple(int(c * 255) for c in rgb)
                        else:
                            # Fall back to white.
                            color_rgb = (255, 255, 255)
                    # Store the category ID; 0 is background.
                    semantic_mask[mask_resized > 0] = category_id
                else:
                    continue

                semantic_map[mask_resized > 0] = color_rgb

            semantic_map_bgr = cv2.cvtColor(semantic_map, cv2.COLOR_RGB2BGR)
            # cv2.imwrite(semantic_map_path, semantic_map_bgr)
            semantic_mask_path = os.path.join(semantic_mask_dir, image_name.replace(".png", ".npy"))
            np.save(semantic_mask_path, semantic_mask)
            # print(f"[semantic map] saved semantic map to {semantic_map_path}")
            print(f"[semantic mask] saved semantic mask to {semantic_mask_path}")

            # --- Convert depth and semantics to a point cloud. ---
            depth_path = os.path.join(camera_depth_dir, image_name.replace('.png', '.npy'))
            if not os.path.exists(depth_path):
                print(f"[WARN] Depth file not found: {depth_path}, skipping...")
                continue
            
            # Convert radial depth to camera-plane depth.
            depth_center = torch.from_numpy(np.load(depth_path)).to(device)
            depth = convert_depth_from_camera_center_to_plane(
                depth_center, 
                camera_intrinsics, 
                device=device
            )

            if mask_list:
                masks = torch.stack(
                    [torch.as_tensor(m, device=device, dtype=torch.uint8) for m in mask_list]
                )
                class_ids = torch.tensor(
                    [global_class_name_to_id.get(n, 0) for n in name_list],
                    device=device, dtype=torch.long
                )
            else:
                masks = torch.empty((0, *depth.shape), device=device, dtype=torch.uint8)
                class_ids = torch.empty((0,), device=device, dtype=torch.long)
            
            camera_pose = compute_camera_pose(drone_pose, camera_name, device=device)
            
            points = batch_depth_semantic_to_pointcloud_gpu(
                depth, masks, camera_intrinsics, camera_pose, class_ids, device=device
            )

            if isinstance(points, torch.Tensor):
                points_np = points.detach().cpu().numpy()
            else:
                points_np = points
            
            xyz = points_np[:, :3]
            cls = points_np[:, 3].astype(int)
            
            # Remove unlabeled points.
            valid_mask = cls >= 0
            xyz = xyz[valid_mask]
            cls = cls[valid_mask]
            
            category_ids = np.array([map_class_to_category_id(cid) for cid in cls], dtype=np.int32)

            mapped_mask = category_ids > 0
            xyz = xyz[mapped_mask]
            cls = cls[mapped_mask]
            category_ids = category_ids[mapped_mask]
            
            pcd = o3d.geometry.PointCloud()
            
            # Add a black placeholder for an empty point cloud.
            if len(xyz) == 0:
                placeholder_xyz = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
                pcd.points = o3d.utility.Vector3dVector(placeholder_xyz)
                placeholder_colors = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
                pcd.colors = o3d.utility.Vector3dVector(placeholder_colors)
            else:
                pcd.points = o3d.utility.Vector3dVector(xyz)
                
                num_categories = len(all_categories)
                color_values = np.zeros((num_categories + 1, 3), dtype=np.float32)

                for cat_name, cat_id in category_to_id.items():
                    if cat_name in category_color_mapping:
                        color_values[cat_id] = category_color_mapping[cat_name]["rgb"]

                colors = color_values[category_ids]

                pcd.colors = o3d.utility.Vector3dVector(colors)

            pointcloud_dir = os.path.join(traj_dir, f"{camera_name}_semantic_pointcloud")
            os.makedirs(pointcloud_dir, exist_ok=True)
            ply_path = os.path.join(pointcloud_dir, image_name.replace('.png', '.ply'))
            o3d.io.write_point_cloud(ply_path, pcd)
            print(f"[{camera_name} pointcloud] saved pointcloud to {ply_path}")


def process_trajectory_batch(trajectory_paths, root_dir, gpu_id):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"

    semantic_seg_model = SemanticSegmentationPipeline(device=device)

    for trajectory_path in tqdm.tqdm(trajectory_paths, desc="Processing trajectories"):
        try:
            process_trajectory(trajectory_path, root_dir, semantic_seg_model, device)
        except Exception as e:
            with open("./batch_error.log", "a") as f:
                f.write(trajectory_path)
                f.write(f"{e}\n")

def main():
    signal.signal(signal.SIGINT, signal_handler)  
    signal.signal(signal.SIGTERM, signal_handler)  

    root_dir = "./data/{}".format(DATASET_NAME)
    train_json_path = './data/uav_dataset/trainset.json'

    with open(train_json_path, "r") as f:
        list_data_dict = json.load(f)

    trajectory_paths = set()
    for item in list_data_dict:
        if debug:
            traj_name = 'NYCEnvironmentMegapa/8f52a878-1f16-44bc-9881-c462380289cd/merged_data.json'
            trajectory_paths.add(os.path.join(root_dir,traj_name))
            break

        traj_name = item['json'].replace("merged_data.json", "")
        traj_pth = os.path.join(root_dir, item['json'])
        image_pth = os.path.join(root_dir, traj_name, 'frontcamera')
        
        if not os.path.exists(image_pth):
            continue
            
        images = sorted(os.listdir(image_pth))
        
        # camera_views = ['frontcamera', 'leftcamera', 'rightcamera', 'rearcamera']
        camera_views = ['rearcamera']
        need_process = False
        
        for img in images:
            for camera_name in camera_views:
                pointcloud_dir = os.path.join(root_dir, traj_name, f"{camera_name}_semantic_pointcloud")
                ply_path = os.path.join(pointcloud_dir, img.replace('.png', '.ply'))
                if not os.path.exists(ply_path):
                    need_process = True
                    break
            if need_process:
                break
        
        if need_process:
            trajectory_paths.add(traj_pth)

    trajectory_paths = list(trajectory_paths)

    print(f"{len(trajectory_paths)} trajectories to process")

    if debug:
        gpu_id = 0  
        success_count = 0
        device = f"cuda:{gpu_id}"

        semantic_seg_model = SemanticSegmentationPipeline(device=device)
        
        for trajectory_path in tqdm.tqdm(trajectory_paths, desc="Processing trajectories"):
            result = process_trajectory(trajectory_path, root_dir, semantic_seg_model, device)
            if result is not None:
                success_count += 1

        print(f"Processed {success_count}/{len(trajectory_paths)} trajectories")
    else:
        gpu_ids = [0,1,2,3,4, 5, 6, 7]
        processes_per_gpu = 12
        num_processes = len(gpu_ids) * processes_per_gpu
        print(f"Using {num_processes} processes on GPUs {gpu_ids}")

        batch_size = (len(trajectory_paths) + num_processes - 1) // num_processes
        batches = [trajectory_paths[i:i + batch_size] for i in range(0, len(trajectory_paths), batch_size)]

        tasks = []
        for i, batch in enumerate(batches):
            gpu_id = gpu_ids[i % len(gpu_ids)]
            tasks.append((batch, root_dir, gpu_id))

        global pool_instance
        try:
            with mp.Pool(processes=num_processes) as pool:
                pool_instance = pool  
                results = list(tqdm.tqdm(pool.starmap(process_trajectory_batch, tasks), total=len(tasks)))
            pool_instance = None  
        except KeyboardInterrupt:
            print("\nKeyboard interrupt; shutting down...")
            signal_handler(signal.SIGINT, None)


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
