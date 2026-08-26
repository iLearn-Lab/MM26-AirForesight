import json
import math
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation as R
from torchvision.transforms import functional as TF
from pathlib import Path
from matplotlib.lines import Line2D
import itertools
from collections import defaultdict
import os

with open("./tools_generate_map/tools/semantic_label_color_map.json", "r", encoding="utf-8") as f:
    data = json.load(f)
    semantic_color_dict_global = {}
    global_class_name_to_id = {}
    global_id_to_name = {}
    _color_values_list = []

    for idx, (semantic, info) in enumerate(data.items()):
        rgb_tuple = tuple(info["rgb"])
        semantic_color_dict_global[semantic] = rgb_tuple
        global_class_name_to_id[semantic] = idx
        
def convert_depth_from_camera_center_to_plane(depth_img, camera_intrinsics, device="cpu"):
    if isinstance(depth_img, np.ndarray):
        depth_tensor = torch.from_numpy(depth_img).float().to(device)
    else:
        depth_tensor = depth_img.float().to(device)
    
    if isinstance(camera_intrinsics, dict):
        fx, fy, cx, cy = (
            camera_intrinsics["fx"],
            camera_intrinsics["fy"],
            camera_intrinsics["cx"],
            camera_intrinsics["cy"],
        )
    else:
        fx, fy, cx, cy = camera_intrinsics
    
    H, W = depth_tensor.shape
    
    u = torch.arange(W, device=device).float()
    v = torch.arange(H, device=device).float()
    u_grid, v_grid = torch.meshgrid(u, v, indexing="xy")
    
    u_factor = (u_grid - cx) / fx
    v_factor = (v_grid - cy) / fy
    direction_factor = torch.sqrt(1.0 + u_factor ** 2 + v_factor ** 2)
    
    valid_mask = depth_tensor > 0
    depth_plane = torch.zeros_like(depth_tensor)
    depth_plane[valid_mask] = depth_tensor[valid_mask] / direction_factor[valid_mask]
    
    return depth_plane


def _build_global_color_table():
    num_classes = len(global_class_name_to_id)
    color_values = np.ones((num_classes, 3), dtype=np.float32)
    for name, idx in global_class_name_to_id.items():
        color_values[idx] = semantic_color_dict_global[name]
    return color_values


def _ensure_numpy(points):
    if points is None:
        return np.empty((0, 4), dtype=np.float32)
    if isinstance(points, torch.Tensor):
        return points.detach().cpu().numpy().astype(np.float32)
    return np.asarray(points, dtype=np.float32)


def _prepare_bounds(x, y, camera_history=None):
    x_min, x_max = np.min(x), np.max(x)
    y_min, y_max = np.min(y), np.max(y)
    if camera_history is not None and camera_history.shape[0] > 0:
        cx = camera_history[:, 0]
        cy = camera_history[:, 1]
        x_min = min(x_min, np.min(cx))
        x_max = max(x_max, np.max(cx))
        y_min = min(y_min, np.min(cy))
        y_max = max(y_max, np.max(cy))
    if x_min == x_max:
        x_min -= 1.0
        x_max += 1.0
    if y_min == y_max:
        y_min -= 1.0
        y_max += 1.0
    return x_min, x_max, y_min, y_max


def _draw_traj(ax, camera_history):
    if camera_history is None or camera_history.shape[0] == 0:
        return
    cx = camera_history[:, 0]
    cy = camera_history[:, 1]
    ax.plot(cx, cy, 'r-', linewidth=1.0, alpha=0.8, zorder=10)
    ax.scatter(cx, cy, color='red', s=5, zorder=11)
    ax.scatter(
        cx[-1],
        cy[-1],
        color='red',
        marker='*',
        s=120,
        edgecolors='red',
        linewidth=0.5,
        zorder=12,
    )


def save_global_topdown_projection(
    points,
    semantic_output_path,
    height_output_path,
    camera_history=None,
    map_size=1024,
    dpi=200,
    point_size=5,
):
    points_np = _ensure_numpy(points)
    camera_history_np = None
    if camera_history is not None:
        if isinstance(camera_history, torch.Tensor):
            camera_history_np = camera_history.detach().cpu().numpy().astype(np.float32)
        else:
            camera_history_np = np.asarray(camera_history, dtype=np.float32)
        if camera_history_np.ndim == 2 and camera_history_np.shape[1] >= 2:
            camera_history_np = camera_history_np[:, :2]
        elif camera_history_np.ndim == 1 and camera_history_np.size >= 2:
            camera_history_np = camera_history_np[:2][None, :]
        else:
            camera_history_np = None
    
    if points_np.size == 0:
        blank = np.ones((map_size, map_size, 3), dtype=np.uint8) * 255
        if semantic_output_path is not None:
            Image.fromarray(blank).save(semantic_output_path)
            print(f"[WARN] Empty point cloud saved as blank semantic map -> {semantic_output_path}")
        if height_output_path is not None:
            Image.fromarray(blank).save(height_output_path)
            print(f"[WARN] Empty point cloud saved as blank height map -> {height_output_path}")
        return

    x = points_np[:, 0]
    y = points_np[:, 1]
    z = points_np[:, 2]
    cls = points_np[:, 3].astype(int)
    valid_mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if valid_mask.sum() == 0:
        blank = np.ones((map_size, map_size, 3), dtype=np.uint8) * 255
        if semantic_output_path is not None:
            Image.fromarray(blank).save(semantic_output_path)
        if height_output_path is not None:
            Image.fromarray(blank).save(height_output_path)
        return
    x = x[valid_mask]
    y = y[valid_mask]
    z = z[valid_mask]
    cls = cls[valid_mask]

    color_table = _build_global_color_table()
    num_classes = color_table.shape[0]
    semantic_colors = np.ones((cls.shape[0], 3), dtype=np.float32)
    valid_cls_mask = (cls >= 0) & (cls < num_classes)
    if np.any(valid_cls_mask):
        semantic_colors[valid_cls_mask] = color_table[cls[valid_cls_mask]]

    x_min, x_max, y_min, y_max = _prepare_bounds(x, y, camera_history_np)

    fig_w = map_size / dpi
    fig_h = fig_w

    # Semantic projection
    if semantic_output_path is not None:
        legend_handles = []
        legend = None
        if np.any(valid_cls_mask):
            unique_cls_ids = np.unique(cls[valid_cls_mask])
            id_to_name = {idx: name for name, idx in global_class_name_to_id.items()}
            for class_id in unique_cls_ids:
                color = color_table[class_id]
                legend_label = id_to_name.get(int(class_id), f"Class {int(class_id)}")
                legend_handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker='o',
                        color='none',
                        markerfacecolor=color,
                        markeredgecolor=color,
                        markeredgewidth=1.2,
                        markersize=10,
                        label=legend_label,
                    )
                )

        fig_sem, ax_sem = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
        ax_sem.scatter(
            x,
            y,
            c=semantic_colors,
            s=point_size,
            alpha=1.0,
            edgecolors='none',
            zorder=5,
        )
        if camera_history_np is not None:
            _draw_traj(ax_sem, camera_history_np)
        ax_sem.set_xlim(x_min, x_max)
        ax_sem.set_ylim(y_min, y_max)
        ax_sem.axis('off')
        if legend_handles:
            legend = ax_sem.legend(
                handles=legend_handles,
                loc='upper right',
                bbox_to_anchor=(1.02, 1.02),
                frameon=True,
                borderpad=0.6,
                fontsize=10,
                markerscale=1.4,
                handlelength=1.6,
                handletextpad=0.8,
                labelspacing=0.8,
            )
            frame = legend.get_frame()
            frame.set_linewidth(1.5)
            frame.set_edgecolor('black')
        fig_sem.tight_layout(pad=0)
        save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.1}
        if legend is not None:
            save_kwargs["bbox_extra_artists"] = [legend]
        fig_sem.savefig(semantic_output_path, **save_kwargs)
        plt.close(fig_sem)
        print(f"[semantic projection] Saved map -> {semantic_output_path}")

    # Height heatmap projection
    if height_output_path is not None:
        fig_hm, ax_hm = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
        scatter = ax_hm.scatter(
            x,
            y,
            c=z,
            cmap='viridis',
            s=point_size,
            alpha=1.0,
            edgecolors='none',
            zorder=5,
        )
        if camera_history_np is not None:
            _draw_traj(ax_hm, camera_history_np)
        ax_hm.set_xlim(x_min, x_max)
        ax_hm.set_ylim(y_min, y_max)
        ax_hm.axis('off')
        cbar = fig_hm.colorbar(scatter, ax=ax_hm, fraction=0.046, pad=0.04)
        cbar.set_label("Height (z)", fontsize=8)
        fig_hm.tight_layout(pad=0)
        fig_hm.savefig(height_output_path, bbox_inches='tight', pad_inches=0)
        plt.close(fig_hm)
        print(f"[height projection] Saved map -> {height_output_path}")


def calculate_camera_intrinsics(width, height, fov_degrees):
    fov_radians = np.deg2rad(fov_degrees)
    fx = width / (2 * np.tan(fov_radians / 2))
    fy = fx
    cx = width / 2
    cy = height / 2
    return {"fx": fx, "fy": fy, "cx": cx, "cy": cy}


def pose_to_matrix(cur_pose: torch.Tensor, device="cuda", quat_order="wxyz"):
    if not isinstance(cur_pose, torch.Tensor):
        cur_pose = torch.tensor(cur_pose, dtype=torch.float32, device=device)
    else:
        cur_pose = cur_pose.to(device, dtype=torch.float32)

    tx, ty, tz = cur_pose[:3]
    if quat_order == "wxyz":
        qw, qx, qy, qz = cur_pose[3:7]
    elif quat_order == "xyzw":
        qx, qy, qz, qw = cur_pose[3:7]
    else:
        raise ValueError("quat_order must be 'wxyz' or 'xyzw'")

    qn = torch.linalg.norm(torch.stack([qw, qx, qy, qz]))
    qw, qx, qy, qz = qw / qn, qx / qn, qy / qn, qz / qn

    Rotation_matrix = torch.stack([torch.stack([1-2*(qy*qy+qz*qz), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)], dim=0), 
                        torch.stack([2*(qx*qy + qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz - qx*qw)], dim=0), 
                        torch.stack([2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1-2*(qx*qx+qy*qy)], dim=0), 
                        ], dim=0)
    R_airsim = torch.tensor([
        [0, 0, 1],
        [1, 0, 0],
        [0, 1, 0],
    ], device=device, dtype=torch.float32)

    T = torch.eye(4, device=device, dtype=torch.float32)
    T[:3, :3] = Rotation_matrix @ R_airsim
    T[:3, 3]  = torch.tensor([tx, ty, tz], device=device, dtype=torch.float32)
    return T



def get_color_category_mapping():
    
    id_to_name = {idx: name for name, idx in global_class_name_to_id.items()}
    color_values = [None] * len(global_class_name_to_id)
    for name, idx in global_class_name_to_id.items():
        color_values[idx] = semantic_color_dict_global[name]
    color_lut = (torch.tensor(color_values, dtype=torch.float32) * 255).clamp(0, 255).to(torch.uint8)
    return id_to_name, color_lut


def batch_depth_semantic_to_pointcloud_gpu(
    front_depth_image, masks, camera_intrinsics, cur_pose, class_ids,
    device="cuda"
):
    H, W = front_depth_image.shape

    if isinstance(front_depth_image, np.ndarray):
        depth = torch.from_numpy(front_depth_image).float().to(device)
    else:
        depth = front_depth_image.to(device).float()

    dmax = depth.max().item()
    if dmax > 1:
        print(f"[Warn] depth max={dmax:.2f}, assume already meters.")
        depth_m = depth
    else:
        depth_m = depth * 100.0

    depth_flat = depth_m.reshape(-1)
    valid = (depth_flat > 0) & (depth_flat < 100.0)
    depth_valid = depth_flat[valid]

    if isinstance(camera_intrinsics, dict):
        fx, fy, cx, cy = (
            camera_intrinsics["fx"],
            camera_intrinsics["fy"],
            camera_intrinsics["cx"],
            camera_intrinsics["cy"],
        )
    else:
        fx, fy, cx, cy = camera_intrinsics

    u = torch.arange(W, device=device).float()
    v = torch.arange(H, device=device).float()
    u_grid, v_grid = torch.meshgrid(u, v, indexing="xy")
    u_grid, v_grid = u_grid.reshape(-1)[valid], v_grid.reshape(-1)[valid]

    Zc = depth_valid
    Xc = (u_grid - cx) / fx * Zc
    Yc = (v_grid - cy) / fy * Zc
    ones = torch.ones_like(Xc)
    pts_cam = torch.stack([Xc, Yc, Zc, ones], dim=0) #(4,n_valid)

    cur_pose_mat = pose_to_matrix(cur_pose, device=device, quat_order="xyzw")
    pts_world = (cur_pose_mat @ pts_cam).T[:, :3]

    if isinstance(masks, np.ndarray):
        masks = torch.from_numpy(masks)
    masks = masks.to(device)
    if masks.ndim == 2:
        masks = masks.unsqueeze(0)
    elif masks.ndim == 3 and masks.shape[-1] <= 32:
        masks = masks.permute(2, 0, 1)
    elif masks.ndim == 4:
        masks = masks.squeeze(0)

    H0, W0 = masks.shape[-2:]
    if (H0, W0) != (H, W):
        print(f"[Fix] Resize masks {(H0, W0)} -> {(H, W)}")
        masks = F.interpolate(masks.unsqueeze(0).float(), size=(H, W), mode="nearest").squeeze(0)
    
    masks = masks > 0
    # import ipdb; ipdb.set_trace()
    K = masks.shape[0]
    
    if K == 0 or masks.numel() == 0:
        point_class = torch.full((valid.sum().item(),), -1, device=device, dtype=torch.long)
        pts_world = torch.cat([pts_world, point_class[:, None].float()], dim=1)
        return pts_world
    
    if class_ids.numel() != K:
        if class_ids.numel() > K:
            class_ids = class_ids[:K]
        else:
            pad = torch.full((K - class_ids.numel(),), -1, device=device, dtype=class_ids.dtype)
            class_ids = torch.cat([class_ids, pad], dim=0)

    cover = masks.view(K, -1)[:, valid]
    point_class = torch.full((cover.shape[1],), -1, device=device, dtype=torch.long)
    anyhit = cover.any(dim=0)
    hits = torch.argmax(cover.float(), dim=0)
    point_class[anyhit] = class_ids[hits[anyhit]]

    pts_world = torch.cat([pts_world, point_class[:, None].float()], dim=1)

    return pts_world

def collect_global_semantics(list_data_dict, root_dir):
    semantic_set = set()
    semantic_set_count = {}
    for item in list_data_dict:
        traj_name = item['json'].replace("merged_data.json", "")
        instruction_path = os.path.join(root_dir, traj_name, "instruction_info.json")
        if os.path.exists(instruction_path):
            with open(instruction_path, 'r', encoding='utf-8') as f:
                instruction_info = json.load(f)["surroundings"]
                for semantic in instruction_info:
                    semantic_set.add(semantic)
                    if semantic not in semantic_set_count:
                        semantic_set_count[semantic] = 0
                    semantic_set_count[semantic] += 1

    semantic_list = sorted(list(semantic_set))
    semantic_set_count = dict(sorted(semantic_set_count.items(), key=lambda item: item[1], reverse=True))
    return semantic_list, semantic_set_count

def generate_rgb_color_palette(num_required, step=20):

    levels = list(range(0, 256, step))
    candidates = list(itertools.product(levels, repeat=3))
    np.random.shuffle(candidates)

    if len(candidates) < num_required:
        raise ValueError(
            f"Not enough colors with step={step}: "
            f"required={num_required}, available={len(candidates)}"
        )

    rgb_colors = [tuple(round(c / 255, 3) for c in rgb) for rgb in candidates[:num_required]]
    return rgb_colors

def build_unique_semantic_color_mapping(semantic_class_list):

    semantic_color_dict = {}
    reversed_color_dict = {}
    rgb_palette = generate_rgb_color_palette(len(semantic_class_list), step=10)

    for idx, semantic in enumerate(semantic_class_list):
        rgb = rgb_palette[idx]
        semantic_color_dict[semantic] = rgb
        reversed_color_dict[rgb] = f"color_{idx}"

    color_to_semantics = defaultdict(list)
    for semantic, rgb in semantic_color_dict.items():
        color_to_semantics[rgb].append(semantic)

    has_conflict = False
    for rgb, semantics in color_to_semantics.items():
        if len(semantics) > 1:
            has_conflict = True
            print(f"[WARN] Duplicate color {rgb}: {semantics}")

    if not has_conflict:
        print("All colors are unique.")

    print(f"Semantic labels: {len(semantic_class_list)}")
    print(f"Unique colors: {len(set(reversed_color_dict.values()))}")

    return semantic_color_dict, reversed_color_dict
