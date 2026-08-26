#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

from typing import List, Optional, Tuple, Union
import math
import os
import json
import numpy as np

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import torch.distributed as dist
try:
    import wandb  # optional
except Exception:  # pragma: no cover
    wandb = None

from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig
from timm.models.vision_transformer import Block

from llamavid.model.llamavid_arch import LLaMAVIDMetaModel, LLaMAVIDMetaForCausalLM
from llamavid.model.language_model.llama_uav import LlamaUAVModel, LlamaUAVForCausalLM, CausalLMOutputWithPastUAV, CausalLMOutputWithPastUAVMulLoss

from llamavid.constants import *

class LlavaConfig(LlamaConfig):
    model_type = "llava"

class LlavaAttLlamaModel(LLaMAVIDMetaModel, LlamaUAVModel):
    config_class = LlavaConfig

    def __init__(self, config: LlamaConfig):
        super(LlavaAttLlamaModel, self).__init__(config)
 
def compute_centroid_from_mask(mask_tensor):
    H, W = mask_tensor.shape
    y_indices, x_indices = torch.where(mask_tensor > 0)
    if len(y_indices) == 0:
        return torch.tensor([W / 2.0, H / 2.0], device=mask_tensor.device)
    centroid_x = x_indices.float().mean()
    centroid_y = y_indices.float().mean()
    return torch.stack([centroid_x, centroid_y])


def compute_centroid_from_mask_batch(mask_tensor):
    B, H, W = mask_tensor.shape
    device, dtype = mask_tensor.device, mask_tensor.dtype
    col_idx = torch.arange(W, device=device, dtype=dtype).view(1, 1, W).expand(1, H, W)
    row_idx = torch.arange(H, device=device, dtype=dtype).view(1, H, 1).expand(1, H, W)
    mask_sum = mask_tensor.sum(dim=(1, 2)) + 1e-6
    centroid_x = (mask_tensor * col_idx).sum(dim=(1, 2)) / mask_sum
    centroid_y = (mask_tensor * row_idx).sum(dim=(1, 2)) / mask_sum
    has_mask = mask_tensor.sum(dim=(1, 2)) > 0
    centroid_x = torch.where(has_mask, centroid_x, torch.full_like(centroid_x, W / 2.0))
    centroid_y = torch.where(has_mask, centroid_y, torch.full_like(centroid_y, H / 2.0))
    return torch.stack([centroid_x, centroid_y], dim=1)


def compute_tangent_direction_at_center_from_mask_batch(mask_tensor, r_min=1.0, r_max=20.0):
    B, H, W = mask_tensor.shape
    device, dtype = mask_tensor.device, mask_tensor.dtype
    cx, cy = W / 2.0, H / 2.0
    col_idx = torch.arange(W, device=device, dtype=dtype).view(1, 1, W).expand(B, H, W)
    row_idx = torch.arange(H, device=device, dtype=dtype).view(1, H, 1).expand(B, H, W)
    dist_sq = (col_idx - cx) ** 2 + (row_idx - cy) ** 2
    dist = dist_sq.float().sqrt()
    neighbor = (dist > r_min) & (dist <= r_max)
    w = mask_tensor * neighbor.float()
    n = w.sum(dim=(1, 2)) + 1e-6
    mx = (w * col_idx).sum(dim=(1, 2)) / n
    my = (w * row_idx).sum(dim=(1, 2)) / n
    dx = col_idx - mx.view(B, 1, 1)
    dy = row_idx - my.view(B, 1, 1)
    C_xx = (w * dx * dx).sum(dim=(1, 2)) / n
    C_yy = (w * dy * dy).sum(dim=(1, 2)) / n
    C_xy = (w * dx * dy).sum(dim=(1, 2)) / n
    tr = C_xx + C_yy
    det = C_xx * C_yy - C_xy * C_xy
    disc = (tr * tr / 4 - det).clamp(min=0).sqrt()
    lam = tr / 2 + disc
    vx = C_xy
    vy = lam - C_xx
    small = C_xy.abs() < 1e-8
    vx = torch.where(small, (C_xx >= C_yy).to(vx.dtype), vx)
    vy = torch.where(small, (C_xx < C_yy).to(vy.dtype), vy)
    norm = (vx * vx + vy * vy).sqrt().clamp(min=1e-8)
    vx = vx / norm
    vy = vy / norm
    outward_dot = vx * (mx - cx) + vy * (my - cy)
    sign = torch.where(outward_dot >= 0, 1.0, -1.0)
    vx = vx * sign
    vy = vy * sign
    has_neighbor = w.sum(dim=(1, 2)) > 0
    fallback = compute_centroid_from_mask_batch(mask_tensor)
    fallback_dir = torch.stack([fallback[:, 0] - cx, fallback[:, 1] - cy], dim=1)
    fallback_norm = fallback_dir.pow(2).sum(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
    fallback_dir = fallback_dir / fallback_norm
    vx = torch.where(has_neighbor, vx, fallback_dir[:, 0])
    vy = torch.where(has_neighbor, vy, fallback_dir[:, 1])
    return torch.stack([vx, vy], dim=1)

def get_2d_sincos_pos_embed(embed_dim, grid_h, grid_w=None, cls_token=False):
    if grid_w is None:
        grid_w = grid_h
    
    grid_h_coords = np.arange(grid_h, dtype=np.float32)
    grid_w_coords = np.arange(grid_w, dtype=np.float32)
    grid = np.meshgrid(grid_w_coords, grid_h_coords)
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_h, grid_w])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed

def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])

    emb = np.concatenate([emb_h, emb_w], axis=1)
    return emb

def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega

    pos = pos.reshape(-1)
    out = np.einsum('m,d->md', pos, omega)

    emb_sin = np.sin(out)
    emb_cos = np.cos(out)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)
    return emb



class CosineDirectionLoss(nn.Module):
    def __init__(self):
        super(CosineDirectionLoss, self).__init__()
    
    def forward(self, vec1, vec2):
        cosine_sim = F.cosine_similarity(vec1, vec2, dim=-1)
        loss = 1 - cosine_sim
        return loss.mean()
    

class LlavaLlamaAttForCausalLM(LlamaUAVForCausalLM, LLaMAVIDMetaForCausalLM):
    config_class = LlavaConfig
    def __init__(self, config, **model_args):
        super(LlamaUAVForCausalLM, self).__init__(config)
        self.model = LlavaAttLlamaModel(config)
        self.use_angle_and_norm_loss = model_args.get('use_angle_and_norm_loss', True)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Load pred_waypoint from config first, then allow model_args to override
        self.config.pred_waypoint = getattr(config, 'pred_waypoint', True)
        if 'pred_waypoint' in model_args:
            self.config.pred_waypoint = model_args['pred_waypoint']
        
        self.waypoint_emb = nn.Embedding(1, config.hidden_size)
        self.waypoints_fc = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Linear(config.hidden_size // 2, 64),
        )
        self.waypoints_output = nn.Linear(64, 4)
        
        semantic_map_size = getattr(config, 'semantic_map_h', 224)
        if 'semantic_map_size' in model_args:
            semantic_map_size = model_args['semantic_map_size']
        self.config.semantic_map_h = semantic_map_size
        self.config.semantic_map_w = semantic_map_size
        
        patch_size = getattr(config, 'PATCH_SIZE', 16)
        if 'patch_size' in model_args:
            patch_size = model_args['patch_size']
        self.config.PATCH_SIZE = patch_size
        
        self.config.pred_map_mask = getattr(config, 'pred_map_mask', False)
        if 'pred_map_mask' in model_args:
            self.config.pred_map_mask = model_args['pred_map_mask']

        self.config.pred_next_waypoint_mask = getattr(config, 'pred_next_waypoint_mask', False)
        if 'pred_next_waypoint_mask' in model_args:
            self.config.pred_next_waypoint_mask = model_args['pred_next_waypoint_mask']
        
        self.config.pred_future_map_mask = getattr(config, 'pred_future_map_mask', False)
        if 'pred_future_map_mask' in model_args:
            self.config.pred_future_map_mask = model_args['pred_future_map_mask']
        
        if self.config.pred_map_mask or self.config.pred_future_map_mask or self.config.pred_next_waypoint_mask:
            self.config.NUM_SEMANTIC_MAP_MASK_TOKEN = getattr(config, 'NUM_SEMANTIC_MAP_MASK_TOKEN', 9)
            if 'num_semantic_map_token' in model_args:
                self.config.NUM_SEMANTIC_MAP_MASK_TOKEN = model_args['num_semantic_map_token']
            
            self.semantic_map_mask_tokens = nn.Parameter(
                torch.zeros(1, 1, self.config.NUM_SEMANTIC_MAP_MASK_TOKEN, config.hidden_size)
            )
            
            self.config.SEMANTIC_MAP_MASK_DECODER_hidden_dim = getattr(config, 'SEMANTIC_MAP_MASK_DECODER_hidden_dim', 768)
            if 'semantic_map_mask_decoder_hidden_dim' in model_args:
                self.config.SEMANTIC_MAP_MASK_DECODER_hidden_dim = model_args['semantic_map_mask_decoder_hidden_dim']
            
            self.NUM_SEMANTIC_MAP_MASK_MASK_TOKEN = int(semantic_map_size**2 / patch_size / patch_size)  # i.e. num_patch
            
            self.semantic_map_mask_mask_token = nn.Parameter(torch.zeros(1, 1, self.config.SEMANTIC_MAP_MASK_DECODER_hidden_dim))
            
            self.semantic_map_mask_decoder_projector = nn.Linear(config.hidden_size, self.config.SEMANTIC_MAP_MASK_DECODER_hidden_dim)
            
            # position embedding (sin-cos, fixed)
            self.semantic_map_mask_decoder_position_embedding = nn.Parameter(
                torch.zeros(1, self.config.NUM_SEMANTIC_MAP_MASK_TOKEN + self.NUM_SEMANTIC_MAP_MASK_MASK_TOKEN, self.config.SEMANTIC_MAP_MASK_DECODER_hidden_dim), 
                requires_grad=False
            )
            
            decoder_depth = getattr(config, 'semantic_map_mask_decoder_depth', 2)
            if 'semantic_map_mask_decoder_depth' in model_args:
                decoder_depth = model_args['semantic_map_mask_decoder_depth']
            self.config.semantic_map_mask_decoder_depth = decoder_depth
            
            self.semantic_map_mask_decoder = nn.Sequential(*[
                Block(self.config.SEMANTIC_MAP_MASK_DECODER_hidden_dim, num_heads=16, mlp_ratio=4, qkv_bias=True, norm_layer=nn.LayerNorm)
                for _ in range(decoder_depth)
            ])
            
            self.semantic_map_mask_decoder_norm = nn.LayerNorm(self.config.SEMANTIC_MAP_MASK_DECODER_hidden_dim)
            
            self.config.num_semantic_map_mask_classes = getattr(config, 'num_semantic_map_mask_classes', 20)
            if 'num_semantic_map_mask_classes' in model_args:
                self.config.num_semantic_map_mask_classes = model_args['num_semantic_map_mask_classes']
            
            self.semantic_map_mask_decoder_pred = nn.Linear(
                self.config.SEMANTIC_MAP_MASK_DECODER_hidden_dim, 
                self.config.PATCH_SIZE**2 * self.config.num_semantic_map_mask_classes
            )
            
            self.config.semantic_map_mask_loss_scale = getattr(config, 'semantic_map_mask_loss_scale', 1.0)
            if 'semantic_map_mask_loss_scale' in model_args:
                self.config.semantic_map_mask_loss_scale = model_args['semantic_map_mask_loss_scale']
            self.semantic_map_mask_loss_scale = self.config.semantic_map_mask_loss_scale
            
            if 'semantic_map_mask_class_weights' in model_args:
                self.config.semantic_map_mask_class_weights = model_args['semantic_map_mask_class_weights']
            
            self.register_buffer(
                'semantic_map_mask_class_weights_tensor',
                torch.tensor(self.config.semantic_map_mask_class_weights, dtype=torch.float32)
            )
            
            # Next waypoint mask prediction
            if self.config.pred_next_waypoint_mask:
                self.next_waypoint_mask_decoder_pred = nn.Linear(
                    self.config.SEMANTIC_MAP_MASK_DECODER_hidden_dim,
                    self.config.PATCH_SIZE**2 * 2
                )
                
                self.config.next_waypoint_mask_loss_scale = model_args.get('next_waypoint_mask_loss_scale', 1.0)
                self.next_waypoint_mask_loss_scale = self.config.next_waypoint_mask_loss_scale
                
                if 'next_waypoint_mask_class_weights' in model_args:
                    self.config.next_waypoint_mask_class_weights = model_args['next_waypoint_mask_class_weights']
                else:
                    self.config.next_waypoint_mask_class_weights = getattr(
                        config, 'next_waypoint_mask_class_weights', [0.1, 1.0]
                    )
                self.register_buffer(
                    'next_waypoint_mask_class_weights_tensor',
                    torch.tensor(self.config.next_waypoint_mask_class_weights, dtype=torch.float32)
                )
        
        if self.config.pred_future_map_mask:
            self.config.NUM_FUTURE_MAP_MASK_TOKEN = getattr(config, 'NUM_FUTURE_MAP_MASK_TOKEN', 9)
            if 'num_semantic_map_token' in model_args:
                self.config.NUM_FUTURE_MAP_MASK_TOKEN = model_args['num_semantic_map_token']
            
            self.future_map_mask_tokens = nn.Parameter(
                torch.zeros(1, 1, self.config.NUM_FUTURE_MAP_MASK_TOKEN, config.hidden_size)
            )
        
        # random zero map mask token
        self.config.random_zero_map_mask_token_embed = getattr(config, 'random_zero_map_mask_token_embed', False)
        if 'random_zero_map_mask_token_embed' in model_args:
            self.config.random_zero_map_mask_token_embed = model_args['random_zero_map_mask_token_embed']
        self.config.random_zero_map_mask_token_embed_prob = getattr(config, 'random_zero_map_mask_token_embed_prob', 0.3)
        if 'random_zero_map_mask_token_embed_prob' in model_args:
            self.config.random_zero_map_mask_token_embed_prob = model_args['random_zero_map_mask_token_embed_prob']
            

        # Trajectory direction constraint loss
        self.config.use_trajectory_direction_constraint = getattr(config, 'use_trajectory_direction_constraint', False)
        if 'use_trajectory_direction_constraint' in model_args:
            self.config.use_trajectory_direction_constraint = model_args['use_trajectory_direction_constraint']
        self.config.trajectory_direction_constraint_loss_scale = getattr(config, 'trajectory_direction_constraint_loss_scale', 1.0)
        if 'trajectory_direction_constraint_loss_scale' in model_args:
            self.config.trajectory_direction_constraint_loss_scale = model_args['trajectory_direction_constraint_loss_scale']
        
        self.history_preprocessor = nn.Sequential(
            nn.Linear(3, 4096 // 2),
            nn.ReLU(),
            nn.Linear(4096 // 2, 4096),
        )
        
        self.waypoints_loss_func = torch.nn.L1Loss()
        self.angle_loss_func = CosineDirectionLoss()
        self.mse_waypoint_func = torch.nn.MSELoss()
        self.waypoint_loss_scale = 1.0
        
        self.special_token_dict = None
        self.tb_writer = None
        self._tb_step = 0
        
        self.post_init()
        
        # Initialize semantic map mask position embedding
        if self.config.pred_map_mask:
            self.initialize_semantic_map_mask_weights()
            self._load_category_color_mapping()
        
        
    def get_special_token_id(self, special_token_dict):
        self.special_token_dict = special_token_dict
        
    def get_model(self):
        return self.model
    
    def initialize_semantic_map_mask_weights(self):
        semantic_map_mask_decoder_position_embedding_query = get_2d_sincos_pos_embed(
            self.config.SEMANTIC_MAP_MASK_DECODER_hidden_dim, 
            int(self.config.NUM_SEMANTIC_MAP_MASK_TOKEN**.5), 
            cls_token=False
        )
        
        num_patches_per_side = int(self.config.semantic_map_h / self.config.PATCH_SIZE)
        semantic_map_mask_decoder_position_embedding_mask = get_2d_sincos_pos_embed(
            self.config.SEMANTIC_MAP_MASK_DECODER_hidden_dim, 
            num_patches_per_side, 
            cls_token=False
        )
        
        semantic_map_mask_decoder_position_embedding = np.concatenate(
            (semantic_map_mask_decoder_position_embedding_query, semantic_map_mask_decoder_position_embedding_mask), 
            axis=0
        )
        self.semantic_map_mask_decoder_position_embedding.data.copy_(
            torch.from_numpy(semantic_map_mask_decoder_position_embedding).float().unsqueeze(0)
        )
        
        torch.nn.init.normal_(self.semantic_map_mask_mask_token, std=.02)

    def _load_category_color_mapping_common(self, num_classes, class0_color, class0_name="class0"):

        possible_paths = [
            "../../tools_generate_map/tools/semantic_category_color_map.json",  # train
            "./tools_generate_map/tools/semantic_category_color_map.json",  # test
        ]
        category_color_mapping_path = None
        for path in possible_paths:
            if os.path.exists(path):
                category_color_mapping_path = path
                break

        assert category_color_mapping_path is not None, f"Could not find the `semantic_category_color_map.json` file. Paths checked: {possible_paths}"
        with open(category_color_mapping_path, "r", encoding="utf-8") as f:
            category_color_mapping = json.load(f)
        
        all_categories = sorted(list(category_color_mapping.keys()))
        category_to_id = {cat: idx + 1 for idx, cat in enumerate(all_categories)}
        
        color_lut = np.ones((num_classes, 3), dtype=np.uint8) * 255  # default
        
        color_lut[0] = class0_color
        
        for cat_name, cat_id in category_to_id.items():
            if cat_id < num_classes and cat_name in category_color_mapping:
                rgb_255 = category_color_mapping[cat_name]["rgb_255"]
                color_lut[cat_id] = rgb_255
        
        return color_lut, category_to_id
    
    def _load_category_color_mapping(self):
        num_classes = getattr(self.config, 'num_semantic_map_mask_classes', 20)
        color_lut, category_to_id = self._load_category_color_mapping_common(
            num_classes=num_classes,
            class0_color=[255, 255, 255],  # White background.
            class0_name="background"
        )
        self._category_color_lut = torch.from_numpy(color_lut).to(torch.uint8)
        self._category_to_id = category_to_id
    
    def _load_next_waypoint_mask_color_mapping(self):
        # Class 0 is background; class 1 is trajectory.
        color_lut = np.zeros((2, 3), dtype=np.uint8)
        color_lut[0] = [255, 255, 255]  # White background.
        color_lut[1] = [255, 0, 0]      # Red trajectory.
        self._next_waypoint_mask_color_lut = torch.from_numpy(color_lut).to(torch.uint8)
    
    def _visualize_mask_common(self, category_ids, color_lut_attr, num_classes_config, default_class0_color):
        device = category_ids.device
        color_lut = getattr(self, color_lut_attr).to(device)
        
        batch_size, H, W = category_ids.shape
        category_ids_flat = category_ids.view(-1).long()
        colors_flat = color_lut[category_ids_flat]
        vis_image = colors_flat.view(batch_size, H, W, 3)
        
        return vis_image
    
    def visualize_semantic_map_mask(self, category_ids):

        return self._visualize_mask_common(
            category_ids=category_ids,
            color_lut_attr='_category_color_lut',
            num_classes_config='num_semantic_map_mask_classes',
            default_class0_color=[255, 0, 0]  # Red trajectory.
        )
    
    
    def visualize_next_waypoint_mask(self, category_ids):
        return self._visualize_mask_common(
            category_ids=category_ids,
            color_lut_attr='_next_waypoint_mask_color_lut',
            num_classes_config=None,
            default_class0_color=[255, 255, 255]
        )
    
    def normalize_patchfied_image(self, patchfied_imgs):
        mean = patchfied_imgs.mean(dim=-1, keepdim=True)
        var = patchfied_imgs.var(dim=-1, keepdim=True)
        patchfied_imgs = (patchfied_imgs - mean) / (var + 1.e-6)**.5

        return patchfied_imgs

    def patchify(self, imgs):
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % self.config.PATCH_SIZE == 0
        
        h = w = imgs.shape[2] // self.config.PATCH_SIZE
        x = imgs.reshape(shape=(imgs.shape[0], 3, h, self.config.PATCH_SIZE, w, self.config.PATCH_SIZE))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, self.config.PATCH_SIZE**2 * 3))
        
        return x
    
    def unpatchify(self, patches):
        N = patches.shape[0]
        num_patches = patches.shape[1]
        patch_size = self.config.PATCH_SIZE
        
        grid_size = int(num_patches ** 0.5)
        assert grid_size * grid_size == num_patches, "num_patches must be a perfect square"
        
        H = W = grid_size * patch_size
        # Infer the channel count.
        patch_dim = patches.shape[2]
        C = patch_dim // (patch_size * patch_size)
        
        # [N, L, patch_size**2 * C] -> [N, grid_size, grid_size, patch_size, patch_size, C]
        patches = patches.view(N, grid_size, grid_size, patch_size, patch_size, C)
        # [N, grid_size, grid_size, patch_size, patch_size, C] -> [N, C, H, W]
        imgs = patches.permute(0, 5, 1, 3, 2, 4).contiguous()
        imgs = imgs.view(N, C, H, W)
        
        return imgs
    
    def forward_waypoint(self, hidden_states):
        bs, hidden_size = hidden_states.size()
        waypoints_feature = self.waypoints_fc(hidden_states.reshape(-1, hidden_size))
        
        predicted_waypoints = self.waypoints_output(waypoints_feature)
        return predicted_waypoints
    
    def forward_semantic_map_mask(self, hidden_states, future_map_mask_hidden_states=None):
        bs = hidden_states.size(0)
        
        if future_map_mask_hidden_states is not None:
            combined_hidden_states = torch.cat([hidden_states, future_map_mask_hidden_states], dim=0)
            combined_bs = combined_hidden_states.size(0)
        else:
            combined_hidden_states = hidden_states
            combined_bs = bs
        
        semantic_map_mask_embedding = self.semantic_map_mask_decoder_projector(combined_hidden_states)
        mask_tokens = self.semantic_map_mask_mask_token.repeat(combined_bs, self.NUM_SEMANTIC_MAP_MASK_MASK_TOKEN, 1)
        
        decoder_input = torch.cat((semantic_map_mask_embedding, mask_tokens), dim=1)
        decoder_input = decoder_input + self.semantic_map_mask_decoder_position_embedding
        
        decoder_output = self.semantic_map_mask_decoder(decoder_input)
        
        mask_token_features = decoder_output[:, -self.NUM_SEMANTIC_MAP_MASK_MASK_TOKEN:, :]
        mask_token_features = self.semantic_map_mask_decoder_norm(mask_token_features.reshape(-1, self.config.SEMANTIC_MAP_MASK_DECODER_hidden_dim))
        
        # Cache current-map features for waypoint-mask prediction.
        if self.config.pred_next_waypoint_mask:
            current_mask_token_features = mask_token_features[:bs * self.NUM_SEMANTIC_MAP_MASK_MASK_TOKEN]
            self._cached_mask_token_features = current_mask_token_features
        
        patch_pred = self.semantic_map_mask_decoder_pred(mask_token_features)
        
        # Restore spatial layout.
        patch_size = self.config.PATCH_SIZE
        num_classes = self.config.num_semantic_map_mask_classes
        num_patches_per_side = int(self.config.semantic_map_h / patch_size)
        
        # [combined_bs * NUM_MASK_TOKEN, PATCH_SIZE^2 * num_classes] -> [combined_bs, num_patches_h, num_patches_w, patch_size, patch_size, num_classes]
        patch_pred = patch_pred.view(combined_bs, num_patches_per_side, num_patches_per_side, patch_size, patch_size, num_classes)
        
        patch_pred = patch_pred.permute(0, 1, 3, 2, 4, 5).contiguous()
        
        combined_logits = patch_pred.view(combined_bs, num_patches_per_side * patch_size, num_patches_per_side * patch_size, num_classes)
        
        if future_map_mask_hidden_states is not None:
            semantic_map_mask_logits = combined_logits[:bs]  # [bs, H, W, num_classes]
            future_map_mask_logits = combined_logits[bs:]  # [bs, H, W, num_classes]
            return semantic_map_mask_logits, future_map_mask_logits
        else:
            return combined_logits
    
    def forward_next_waypoint_mask(self):
        mask_token_features = self._cached_mask_token_features 
        bs = mask_token_features.size(0) // self.NUM_SEMANTIC_MAP_MASK_MASK_TOKEN
        
        patch_pred = self.next_waypoint_mask_decoder_pred(mask_token_features)  # [bs * NUM_MASK_TOKEN, PATCH_SIZE^2 * 2]
        
        patch_size = self.config.PATCH_SIZE
        num_classes = 2
        num_patches_per_side = int(self.config.semantic_map_h / patch_size)  # 224 / 16 = 14
        patch_pred = patch_pred.view(bs, num_patches_per_side, num_patches_per_side, patch_size, patch_size, num_classes)
        patch_pred = patch_pred.permute(0, 1, 3, 2, 4, 5).contiguous()
        next_waypoint_mask_logits = patch_pred.view(bs, num_patches_per_side * patch_size, num_patches_per_side * patch_size, num_classes)
        
        return next_waypoint_mask_logits
    

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        prompts: Optional[List[str]] = None,
        waypoints: Optional[torch.FloatTensor] = None,
        orientations: Optional[torch.FloatTensor] = None,
        historys: Optional[torch.FloatTensor] = None,
        semantic_map_masks: Optional[torch.LongTensor] = None,
        next_waypoint_masks: Optional[torch.LongTensor] = None,
        future_map_masks: Optional[torch.LongTensor] = None,
        return_dict: Optional[bool] = None,
        return_waypoints: Optional[bool] = False
    ) -> Union[Tuple, CausalLMOutputWithPastUAV]:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        if self.training and getattr(self.config, 'use_custom_causal_mask', False):
            output_attentions = True
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        if not self.training:
            if images[0].device != self.device:
                if type(images) is not list:
                    images = images.to(device=self.device)
                else:
                    images = [image.to(device=self.device) for image in images]
            if input_ids.device != self.device:
                input_ids = input_ids.to(device=self.device)
            if attention_mask.device != self.device:
                attention_mask = attention_mask.to(device=self.device)
            if labels.device != self.device:
                labels = labels.to(device=self.device)
                
        if type(images) is not list:
            images = images.to(dtype=self.dtype)
        else:
            images = [image.to(dtype=self.dtype) for image in images]
        
        history_embeds = []
        
        for idx in range(len(historys)):
            history = historys[idx]
            info = history.view(-1, 3)
            history_embed = self.history_preprocessor(info)
            history_embeds.append(history_embed)
        
        input_ids, attention_mask, past_key_values, inputs_embeds, labels = self.prepare_inputs_labels_for_multimodal(input_ids, attention_mask, past_key_values, labels, images, prompts=prompts, historys=history_embeds, special_token_dict=self.special_token_dict)
        inputs_embeds = inputs_embeds.to(dtype=self.waypoint_emb.weight.dtype)
        if self.config.pred_waypoint:
            inputs_embeds[labels == WAYPOINT_LABEL_TOKEN] = self.waypoint_emb.weight
        
        batch_indices_mask_sorted = None
        seq_indices_mask_sorted = None
        batch_indices_future_sorted = None
        seq_indices_future_sorted = None
        first_map_mask_token_pos_batch0 = None
        first_future_map_mask_token_pos_batch0 = None
        
        # Initialize map-mask token embeddings.
        if self.config.pred_map_mask:
            semantic_map_mask_mask = labels == SEMANTIC_MAP_MASK_LABEL_TOKEN  # (b, seq_len)
            if semantic_map_mask_mask.any():
                batch_size = inputs_embeds.shape[0]
                batch_indices_mask, seq_indices_mask = torch.where(semantic_map_mask_mask)  # (N,), (N,) where N = batch_size * NUM_SEMANTIC_MAP_MASK_TOKEN
                sort_indices_mask = torch.argsort(batch_indices_mask * inputs_embeds.shape[1] + seq_indices_mask)
                batch_indices_mask_sorted = batch_indices_mask[sort_indices_mask]
                seq_indices_mask_sorted = seq_indices_mask[sort_indices_mask]
                
                unique_batches_mask, counts_mask = torch.unique(batch_indices_mask_sorted, return_counts=True)
                assert torch.all(counts_mask == self.config.NUM_SEMANTIC_MAP_MASK_TOKEN), \
                    f"Expected {self.config.NUM_SEMANTIC_MAP_MASK_TOKEN} semantic map mask tokens per batch, got {counts_mask.tolist()}"
                
                unique_batches_mask_list = torch.unique(batch_indices_mask_sorted)
                if len(unique_batches_mask_list) > 0:
                    first_batch_idx = unique_batches_mask_list[0]
                    batch_mask = batch_indices_mask_sorted == first_batch_idx
                    first_map_mask_token_pos_batch0 = seq_indices_mask_sorted[batch_mask][0].item()

                token_indices_mask = torch.arange(self.config.NUM_SEMANTIC_MAP_MASK_TOKEN, device=batch_indices_mask_sorted.device).repeat(batch_size)
                inputs_embeds[batch_indices_mask_sorted, seq_indices_mask_sorted, :] = self.semantic_map_mask_tokens[0, 0, token_indices_mask, :]
                
                hidden_size = inputs_embeds.shape[-1]
                map_mask_feats = inputs_embeds[batch_indices_mask_sorted, seq_indices_mask_sorted, :].view(
                    batch_size, self.config.NUM_SEMANTIC_MAP_MASK_TOKEN, hidden_size
                )
                inputs_embeds[batch_indices_mask_sorted, seq_indices_mask_sorted, :] = map_mask_feats.view(-1, hidden_size)
                
                if self.training and self.config.random_zero_map_mask_token_embed:
                    zero_prob = self.config.random_zero_map_mask_token_embed_prob
                    if torch.rand(1).item() < zero_prob:
                        zero_ratio = 0.2 + torch.rand(1).item() * 0.3
                        num_tokens = batch_indices_mask_sorted.shape[0]
                        random_values = torch.rand(num_tokens, device=batch_indices_mask_sorted.device)
                        zero_mask = random_values < zero_ratio
                        if zero_mask.any():
                            hidden_size = inputs_embeds.shape[-1]
                            zero_value = torch.zeros(hidden_size, device=inputs_embeds.device, dtype=inputs_embeds.dtype)
                            inputs_embeds[batch_indices_mask_sorted[zero_mask], seq_indices_mask_sorted[zero_mask], :] = zero_value
                
        # Initialize future-map token embeddings.
        if self.config.pred_future_map_mask:
            future_map_mask_mask = labels == FUTURE_MAP_MASK_LABEL_TOKEN  # (b, seq_len)
            if future_map_mask_mask.any():
                batch_size = inputs_embeds.shape[0]
                batch_indices_future, seq_indices_future = torch.where(future_map_mask_mask)  # (N,), (N,) where N = batch_size * NUM_FUTURE_MAP_MASK_TOKEN
                
                sort_indices_future = torch.argsort(batch_indices_future * inputs_embeds.shape[1] + seq_indices_future)
                batch_indices_future_sorted = batch_indices_future[sort_indices_future]
                seq_indices_future_sorted = seq_indices_future[sort_indices_future]
                
                unique_batches_future, counts_future = torch.unique(batch_indices_future_sorted, return_counts=True)
                assert torch.all(counts_future == self.config.NUM_FUTURE_MAP_MASK_TOKEN), \
                    f"Expected {self.config.NUM_FUTURE_MAP_MASK_TOKEN} future map mask tokens per batch, got {counts_future.tolist()}"
                
                unique_batches_future_list = torch.unique(batch_indices_future_sorted)
                if len(unique_batches_future_list) > 0:
                    first_batch_idx = unique_batches_future_list[0]
                    batch_mask = batch_indices_future_sorted == first_batch_idx
                    first_future_map_mask_token_pos_batch0 = seq_indices_future_sorted[batch_mask][0].item()
                
                token_indices_future = torch.arange(self.config.NUM_FUTURE_MAP_MASK_TOKEN, device=batch_indices_future_sorted.device).repeat(batch_size)
                
                inputs_embeds[batch_indices_future_sorted, seq_indices_future_sorted, :] = self.future_map_mask_tokens[0, 0, token_indices_future, :]
                
                # Randomly zero future-map tokens during training.
                if self.training and self.config.random_zero_map_mask_token_embed:
                    zero_prob = self.config.random_zero_map_mask_token_embed_prob
                    if torch.rand(1).item() < zero_prob:
                        zero_ratio = 0.2 + torch.rand(1).item() * 0.3
                        num_tokens = batch_indices_future_sorted.shape[0]
                        random_values = torch.rand(num_tokens, device=batch_indices_future_sorted.device)
                        zero_mask = random_values < zero_ratio
                        if zero_mask.any():
                            hidden_size = inputs_embeds.shape[-1]
                            zero_value = torch.zeros(hidden_size, device=inputs_embeds.device, dtype=inputs_embeds.dtype)
                            inputs_embeds[batch_indices_future_sorted[zero_mask], seq_indices_future_sorted[zero_mask], :] = zero_value
                
        # Run the model backbone.
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict
        )
        hidden_states = outputs[0]
        
        # Release temporary embeddings.
        self.config._temp_labels = None
        
        logits = self.lm_head(hidden_states)
        # Predict waypoints.
        predicted_waypoints = None
        waypoints_feat = None
        waypoint_feat_norms = None
        waypoint_pos_batch0 = None
        if self.config.pred_waypoint:
            waypoint_mask = labels == WAYPOINT_LABEL_TOKEN  # (b, seq_len)
            waypoints_feat = hidden_states[waypoint_mask]
            if waypoint_mask.any():
                waypoint_batch_indices, waypoint_seq_indices = torch.where(waypoint_mask)
                batch_0_mask = waypoint_batch_indices == 0
                if batch_0_mask.any():
                    waypoint_pos_batch0 = waypoint_seq_indices[batch_0_mask][0].item()
            if waypoints_feat.numel() > 0:
                waypoint_feat_norms = torch.norm(waypoints_feat, dim=-1)
            
            predicted_waypoints = self.forward_waypoint(waypoints_feat) 
        
        if first_map_mask_token_pos_batch0 is not None:
            print(f"  Batch 0: first map mask token position = {first_map_mask_token_pos_batch0}")
        if first_future_map_mask_token_pos_batch0 is not None:
            print(f"  Batch 0: first future map mask token position = {first_future_map_mask_token_pos_batch0}")
        if waypoint_pos_batch0 is not None:
            print(f"  Batch 0: waypoint token position = {waypoint_pos_batch0}")
        # Return early during evaluation when masks are not needed.
        if waypoints is None and return_waypoints and predicted_waypoints is not None:
            return predicted_waypoints
        # Predict current and future map masks.
        predicted_semantic_map_masks = None
        predicted_semantic_map_mask_categories = None  # Predicted class IDs.
        semantic_map_mask_feat_norms = None
        predicted_future_map_masks = None
        predicted_future_map_mask_categories = None
        future_map_mask_feat_norms = None
        
        # Extract mask-token features.
        semantic_map_mask_feat = None
        future_map_mask_feat = None
        
        if self.config.pred_map_mask:
            semantic_map_mask_token_mask = labels == SEMANTIC_MAP_MASK_LABEL_TOKEN  # Map-token positions.
            if semantic_map_mask_token_mask.any() and batch_indices_mask_sorted is not None:
                batch_size = hidden_states.shape[0]
                semantic_map_mask_feat = hidden_states[batch_indices_mask_sorted, seq_indices_mask_sorted, :]  # (batch_size * NUM_SEMANTIC_MAP_MASK_TOKEN, hidden_size)
                semantic_map_mask_feat = semantic_map_mask_feat.view(batch_size, self.config.NUM_SEMANTIC_MAP_MASK_TOKEN, -1)  # [batch_size, NUM_SEMANTIC_MAP_MASK_TOKEN, hidden_size]
                
        if self.config.pred_future_map_mask:
            future_map_mask_token_mask = labels == FUTURE_MAP_MASK_LABEL_TOKEN  # (b, seq_len)
            if future_map_mask_token_mask.any() and batch_indices_future_sorted is not None:
                batch_size = hidden_states.shape[0]
                future_map_mask_feat = hidden_states[batch_indices_future_sorted, seq_indices_future_sorted, :]  # (batch_size * NUM_FUTURE_MAP_MASK_TOKEN, hidden_size)
                future_map_mask_feat = future_map_mask_feat.view(batch_size, self.config.NUM_FUTURE_MAP_MASK_TOKEN, -1)  # [batch_size, NUM_FUTURE_MAP_MASK_TOKEN, hidden_size]
        
        # Decode jointly when both feature sets are available.
        if semantic_map_mask_feat is not None and future_map_mask_feat is not None:
            # Decode both maps in one batch.
            predicted_semantic_map_masks, predicted_future_map_masks = self.forward_semantic_map_mask(
                semantic_map_mask_feat, future_map_mask_hidden_states=future_map_mask_feat
            )  # Returns current- and future-map logits.
            
            # Process current-map outputs.
            predicted_semantic_map_mask_categories = torch.argmax(predicted_semantic_map_masks, dim=-1)  # [batch_size, H, W]
            semantic_map_mask_feat_norms = torch.norm(semantic_map_mask_feat, dim=-1)  # (batch_size, NUM_SEMANTIC_MAP_MASK_TOKEN)
            
            # Process future-map outputs.
            predicted_future_map_mask_categories = torch.argmax(predicted_future_map_masks, dim=-1)  # [batch_size, H, W]
            future_map_mask_feat_norms = torch.norm(future_map_mask_feat, dim=-1)  # (batch_size, NUM_FUTURE_MAP_MASK_TOKEN)
        elif semantic_map_mask_feat is not None:
            # Decode only the current map.
            predicted_semantic_map_masks = self.forward_semantic_map_mask(semantic_map_mask_feat)  # [batch_size, H, W, num_classes] logits
            predicted_semantic_map_mask_categories = torch.argmax(predicted_semantic_map_masks, dim=-1)  # [batch_size, H, W]
            semantic_map_mask_feat_norms = torch.norm(semantic_map_mask_feat, dim=-1)  # (batch_size, NUM_SEMANTIC_MAP_MASK_TOKEN)
        elif future_map_mask_feat is not None:
            # Decode only the future map.
            predicted_future_map_masks = self.forward_semantic_map_mask(future_map_mask_feat)  # [batch_size, H, W, num_classes] logits
            predicted_future_map_mask_categories = torch.argmax(predicted_future_map_masks, dim=-1)  # [batch_size, H, W]
            future_map_mask_feat_norms = torch.norm(future_map_mask_feat, dim=-1)  # (batch_size, NUM_FUTURE_MAP_MASK_TOKEN)
        
        # Predict the next-waypoint mask.
        predicted_next_waypoint_masks = None
        predicted_next_waypoint_mask_categories = None
        if self.config.pred_next_waypoint_mask and hasattr(self, '_cached_mask_token_features'):
            predicted_next_waypoint_masks = self.forward_next_waypoint_mask()  # [batch_size, H, W, 2] logits
            predicted_next_waypoint_mask_categories = torch.argmax(predicted_next_waypoint_masks, dim=-1)  # [batch_size, H, W]
        
        loss = None
        waypoint_loss = None
        semantic_map_mask_loss = None
        next_waypoint_mask_loss = None
        future_map_mask_loss = None
        trajectory_direction_constraint_loss = None
        
        # Compute waypoint loss.
        if self.config.pred_waypoint and waypoints is not None and predicted_waypoints is not None:
            assert len(torch.where(labels == WAYPOINT_LABEL_TOKEN)[0]) == waypoints.shape[0]
            if self.use_angle_and_norm_loss:
                waypoint_loss = self.waypoint_loss_scale * self.waypoints_loss_func(predicted_waypoints[:, 3], waypoints[:, 3])
                angle_loss = self.waypoint_loss_scale * self.angle_loss_func(predicted_waypoints[:, :3], waypoints[:, :3])
                waypoint_loss = waypoint_loss + angle_loss
            else:
                waypoint_loss = self.waypoint_loss_scale * self.waypoints_loss_func(predicted_waypoints, waypoints)

        # Compute semantic-map mask loss.
        if self.config.pred_map_mask and semantic_map_masks is not None and predicted_semantic_map_masks is not None:
            num_classes = self.config.num_semantic_map_mask_classes
            
            # Flatten spatial dimensions for cross-entropy.
            predicted_logits = predicted_semantic_map_masks.view(-1, num_classes)  # [batch_size * H * W, num_classes]
            labels_flat = semantic_map_masks.view(-1)  # [batch_size * H * W]
            
            loss_fct = CrossEntropyLoss(weight=self.semantic_map_mask_class_weights_tensor, ignore_index=-100)
            # print(self.semantic_map_mask_class_weights_tensor)
            semantic_map_mask_loss = self.semantic_map_mask_loss_scale * loss_fct(predicted_logits, labels_flat)
            
        # Compute next-waypoint mask loss.
        if self.config.pred_next_waypoint_mask and next_waypoint_masks is not None and predicted_next_waypoint_masks is not None:
            num_classes = 2
            predicted_logits = predicted_next_waypoint_masks.view(-1, num_classes)  # [batch_size * H * W, 2]
            labels_flat = next_waypoint_masks.view(-1)  # [batch_size * H * W]
            
            loss_fct = CrossEntropyLoss(weight=self.next_waypoint_mask_class_weights_tensor, ignore_index=-100)
            next_waypoint_mask_loss = self.next_waypoint_mask_loss_scale * loss_fct(predicted_logits, labels_flat)
        
        # Compute future-map mask loss.
        if self.config.pred_future_map_mask and future_map_masks is not None and predicted_future_map_masks is not None:
            num_classes = self.config.num_semantic_map_mask_classes
            predicted_logits_future = predicted_future_map_masks.view(-1, num_classes)  # [batch_size * H * W, num_classes]
            labels_flat_future = future_map_masks.view(-1)  # [batch_size * H * W]
            
            loss_fct_future = CrossEntropyLoss(weight=self.semantic_map_mask_class_weights_tensor, ignore_index=-100)
            future_map_mask_loss = self.semantic_map_mask_loss_scale * loss_fct_future(predicted_logits_future, labels_flat_future)
        # Compute trajectory-direction constraint loss.
        if self.config.use_trajectory_direction_constraint and self.config.pred_next_waypoint_mask and \
           next_waypoint_masks is not None and predicted_next_waypoint_masks is not None:
            pred_mask = torch.argmax(predicted_next_waypoint_masks, dim=-1)
            pred_trajectory_mask = (pred_mask == 1).float()
            B, H, W = pred_trajectory_mask.shape
            device = pred_trajectory_mask.device
            
            map_direction = compute_tangent_direction_at_center_from_mask_batch(pred_trajectory_mask)
            map_direction_map_frame = torch.stack([map_direction[:, 0], -map_direction[:, 1]], dim=1)
            map_norm = torch.norm(map_direction_map_frame, dim=1, keepdim=True) + 1e-6
            map_direction_normalized = map_direction_map_frame / map_norm

            model_direction_traj = waypoints[:, :2]
            model_norm_2d = torch.norm(model_direction_traj, dim=1, keepdim=True) + 1e-6
            model_direction_traj = model_direction_traj / model_norm_2d
            model_direction_map = torch.stack(
                [model_direction_traj[:, 1], model_direction_traj[:, 0]],
                dim=1
            )
            model_direction_map_norm = torch.norm(model_direction_map, dim=1, keepdim=True) + 1e-6
            model_direction_map = model_direction_map / model_direction_map_norm
            
            map_direction_normalized = map_direction_normalized.to(model_direction_map.dtype)
            trajectory_direction_constraint_loss = self.config.trajectory_direction_constraint_loss_scale * self.angle_loss_func(
                model_direction_map, map_direction_normalized
            )
        
        
        # Combine enabled losses.
        loss_components = []
        if waypoint_loss is not None:
            loss_components.append(waypoint_loss)
        if semantic_map_mask_loss is not None:
            loss_components.append(semantic_map_mask_loss)
        if next_waypoint_mask_loss is not None:
            loss_components.append(next_waypoint_mask_loss)
        if future_map_mask_loss is not None:
            loss_components.append(future_map_mask_loss)
        if trajectory_direction_constraint_loss is not None:
            loss_components.append(trajectory_direction_constraint_loss)
        
        if len(loss_components) > 0:
            loss = sum(loss_components) 
        if self.training:
            with torch.no_grad():
                is_rank0 = True
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    try:
                        is_rank0 = torch.distributed.get_rank() == 0
                    except Exception:
                        is_rank0 = True
                if is_rank0 and wandb is not None and getattr(wandb, "run", None) is not None:
                    try:
                        log_dict = {}

                        if waypoint_loss is not None:
                            log_dict["train/waypoint_loss"] = waypoint_loss.item()
                        if semantic_map_mask_loss is not None:
                            log_dict["train/semantic_map_mask_loss"] = semantic_map_mask_loss.item()
                        if next_waypoint_mask_loss is not None:
                            log_dict["train/next_waypoint_mask_loss"] = next_waypoint_mask_loss.item()
                        if future_map_mask_loss is not None:
                            log_dict["train/future_map_mask_loss"] = future_map_mask_loss.item()
                        if trajectory_direction_constraint_loss is not None:
                            log_dict["train/trajectory_direction_constraint_loss"] = trajectory_direction_constraint_loss.item()
                        
                        wandb.log(log_dict)
                        
                        if self.config.pred_map_mask and predicted_semantic_map_mask_categories is not None:
                            if self._tb_step % 200 == 0:
                                try:
                                    vis_image = self.visualize_semantic_map_mask(predicted_semantic_map_mask_categories)
                                    vis_img = vis_image[0].detach().cpu().numpy()
                                    
                                    if vis_img.dtype != np.uint8:
                                        vis_img = vis_img.astype(np.uint8)
                                    
                                    wandb.log({
                                        "train/pred_semantic_map_mask": wandb.Image(
                                            vis_img,
                                            caption=f"Predicted Semantic Map Mask (step {self._tb_step})"
                                        ),
                                    })
                                    
                                    if semantic_map_masks is not None:
                                        semantic_map_masks_for_vis = semantic_map_masks.clone()
                                        semantic_map_masks_for_vis[semantic_map_masks_for_vis == -100] = 20
                                        gt_vis_image = self.visualize_semantic_map_mask(semantic_map_masks_for_vis)
                                        gt_vis_img = gt_vis_image[0].detach().cpu().numpy()
                                        if gt_vis_img.dtype != np.uint8:
                                            gt_vis_img = gt_vis_img.astype(np.uint8)
                                        wandb.log({
                                            "train/label_semantic_map_mask": wandb.Image(
                                                gt_vis_img,
                                                caption=f"Ground Truth Semantic Map Mask (step {self._tb_step})"
                                            ),
                                        })
                                except Exception as e:
                                    print(f"Warning: Failed to log mask visualization: {e}")
                        if self.config.pred_future_map_mask and predicted_future_map_mask_categories is not None:
                            if self._tb_step % 200 == 0:
                                try:
                                    vis_image = self.visualize_semantic_map_mask(predicted_future_map_mask_categories)
                                    vis_img = vis_image[0].detach().cpu().numpy()
                                    
                                    if vis_img.dtype != np.uint8:
                                        vis_img = vis_img.astype(np.uint8)
                                    
                                    wandb.log({
                                        "train/pred_future_map_mask": wandb.Image(
                                            vis_img,
                                            caption=f"Predicted Future Map Mask (step {self._tb_step})"
                                        ),
                                    })
                                    
                                    if future_map_masks is not None:
                                        future_map_masks_for_vis = future_map_masks.clone()
                                        future_map_masks_for_vis[future_map_masks_for_vis == -100] = 20
                                        gt_vis_image = self.visualize_semantic_map_mask(future_map_masks_for_vis)
                                        gt_vis_img = gt_vis_image[0].detach().cpu().numpy()
                                        if gt_vis_img.dtype != np.uint8:
                                            gt_vis_img = gt_vis_img.astype(np.uint8)
                                        wandb.log({
                                            "train/label_future_map_mask": wandb.Image(
                                                gt_vis_img,
                                                caption=f"Ground Truth Future Map Mask (step {self._tb_step})"
                                            ),
                                        })
                                except Exception as e:
                                    print(f"Warning: Failed to log future map mask visualization: {e}")
                        if self.config.pred_next_waypoint_mask and predicted_next_waypoint_mask_categories is not None:
                            if self._tb_step % 200 == 0:
                                try:
                                    if not hasattr(self, '_next_waypoint_mask_color_lut'):
                                        self._load_next_waypoint_mask_color_mapping()
                                    
                                    vis_image = self.visualize_next_waypoint_mask(predicted_next_waypoint_mask_categories)
                                    vis_img = vis_image[0].detach().cpu().numpy()
                                    
                                    if vis_img.dtype != np.uint8:
                                        vis_img = vis_img.astype(np.uint8)
                                    
                                    wandb.log({
                                        "train/pred_next_waypoint_mask": wandb.Image(
                                            vis_img,
                                            caption=f"Predicted Next Waypoint Mask (step {self._tb_step})"
                                        ),
                                    })
                                    
                                    if next_waypoint_masks is not None:
                                        next_waypoint_masks_for_vis = next_waypoint_masks.clone()
                                        next_waypoint_masks_for_vis[next_waypoint_masks_for_vis == -100] = 0
                                        gt_vis_image = self.visualize_next_waypoint_mask(next_waypoint_masks_for_vis)
                                        gt_vis_img = gt_vis_image[0].detach().cpu().numpy()
                                        if gt_vis_img.dtype != np.uint8:
                                            gt_vis_img = gt_vis_img.astype(np.uint8)
                                        wandb.log({
                                            "train/label_next_waypoint_mask": wandb.Image(
                                                gt_vis_img,
                                                caption=f"Ground Truth Next Waypoint Mask (step {self._tb_step})"
                                            ),
                                        })
                                except Exception as e:
                                    print(f"Warning: Failed to log next waypoint mask visualization: {e}")
                        
                    except Exception:
                        pass
                self._tb_step += 1
        if return_waypoints:
            return loss, predicted_waypoints
        
        if not return_dict:
            output = (waypoints_feat,) + outputs[1:]
            return (loss,) + output if loss is not None else output
        
        return CausalLMOutputWithPastUAVMulLoss(
            loss=loss,
        )

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        if past_key_values:
            input_ids = input_ids[:, -1:]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update(
            {
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
                "images": kwargs.get("images", None),
            }
        )
        return model_inputs

AutoConfig.register("llava", LlavaConfig)
AutoModelForCausalLM.register(LlavaConfig, LlavaLlamaAttForCausalLM)
