import json
import numpy as np
import torch
import os
import cv2
from PIL import Image
from src.model_wrapper.base_model import BaseModelWrapper
from src.model_wrapper.utils.travel_util import *
from src.vlnce_src.dino_monitor_online import DinoMonitor
from src.common.param import args


class TravelModelWrapper(BaseModelWrapper):
    def __init__(self, model_args, data_args):
        self.tokenizer, self.model, self.image_processor = load_model(model_args)
        self.traj_model = load_traj_model(model_args)
        self.model.to(torch.bfloat16)
        self.traj_model.to(dtype=torch.bfloat16, device=self.model.device)
        self.dino_moinitor = None
        self.model_args = model_args
        self.data_args = data_args
        # 获取eval保存路径
        self.eval_save_path = getattr(args, 'eval_save_path', None)
        
        # 获取实际的模型对象（用于调用可视化方法）
        self.actual_model = self.model
        if hasattr(self.model, 'base_model') and hasattr(self.model.base_model, 'model'):
            self.actual_model = self.model.base_model.model

    def prepare_inputs(self, episodes, target_positions, assist_notices=None):
        inputs = []
        rot_to_targets = []
        
        # Get use_history_images from model_args
        use_history_images = getattr(self.model_args, 'use_history_images', False)
        # Get semantic map prediction parameters from model_args
        pred_map_mask = getattr(self.model_args, 'pred_map_mask', False)
        pred_future_map_mask = getattr(self.model_args, 'pred_future_map_mask', False)
        num_semantic_map_token = getattr(self.model_args, 'num_semantic_map_token', 9)
        # Prompt control for map mask / future map mask tokens
        use_mask_prompt = getattr(self.model_args, 'use_mask_prompt', False)

        map_mask_prompt_text = getattr(
            self.model_args,
            'map_mask_prompt_text',
            "First, imagine the current semantic top-down map, and mentally plan the agent's intended trajectory on this map:",
        )
        future_map_mask_prompt_text = getattr(
            self.model_args,
            'future_map_mask_prompt_text',
            "Finally, imagine the future semantic map after executing this planned trajectory:",
        )
        
        for i in range(len(episodes)):
            input_item, rot_to_target = prepare_data_to_inputs(
                episodes=episodes[i],
                tokenizer=self.tokenizer,
                image_processor=self.image_processor,
                data_args=self.data_args,
                target_point=target_positions[i],
                assist_notice=assist_notices[i] if assist_notices is not None else None,
                use_history_images=use_history_images,
                pred_map_mask=pred_map_mask,
                pred_future_map_mask=pred_future_map_mask,
                num_semantic_map_token=num_semantic_map_token,
                use_mask_prompt=use_mask_prompt,
                map_mask_prompt_text=map_mask_prompt_text,
                future_map_mask_prompt_text=future_map_mask_prompt_text,
            )
            inputs.append(input_item)
            rot_to_targets.append(rot_to_target)
        batch = inputs_to_batch(tokenizer=self.tokenizer, instances=inputs)
        inputs_device = {k: v.to(self.model.device) for k, v in batch.items() 
            if 'prompts' not in k and 'images' not in k and 'historys' not in k}
        inputs_device['prompts'] = [item for item in batch['prompts']]
        inputs_device['images'] = [item.to(self.model.device) for item in batch['images']]
        inputs_device['historys'] = [item.to(device=self.model.device, dtype=self.model.dtype) for item in batch['historys']]
        inputs_device['orientations'] = inputs_device['orientations'].to(dtype=self.model.dtype)
        inputs_device['return_waypoints'] = True
        inputs_device['use_cache'] = False
        
        return inputs_device, rot_to_targets

    def run_llm_model(self, inputs, episodes=None, step_idx=0):

        model_output = self.model(**inputs)
        
        # 处理返回值：可能是字典（包含waypoints和语义地图mask）或tensor（只有waypoints）
        if isinstance(model_output, dict):
            waypoints_llm = model_output['waypoints'].cpu().to(dtype=torch.float32).numpy()
        else:
            # 兼容旧版本：直接返回waypoints tensor
            waypoints_llm = model_output.cpu().to(dtype=torch.float32).numpy()
        
        waypoints_llm_new = []
        for waypoint in waypoints_llm:
            waypoint_new = waypoint[:3] / (1e-6 + np.linalg.norm(waypoint[:3])) * waypoint[3]
            waypoints_llm_new.append(waypoint_new)
        return np.array(waypoints_llm_new)
    
    def run_traj_model(self, episodes, waypoints_llm_new, rot_to_targets):
        inputs = prepare_data_to_traj_model(episodes, waypoints_llm_new, self.image_processor, rot_to_targets)
        waypoints_traj = self.traj_model(inputs, None)
        refined_waypoints = waypoints_traj.cpu().to(dtype=torch.float32).numpy()
        refined_waypoints = transform_to_world(refined_waypoints, episodes)
        return refined_waypoints
    
    def eval(self):
        self.model.eval()
        self.traj_model.eval()
        
    def run(self, inputs, episodes, rot_to_targets, step_idx=0):
        waypoints_llm_new = self.run_llm_model(inputs, episodes=episodes, step_idx=step_idx)
        refined_waypoints = self.run_traj_model(episodes, waypoints_llm_new, rot_to_targets)
        return refined_waypoints
    
    def predict_done(self, episodes, object_infos):
        prediction_dones = []
        if self.dino_moinitor is None:
            self.dino_moinitor = DinoMonitor.get_instance()
        for i in range(len(episodes)):
            prediction_done = self.dino_moinitor.get_dino_results(episodes[i], object_infos[i])
            prediction_dones.append(prediction_done)
        return prediction_dones
        

    