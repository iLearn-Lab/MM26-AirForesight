import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import tqdm

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from typing import Dict, List
import math
from scipy.spatial.transform import Rotation as R

sys.path.append(str(Path(str(os.getcwd())).resolve()))
from assist import Assist
from env_uav import AirVLNENV

from src.common.param import args, data_args, model_args
from src.model_wrapper.base_model import BaseModelWrapper
from src.model_wrapper.travel_llm import TravelModelWrapper
from src.vlnce_src.closeloop_util import (
    BatchIterator,
    CheckPort,
    EvalBatchState,
    initialize_env_eval,
    is_dist_avail_and_initialized,
    setup,
)
from utils.logger import logger
from utils.utils import *

from groundingdino.util.inference import Model
GDINO_CHECKPOINT_PATH = "./src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth"
GDINO_CONFIG_PATH = "./src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"

def load_object_description(object_name_json_path):
    object_desc_dict = dict()
    with open(object_name_json_path, 'r') as f:
        file = json.load(f)
        for item in file:
            object_desc_dict[item['object_name']] = item['object_desc']
    return object_desc_dict

# 四元数转换成欧拉角
def to_eularian_angles(q):
    x, y, z, w = q
    ysqr = y * y
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + ysqr)
    roll = math.atan2(t0, t1)
    t2 = +2.0 * (w * y - z * x)
    if t2 > 1.0:
        t2 = 1
    if t2 < -1.0:
        t2 = -1.0
    pitch = math.asin(t2)
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (ysqr + z * z)
    yaw = math.atan2(t3, t4)
    return (pitch, roll, yaw)


# 欧拉角转换成旋转角
def euler_to_rotation_matrix(e):
    rotation = R.from_euler("xyz", e, degrees=False)
    return rotation.as_matrix()


class TestDataset(Dataset):
    RGB_FOLDER = ["frontcamera", "leftcamera", "rightcamera", "rearcamera", "downcamera"]

    def __init__(
        self,
        batch_size=8,
        dataset_path=None,
        save_path=None,
        eval_json_path=None,
        object_name_json_path=None,
        client_id=None,
        total_clients=None
    ):
        self.batch_size = batch_size
        self.dataset_path = dataset_path
        self.eval_json_path = eval_json_path
        self.object_name_json_path = object_name_json_path

        self.full_data_dict = json.load(open(eval_json_path, "r"))
        self.filter_data_dict = []
        # print(f"full_data_dict: {len(self.full_data_dict)}")

        for item in self.full_data_dict:
            # import ipdb;ipdb.set_trace()
            traj_name = item["json"].split("/")[-2]
            output_dir = os.path.join(save_path, traj_name)
            # print(output_dir)
            
            frame_num = item["frame"]-1

            all_files_exist = True
            for idx in range(6):  # We expect 6 waypoints
                save_idx = frame_num + idx
                output_path = os.path.join(output_dir, "log", str(save_idx).zfill(6) + ".json")
                # print(output_path)
                if not os.path.exists(output_path):
                    # print(output_path)
                    all_files_exist = False
                    break
            
            if not all_files_exist:
                self.filter_data_dict.append(item)
        
        total_items = len(self.filter_data_dict)
        items_per_client = total_items // total_clients
        start_idx = client_id * items_per_client
        end_idx = (client_id + 1) * items_per_client if client_id < total_clients - 1 else total_items

        self.filter_data_dict = self.filter_data_dict[start_idx:end_idx]



    def __len__(self):
        return len(self.filter_data_dict)

    def __getitem__(self, i):
        infos = self.filter_data_dict[i]
        traj_dir = os.path.join(self.dataset_path, *infos["json"].split("/")[:-1])
        # path of merge_data.json
        merged_json_path = os.path.join(self.dataset_path, infos["json"])
        frame_num = infos["frame"]

        with open(merged_json_path, "r") as f:
            try:
                merged_data = json.load(f)
            except Exception as e:
                print(merged_json_path)
                print(f"JSON 格式错误: {e}")
            trajectory = merged_data["trajectory_raw_detailed"]

        # import ipdb;ipdb.set_trace()
        mark_json_path = merged_json_path.replace("merged_data.json", "mark.json")
        with open(mark_json_path, "r") as f:
            try:
                mark_json = json.load(f)
            except Exception as e:
                print(mark_json_path)
                print(f"JSON 格式错误: {e}")
            asset_name = mark_json["object_name"]
            
            object_position = mark_json["target"]["position"]
            

        object_desc_dict = load_object_description(self.object_name_json_path)
        object_name = object_desc_dict.get(asset_name.replace("AA", ""))
        # 读取指令
        instruction = merged_data["conversations"][0]["value"]
        
        # 获取instruction_info
        instruction_path = os.path.join(traj_dir, 'instruction_info.json')
        with open(instruction_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
            instruction_info = data['surroundings']

        # 获取从0到frame_num的所有帧数据
        frames_data = []
        log_dir = os.path.join(traj_dir, "log")
        log_json_files = sorted(os.listdir(log_dir))
        
        # 收集从0到frame_num的所有帧
        image_names = sorted(os.listdir(os.path.join(traj_dir,"frontcamera")))
        for frame_idx in range(frame_num):
            if frame_idx >= len(log_json_files):
                break
                
            frame_data = {}
            # 传感器info等
            log_json_name = log_json_files[frame_idx]
            log_json_path = os.path.join(log_dir, log_json_name)
            with open(log_json_path, "r") as f:
                log_json = json.load(f)
            frame_data["sensors"] = log_json["sensors"]
            frame_data["sensors"]["imu"] = {}

            ## 利用orientation计算rotation
            start_eular = to_eularian_angles(frame_data["sensors"]["state"]["orientation"])
            rot = euler_to_rotation_matrix(start_eular)
            frame_data["sensors"]["imu"]["rotation"] = rot
            
            # 为每一帧加入指令
            frame_data["instruction"] = instruction
            
            # RGB depth图像
            rgb_list = []
            depth_list = []
            for rgb_folder_name in self.RGB_FOLDER:
                rgb_path = os.path.join(traj_dir, rgb_folder_name, image_names[frame_idx])
                rgb_list.append(np.array(Image.open(rgb_path).convert("RGB")))

                depth_path = os.path.join(traj_dir, f"{rgb_folder_name}_depth", image_names[frame_idx])
                depth_list.append(np.array(Image.open(depth_path)).astype(np.float32))
            frame_data["rgb"] = rgb_list
            frame_data["depth"] = depth_list
            frame_data["trajectory_dir"] = traj_dir
            frame_data["frame"] = frame_num-1
            
            frames_data.append(frame_data)
        
        return {
            "frames": frames_data,
            "object_position": object_position,
            "object_name": object_name,
            "traj":trajectory,
            "instruction_info": instruction_info

        }
    
    def collate_fn(self, batch_data):
        """
        将单个样本组合成batch
        
        Args:
            batch_data: 列表，包含batch_size个__getitem__返回的数据
            
        Returns:
            episodes: list[list[dict]]，第一维是batch_size，第二维是轨迹（从0到frame_num帧）
            target_positions: list[list]，第一维是batch_size，第二维是目标位置坐标
            object_infos: list[str]
            trajs: list[list]
        """
        episodes = []
        target_positions = []
        trajs = []
        object_infos = []
        instruction_infos = []

        for data in batch_data:
            # 提取目标位置
            position = data["object_position"]
            target_positions.append(position)

            object_infos.append(data["object_name"])

            trajs.append(data["traj"])
            
            # 将所有帧数据作为episode的一部分
            episodes.append(data["frames"])

            instruction_infos.append(data["instruction_info"])
        
        return {
            "episodes": episodes,  # list[list[dict]]
            "target_positions": target_positions,  # list[list]
            "object_infos": object_infos,
            "trajs":trajs,
            "instruction_infos": instruction_infos
        }
    
    def get_dataloader(self):
        return DataLoader(
            self,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.collate_fn,
            num_workers=4,
        )

def save_results(refined_waypoints, episodes, eval_save_dir):
    
    # 存决策的几步, refined_waypoints：list[list]
    
    for batch_idx, waypoints_list in enumerate(refined_waypoints):
        test_traj_dir = episodes[batch_idx][-1]["trajectory_dir"]
        map_name = test_traj_dir.split("/")[-2]
        traj_name = test_traj_dir.split("/")[-1]

        output_dir = os.path.join(eval_save_dir, traj_name)
        os.makedirs(output_dir, exist_ok=True)

        output_log_dir = os.path.join(output_dir, "log")
        os.makedirs(output_log_dir, exist_ok=True)
        
        ## 记录ori_info
        with open(os.path.join(output_dir, "ori_info.json"), "w") as f:
            json.dump({"ori_traj_dir": test_traj_dir}, f)

        start_idx = episodes[batch_idx][-1]["frame"]

        for idx, waypoint in enumerate(waypoints_list[0:6]):
            save_idx = start_idx + idx
            output_path = os.path.join(output_log_dir, str(save_idx).zfill(6) + ".json")
            info = {
                "frame": save_idx, 
                "sensors": {
                    "state": {
                        "position": list(waypoint)
                    }
                }
            }
            # print(output_path)
            with open(output_path, 'w') as f:
                json.dump(info, f, indent=2)



def eval(model_wrapper: BaseModelWrapper, assist: Assist, grounding_dino_model, eval_save_dir, dataset,client_id):
    model_wrapper.eval()
    
    with torch.no_grad():
        dataloader = dataset.get_dataloader()
        total_items = len(dataset)
        print(f"共有{total_items}条数据待处理")
        if client_id==0:
            pbar = tqdm.tqdm(total=total_items)
        else:
            pbar = None

        all_records = []

        for i, data in enumerate(dataloader):
            
            assist_notices = assist.get_assist_notice(data["episodes"], data["trajs"], data["object_infos"], data["target_positions"])

            inputs, rot_to_targets = model_wrapper.prepare_inputs(
                data["episodes"], 
                data["target_positions"],
                assist_notices = None if assist_notices is None else assist_notices
                )

            # import ipdb;ipdb.set_trace()
            # refined_waypoints, prob_actions = model_wrapper.run(
            #     inputs=inputs, episodes=data["episodes"], rot_to_targets=rot_to_targets
            # ) # list[list]
            refined_waypoints = model_wrapper.run(
                inputs=inputs, episodes=data["episodes"], rot_to_targets=rot_to_targets
            ) # list[list]
            # import ipdb;ipdb.set_trace()

            # 6个点全部需要保存
            if eval_save_dir:
                save_results(refined_waypoints, data["episodes"], eval_save_dir)

            if client_id==0:
                print("处理完一个batch")
                pbar.update(n=min(dataset.batch_size, total_items - i * dataset.batch_size))
                
        try:
            pbar.close()
        except:
            pass


if __name__ == "__main__":

    eval_save_path = args.eval_save_path
    eval_json_path = args.eval_json_path
    object_name_json_path = args.object_name_json_path
    dataset_path = args.dataset_path
    client_id = args.client_id
    total_clients = args.total_clients
    batch_size=args.batchSize
    gpu_id=args.gpu_id

    if not os.path.exists(eval_save_path):
        os.makedirs(eval_save_path)

    setup()

    assert CheckPort(), "error port"

    dataset = TestDataset(
        batch_size=batch_size,
        dataset_path=dataset_path,
        eval_json_path=eval_json_path,
        object_name_json_path=object_name_json_path,
        save_path = eval_save_path,
        client_id = client_id,
        total_clients = total_clients
    )
    

    # import ipdb; ipdb.set_trace()
    model_wrapper = TravelModelWrapper(model_args=model_args, data_args=data_args)

    # grounding_dino模型
    grounding_dino_model = Model(GDINO_CONFIG_PATH, GDINO_CHECKPOINT_PATH)

    assist = Assist(always_help=args.always_help, use_gt=args.use_gt)

    print("Assist setting: always_help --", args.always_help, "    use_gt --", args.use_gt)

    eval(model_wrapper=model_wrapper, assist=assist, grounding_dino_model = grounding_dino_model, eval_save_dir=eval_save_path, dataset = dataset, client_id = client_id)

