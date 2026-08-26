# --- collect的时候以路径点为单位进行采集 ---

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
from src.vlnce_src.closeloop_util import CheckPort, initialize_env_eval, setup
from src.vlnce_src.env_uav import DEPTH_FOLDER, RGB_FOLDER, AirVLNENV

from utils.logger import logger
from utils.utils import *

from groundingdino.util.inference import Model
GDINO_CHECKPOINT_PATH = "./src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth"
GDINO_CONFIG_PATH = "./src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"

import airsim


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
            map_name = item["json"].split("/")[-3]
            traj_name = item["json"].split("/")[-2]
            output_dir = os.path.join(save_path, map_name, traj_name)
            # print(output_dir)
            
            frame_num = item["frame"]

            camera_list = ["frontcamera", "frontcamera_depth", "leftcamera", "leftcamera_depth", "rightcamera", "rightcamera_depth", "rearcamera", "rearcamera_depth", "downcamera", "downcamera_depth"]
            for camera_name in camera_list:
                output_path = os.path.join(output_dir, camera_name, str((frame_num-1)*5).zfill(6) + ".png")
                if not os.path.exists(output_path):
                    self.filter_data_dict.append(item)
                    break
            
        total_items = len(self.filter_data_dict)
        items_per_client = total_items // total_clients
        start_idx = client_id * items_per_client
        end_idx = (client_id + 1) * items_per_client if client_id < total_clients - 1 else total_items

        self.filter_data_dict = self.filter_data_dict[start_idx:end_idx]

    def __len__(self):
        return len(self.filter_data_dict)

    def __getitem__(self, i):
        infos = self.filter_data_dict[i]
        map_name = infos["json"].split("/")[-3]
        traj_name = infos["json"].split("/")[-2]
        traj_dir = os.path.join(self.dataset_path, *infos["json"].split("/")[:-1])
        # path of merge_data.json
        merged_json_path = os.path.join(self.dataset_path, infos["json"])
        frame_num = infos["frame"]

        # ---- 获取轨迹数据 ----
        with open(merged_json_path, "r") as f:
            try:
                merged_data = json.load(f)
            except Exception as e:
                print(merged_json_path)
                print(f"JSON 格式错误: {e}")
            # 只保存当前路径点轨迹数据
            trajectory = merged_data["trajectory_raw"][frame_num-1:frame_num]
        # ----------------------

        # ---- 获取目标信息 ----
        mark_json_path = merged_json_path.replace("merged_data.json", "mark.json")
        with open(mark_json_path, "r") as f:
            try:
                mark_json = json.load(f)
            except Exception as e:
                print(mark_json_path)
                print(f"JSON 格式错误: {e}")
            asset_name = mark_json["object_name"]
            
            object_position = mark_json["target"]["position"]
            
            # 目标用不上，可以随便设置一个pose
            obj_pose = airsim.Pose(
                airsim.Vector3r(object_position[0], object_position[1], object_position[2]),
                airsim.Quaternionr(
                    0, 0, 0, 0
                ),
            )
            obj_scale = airsim.Vector3r(0, 0, 0)

        object_desc_dict = load_object_description(self.object_name_json_path)
        object_name = object_desc_dict.get(asset_name.replace("AA", ""))
        object_info = {"pose": obj_pose, "scale": obj_scale, "asset_name": object_name}
        # ----------------------

        # ---- 读取指令 ----
        instruction = merged_data["conversations"][0]["value"]
        # ----------------------
        
        # ---- 获取当前路径点的图像、传感器数据 ----
        # ？图像数据用的上吗
        frames_data = []
        log_dir = os.path.join(traj_dir, "log")
        log_json_files = sorted(os.listdir(log_dir))
        frame_data = {}
        # 传感器info等
        log_json_name = log_json_files[frame_num-1]
        log_json_path = os.path.join(log_dir, log_json_name)
        with open(log_json_path, "r") as f:
            log_json = json.load(f)
        frame_data["sensors"] = log_json["sensors"]
        frame_data["sensors"]["imu"] = {}

        ## 利用orientation计算rotation
        start_eular = to_eularian_angles(frame_data["sensors"]["state"]["orientation"])
        rot = euler_to_rotation_matrix(start_eular)
        frame_data["sensors"]["imu"]["rotation"] = rot
        
        frame_data["trajectory_dir"] = traj_dir
        frame_data["frame"] = frame_num-1
        
        frames_data.append(frame_data)
        
        return {
            "frames": frames_data,
            "object_position": object_position,
            "object_name": object_name,
            "object_info": object_info,
            "trajectory":trajectory,
            "map_name": map_name,
            "traj_name": traj_name,
            "instruction": instruction,
            "trajectory_dir": traj_dir
        }
    
    def collate_fn(self, batch_data):
        """
        将单个样本组合成batch
        
        Args:
            batch_data: 列表，包含batch_size个__getitem__返回的数据
            
        Returns:
            episodes: list[list[dict]]，第一维是batch_size，第二维是轨迹（从0到frame_num帧）
            target_positions: list[list]，第一维是batch_size，第二维是目标位置坐标
            object_names: list[str]
            trajs: list[list]
        """
        episodes = []
        target_positions = []
        object_names = []
        batch = []

        for data in batch_data:
            # 提取目标位置
            position = data["object_position"]
            target_positions.append(position)

            object_names.append(data["object_name"])
            
            # 将当前路径点数据作为episode的一部分
            episodes.append(data["frames"])

            batch_item = {}
            batch_item["map_name"] = data["map_name"]
            batch_item["traj_name"] = data["traj_name"]
            batch_item["trajectory"] = data["trajectory"]
            batch_item["instruction"] = data["instruction"]
            batch_item["trajectory_dir"] = data["trajectory_dir"]
            batch_item["object"] = data["object_info"]
            batch.append(batch_item)
        
        return {
            "episodes": episodes,  # list[list[dict]]
            "target_positions": target_positions,  # list[list]
            "object_names": object_names,
            "batch": batch
        }
    
    def get_dataloader(self):
        return DataLoader(
            self,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.collate_fn,
            num_workers=0,
        )

def save_images(episode, trajectory_dir, frame_num):
    if "rgb" in episode:
        for cid, camera_name in enumerate(RGB_FOLDER):
            image = episode["rgb"][cid]
            image_save_path = os.path.join(trajectory_dir, camera_name, str(frame_num).zfill(6) + ".png")
            cv2.imwrite(image_save_path, image)
            print(f"save image to {image_save_path}")
    if "depth" in episode:
        for cid, camera_name in enumerate(DEPTH_FOLDER):
            image = episode["depth"][cid]
            image_save_path = os.path.join(trajectory_dir, camera_name, str(frame_num).zfill(6) + ".png")
            cv2.imwrite(image_save_path, image)
            print(f"saved depth image to {image_save_path}")
            if 'depth_float' in episode:
                depth_float = episode['depth_float'][cid]
                np.save(os.path.join(trajectory_dir, camera_name, str(frame_num).zfill(6) + '.npy'), depth_float)
            # cv2.imwrite(os.path.join(trajectory_dir, camera_name, str(frame_num).zfill(6) + ".png"), image)

def save_logs(episode, trajectory_dir, frame_num):
    save_dir = os.path.join(trajectory_dir, "log")

    # import ipdb;ipdb.set_trace()
    info = {"frame": frame_num, "sensors": episode["sensors"]}
    with open(os.path.join(save_dir, str(frame_num).zfill(6) + ".json"), "w") as f:
        json.dump(info, f)
            
def save_results(outputs, eval_save_dir, frame_num_list):
    
    # 存路径点
    for batch_idx in range(len(outputs)):
        test_traj_dir = outputs[batch_idx][0][-1]["trajectory_dir"]
        map_name = test_traj_dir.split("/")[-2]
        traj_name = test_traj_dir.split("/")[-1]
        os.makedirs(os.path.join(eval_save_dir, map_name), exist_ok=True)

        output_dir = os.path.join(eval_save_dir, map_name, traj_name)
        os.makedirs(output_dir, exist_ok=True)

        folder_names = ["log"] + RGB_FOLDER + DEPTH_FOLDER
        for folder_name in folder_names:
            os.makedirs(os.path.join(output_dir, folder_name), exist_ok=True)

        for idx in range(len(outputs[batch_idx][0])):
            save_logs(outputs[batch_idx][0][idx], output_dir, frame_num_list[idx]*5)
            save_images(outputs[batch_idx][0][idx], output_dir, frame_num_list[idx]*5)


def eval(eval_env, eval_save_dir, dataset,client_id):
    
    with torch.no_grad():
        dataloader = dataset.get_dataloader()
        total_items = len(dataset)
        print(f"共有{total_items}条数据待处理")
        if client_id==0:
            pbar = tqdm.tqdm(total=total_items)
        else:
            pbar = None

        for i, data in enumerate(dataloader):
            frame_num_list = []
            # import ipdb;ipdb.set_trace()
            for i in range(args.batchSize):
                frame_num_list.append(data["episodes"][i][-1]["frame"])
            eval_env.batch = data["batch"]
            eval_env.VectorEnvUtil.set_batch(data["batch"])
            # 更新仿真环境
            # import ipdb;ipdb.set_trace()
            outputs = eval_env.reset()
            # 存储新的观察结果
            save_results(outputs, eval_save_dir, frame_num_list)
            if client_id==0:
                pbar.update(n=eval_env.batch_size)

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
    
    # 管理环境状态
    eval_env = initialize_env_eval(
        dataset_path=dataset_path,
        save_path=eval_save_path,
        eval_json_path=eval_json_path,
        client_id=client_id,
        total_clients=total_clients,
    )

    eval(eval_env=eval_env, eval_save_dir=eval_save_path, dataset = dataset, client_id = client_id)

    eval_env.delete_VectorEnvUtil()

