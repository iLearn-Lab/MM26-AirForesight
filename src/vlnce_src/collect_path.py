# --- collect的时候以路径为单位进行采集 ---

import os
from pathlib import Path
import sys
import time
import json
import shutil
import random

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import tqdm

sys.path.append(str(Path(str(os.getcwd())).resolve()))
from utils.logger import logger
from utils.utils import *
from src.common.param import args, model_args, data_args
from env_uav import AirVLNENV
from assist import Assist
from src.vlnce_src.closeloop_util import EvalBatchState, BatchIterator, setup, CheckPort, initialize_env_eval, is_dist_avail_and_initialized

def collect(eval_env: AirVLNENV, eval_save_dir, assist: Assist):
    
    with torch.no_grad():
        dataset = BatchIterator(eval_env)
        end_iter = len(dataset)
        pbar = tqdm.tqdm(total=end_iter)

        while True:
            env_batchs = eval_env.next_minibatch()
            if env_batchs is None:
                break
            batch_state = EvalBatchState(batch_size=eval_env.batch_size, env_batchs=env_batchs, env=eval_env, assist=assist)
            
            # 记录每个batch是否已经结束
            flag_list=[False]*eval_env.batch_size

            pbar.update(n=eval_env.batch_size)
            
            for t in range(int(args.maxWaypoints) + 1):
                logger.info('Step: {} \t Completed: {} / {}'.format(t, int(eval_env.index_data)-int(eval_env.batch_size), end_iter))
                
                # TODO：修改判断终止逻辑
                # import ipdb; ipdb.set_trace()
                
                for batch_idx in range(eval_env.batch_size):
                    # dones只由步数控制，不受其他因素的影响
                    if not flag_list[batch_idx]: # 如果该batch未结束，则将dones重置为False
                        batch_state.dones[batch_idx] = False
                        batch_state.success[batch_idx] = False
                        batch_state.oracle_success[batch_idx] = False
                    if len(batch_state.episodes[batch_idx]) >= len(batch_state.episodes[batch_idx][0]['teacher_action']):
                        # import ipdb; ipdb.set_trace()
                        batch_state.dones[batch_idx] = True
                        flag_list[batch_idx] = True
                        # batch_state.envs_to_pause.append(batch_idx)

                is_terminate = batch_state.check_batch_termination(t)
                if is_terminate:
                    break
                
                refined_waypoints = []
                # import ipdb; ipdb.set_trace()
                for batch_idx in range(len(batch_state.episodes)):
                    teacher_actions = batch_state.episodes[batch_idx][-1]['teacher_action']
                    # 0时刻输入[0]
                    # if t==0:
                    #     if len(teacher_actions) > 1:
                    #         first_waypoint = np.array(teacher_actions[0])
                    #         second_waypoint = np.array(teacher_actions[1])
                    #         direction = second_waypoint - first_waypoint
                    #         if np.linalg.norm(direction) > 1e-6:
                    #             opposite_waypoint = (first_waypoint - direction).tolist()
                    #             refined_waypoints.append([opposite_waypoint, teacher_actions[0]])
                    #         else:
                    #             refined_waypoints.append([teacher_actions[0]])
                    #     else:
                    #         refined_waypoints.append([teacher_actions[0]])
                    # else:
                        # 0,6,11时刻输入[1：6] [6:11] [11:16]
                    start_idx = t * 5 + 1
                    end_idx = t * 5 + 6
                    if start_idx >= len(teacher_actions):
                        refined_waypoints.append([teacher_actions[-1]])
                    else:
                        refined_waypoints.append(teacher_actions[start_idx:end_idx])
                
                # import ipdb; ipdb.set_trace()
                eval_env.makeActions(refined_waypoints)
                outputs = eval_env.get_obs()
                batch_state.update_from_env_output(outputs)
                # if t==0:
                #     #删除第一个元素
                #     for batch_idx in range(len(batch_state.episodes)):
                #         batch_state.episodes[batch_idx] = batch_state.episodes[batch_idx][2:]
                
                # batch_state.update_metric()
                
        try:
            pbar.close()
        except:
            pass


if __name__ == "__main__":
    
    eval_save_path = args.eval_save_path
    eval_json_path = args.eval_json_path
    dataset_path = args.dataset_path
    client_id = args.client_id
    total_clients = args.total_clients

    if not os.path.exists(eval_save_path):
        os.makedirs(eval_save_path)
    
    setup()

    assert CheckPort(), 'error port'

    eval_env = initialize_env_eval(
        dataset_path=dataset_path,
        save_path=eval_save_path,
        eval_json_path=eval_json_path,
        client_id=client_id,
        total_clients=total_clients,
    )

    if is_dist_avail_and_initialized():
        torch.distributed.destroy_process_group()

    args.DistributedDataParallel = False

    assist = Assist(always_help=args.always_help, use_gt=args.use_gt)

    print("Assist setting: always_help --", args.always_help, "    use_gt --", args.use_gt)

    collect(
         eval_env=eval_env,
         eval_save_dir=eval_save_path,
         assist=assist,
         )
    
    eval_env.delete_VectorEnvUtil()
