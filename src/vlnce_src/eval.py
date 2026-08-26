import os
from pathlib import Path
import sys
import time
import json
import shutil
import random
from dataclasses import asdict

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import tqdm

sys.path.append(str(Path(str(os.getcwd())).resolve()))
sys.path.append(str(Path(__file__).resolve().parents[2] / 'Model' / 'LLaMA-UAV'))
from utils.logger import logger
from utils.utils import *
from src.model_wrapper.travel_llm import TravelModelWrapper
from src.model_wrapper.base_model import BaseModelWrapper
from src.common.param import args, model_args, data_args
from env_uav import AirVLNENV
from assist import Assist
from src.vlnce_src.closeloop_util import EvalBatchState, BatchIterator, setup, CheckPort, initialize_env_eval, is_dist_avail_and_initialized

def eval(model_wrapper: BaseModelWrapper, assist: Assist, eval_env: AirVLNENV, eval_save_dir):
    model_wrapper.eval()
    
    with torch.no_grad():
        dataset = BatchIterator(eval_env)
        end_iter = len(dataset)
        pbar = tqdm.tqdm(total=end_iter)

        while True:
            env_batchs = eval_env.next_minibatch()
            if env_batchs is None:
                break
            batch_state = EvalBatchState(batch_size=eval_env.batch_size, env_batchs=env_batchs, env=eval_env, assist=assist)

            pbar.update(n=eval_env.batch_size)
            
            inputs, rot_to_targets = model_wrapper.prepare_inputs(batch_state.episodes, batch_state.target_positions)

            for t in range(int(args.maxWaypoints) + 1):
                logger.info('Step: {} \t Completed: {} / {}'.format(t, int(eval_env.index_data)-int(eval_env.batch_size), end_iter))

                is_terminate = batch_state.check_batch_termination(t)
                if is_terminate:
                    break
                
                refined_waypoints = model_wrapper.run(inputs=inputs, episodes=batch_state.episodes, rot_to_targets=rot_to_targets, step_idx=t)
                # refined_waypoints: list, each item is a tuple of (7,3) 实际上只执行了[0:5]个waypoints
                eval_env.makeActions(refined_waypoints) 
                outputs = eval_env.get_obs()
                # len(batch_state.episodes)==batch_size, len(batch_state.episodes[batch_idx])==1+5*n个路径点，只有路径点id%5==0时才有rgb等key
                batch_state.update_from_env_output(outputs)
                
                batch_state.predict_dones = model_wrapper.predict_done(batch_state.episodes, batch_state.object_infos)
                
                batch_state.update_metric()
                
                assist_notices = batch_state.get_assist_notices()
                inputs, _ = model_wrapper.prepare_inputs(batch_state.episodes, batch_state.target_positions, assist_notices)

        try:
            pbar.close()
        except:
            pass


def save_eval_params(model_path):
    """保存评估参数到JSON文件"""
    try:
        # 确保目录存在
        if not os.path.exists(model_path):
            os.makedirs(model_path)
        
        # 准备参数字典
        params_dict = {
            'args': {},
            'model_args': asdict(model_args),
            'data_args': asdict(data_args)
        }
        
        # 处理args，只保存可序列化的字段
        args_dict = {}
        for key, value in vars(args).items():
            try:
                # 尝试直接序列化
                if isinstance(value, (str, int, float, bool, type(None))):
                    args_dict[key] = value
                elif isinstance(value, (list, dict)):
                    # 尝试序列化列表和字典
                    json.dumps(value)
                    args_dict[key] = value
                elif isinstance(value, Path):
                    # Path对象转换为字符串
                    args_dict[key] = str(value)
                else:
                    # 其他类型尝试转换为字符串
                    args_dict[key] = str(value)
            except (TypeError, ValueError) as e:
                # 如果无法序列化，转换为字符串
                args_dict[key] = f"<non-serializable: {type(value).__name__}>"
        
        params_dict['args'] = args_dict
        
        # 保存到JSON文件
        params_file = os.path.join(model_path, 'eval_params.json')
        with open(params_file, 'w', encoding='utf-8') as f:
            json.dump(params_dict, f, indent=2, ensure_ascii=False)
        
        logger.info(f"评估参数已保存到: {params_file}")
        print(f"[Info] 评估参数已保存到: {params_file}")
    except Exception as e:
        logger.warning(f"保存评估参数失败: {e}")
        print(f"[Warning] 保存评估参数失败: {e}")


if __name__ == "__main__":
    
    eval_save_path = args.eval_save_path
    eval_json_path = args.eval_json_path
    dataset_path = args.dataset_path
    client_id = args.client_id
    total_clients = args.total_clients

    if not os.path.exists(eval_save_path):
        os.makedirs(eval_save_path)
    
    # 保存评估参数到MODEL_PATH
    if model_args.model_path:
        save_eval_params(model_args.model_path)
    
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
    
    # ------------------------------------------------------------
    # Select attention mechanism based on use_custom_causal_mask parameter
    # ------------------------------------------------------------
    if model_args.use_custom_causal_mask:
        from llamavid.train.llama_attn_monkey_patch import replace_llama_attn_with_common_attn
        replace_llama_attn_with_common_attn()
        logger.info("Using custom causal mask (common attention)")
        print("[Info] Using custom causal mask (common attention)")
    else:
        from llamavid.train.llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
        replace_llama_attn_with_flash_attn()
        logger.info("Using flash attention")
        print("[Info] Using flash attention")
    
    model_wrapper = TravelModelWrapper(model_args=model_args, data_args=data_args)
    
    assist = Assist(always_help=args.always_help, use_gt=args.use_gt)

    print("Assist setting: always_help --", args.always_help, "    use_gt --", args.use_gt)
    
    eval(model_wrapper=model_wrapper,
         assist=assist,
         eval_env=eval_env,
         eval_save_dir=eval_save_path)
    
    eval_env.delete_VectorEnvUtil()
