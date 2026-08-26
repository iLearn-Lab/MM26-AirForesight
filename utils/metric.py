import os
import json
import numpy as np
import re
import tqdm
import argparse
import logging


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] - %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)

def sort_key(filename):
    """Sort function for filenames based on the numeric part."""
    return int(re.search(r'\d+', filename).group())


def load_json(file_path):
    """Load a JSON file."""
    with open(file_path, 'r') as f:
        return json.load(f)


def calculate_ne(path, dirs, success_dirs):
    """Calculate the NE (Normalized Error) between predicted and oracle trajectories."""
    ne_list = []
    
    for traj_dir in tqdm.tqdm(dirs, desc='Calculating NE'):
        log_dir = os.path.join(path, traj_dir, 'log')
        logs = sorted(os.listdir(log_dir), key=sort_key)

        last_log_data = load_json(os.path.join(log_dir, logs[-1]))
        last_point = np.array(last_log_data["sensors"]['state']['position'])

        ori_info = load_json(os.path.join(path, traj_dir, 'ori_info.json'))
        ori_data = load_json(os.path.join(ori_info['ori_traj_dir'], 'merged_data.json'))['trajectory_raw_detailed']
        ori_last_point = np.array(ori_data[-1]['position'])

        ne = np.linalg.norm(ori_last_point - last_point)
        ne_list.append(ne)

    avg_ne = np.mean(np.array(ne_list))
    logging.info(f"Average Normalized Error (NE): {avg_ne:.2f}")


def calculate_spl(path, dirs, success_dirs):
    """Calculate the SPL (Success Path Length) based on predicted and oracle trajectories."""
    spl_list = []

    for traj_dir in tqdm.tqdm(dirs, desc='Calculating SPL'):
        if traj_dir not in success_dirs:
            spl_list.append(0)
            continue

        log_dir = os.path.join(path, traj_dir, 'log')
        logs = sorted(os.listdir(log_dir), key=sort_key)

        pred_length = 0
        pre_point = None
        for log in logs:
            log_data = load_json(os.path.join(log_dir, log))
            point = np.array(log_data["sensors"]['state']['position'])
            if pre_point is not None:
                pred_length += np.linalg.norm(pre_point - point)
            pre_point = point

        ori_info = load_json(os.path.join(path, traj_dir, 'ori_info.json'))
        ori_data = load_json(os.path.join(ori_info['ori_traj_dir'], 'merged_data.json'))['trajectory_raw_detailed']

        path_length = 0
        for i in range(len(ori_data) - 1):
            p1 = np.array(ori_data[i]['position'])
            p2 = np.array(ori_data[i + 1]['position'])
            path_length += np.linalg.norm(p2 - p1)
        path_length -= 20  

        spl = path_length / max(path_length, pred_length)
        spl = max(spl, 0) 
        spl_list.append(spl)

    avg_spl = np.mean(np.array(spl_list)) * 100
    logging.info(f"Average Success Path Length (SPL): {avg_spl:.2f}%")


def split_data(path, path_type, domain_filter=None):
    """Split the dataset into different categories based on the path type.
    
    Args:
        path: The root directory path.
        path_type: The difficulty type ('full', 'easy', 'hard').
        domain_filter: Optional domain filter ('unseen_scene', 'unseen_object', 'seen').
    """
    dirs = os.listdir(path)
    return_dirs = []

    unseen_scenes = ['Carla_Town03', 'ModularPark']
    
    for traj_dir in tqdm.tqdm(dirs, desc='Splitting data'):
        if 'record' in traj_dir or 'dino' in traj_dir:
            continue

        ori_info = load_json(os.path.join(path, traj_dir, 'ori_info.json'))
        ori_data = load_json(os.path.join(ori_info['ori_traj_dir'], 'merged_data.json'))['trajectory_raw_detailed']

        path_length = sum(np.linalg.norm(np.array(ori_data[i + 1]['position']) - np.array(ori_data[i]['position'])) for i in range(len(ori_data) - 1))
        is_unseen_scene = any(scene in ori_info['ori_traj_dir'] for scene in unseen_scenes)

        if domain_filter == 'unseen_scene' and not is_unseen_scene:
            continue
        elif domain_filter == 'unseen_object' and is_unseen_scene:
            continue
        elif domain_filter == 'seen' and is_unseen_scene:
            continue

        if path_type == 'full':
            return_dirs.append(traj_dir)
        elif path_type == 'easy' and path_length <= 250:
            return_dirs.append(traj_dir)
        elif path_type == 'hard' and path_length > 250:
            return_dirs.append(traj_dir)
    
    return return_dirs



def analyze_results(root_dir, analysis_list, path_type_list, domain_filter_list=None):
    """Main function to analyze the results for different analysis types and path types."""
    for analysis_item in analysis_list:
        analysis_path = os.path.join(root_dir, analysis_item)
        if not os.path.exists(analysis_path):
            continue
        logging.info(f"\nStarting analysis for type: {analysis_item}")

        if domain_filter_list is None:
            domain_filter_list = [None]
        
        for domain_filter in domain_filter_list:
            for path_type in path_type_list:
                if domain_filter:
                    full_path_type = f"{domain_filter}_{path_type}"
                else:
                    full_path_type = path_type
                logging.info(f'\nAnalyzing for path type: {full_path_type}')
                analysis_dirs = split_data(analysis_path, path_type, domain_filter)

                total = len(analysis_dirs)
                success = 0
                oracle = 0
                success_dirs = []

                for traj_dir in analysis_dirs:
                    if 'success' in traj_dir:
                        success += 1
                        oracle += 1
                        success_dirs.append(traj_dir)
                    elif 'oracle' in traj_dir:
                        oracle += 1

                sr = success / (total + 1e-8) * 100
                osr = oracle / (total + 1e-8) * 100
                logging.info(f"Success Rate (SR): {sr:.2f}%")
                logging.info(f"Oracle Success Rate (OSR): {osr:.2f}%")

                calculate_ne(analysis_path, analysis_dirs, success_dirs)
                calculate_spl(analysis_path, analysis_dirs, success_dirs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze the evaluation results for trajectory prediction.")
    parser.add_argument('--root_dir', type=str, required=True, help="The root directory of the dataset.")
    parser.add_argument('--analysis_list', type=str, nargs='+', required=True, help="List of analysis items to process.")
    parser.add_argument('--path_type_list', type=str, nargs='+', required=True, help="List of path types to analyze.")
    parser.add_argument('--domain_filter_list', type=str, nargs='+', default=None, help="Optional domain filter list ('unseen_scene', 'unseen_object', 'seen').")

    args = parser.parse_args()

    analyze_results(args.root_dir, args.analysis_list, args.path_type_list, args.domain_filter_list)
