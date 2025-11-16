import json
import numpy as np
import os
import itertools
import pickle  # 添加pickle模块

def read_json_file(file_path):
    with open(file_path, 'r') as file:
        data = json.load(file)
    data = data['samples_full_excluding_last_2s']
    # 块的位置
    obs = []
    targets = []

    for action in data:
        car = action['car']
        obstacles = action['obstacles']
        inputs = action['inputs']
        obs_temp_list = []
        for i,obstacle in enumerate(obstacles):
            if i >=4:
                continue
            obs_temp_list.append([car['x'],obstacle['x'],obstacle['y'],obstacle['w'],obstacle['h'],obstacle['x'],obstacle['y'],obstacle['speed']])

        if len(obs_temp_list)==0:
            continue
        if len(obs_temp_list)>=2:
            permutations = list(itertools.permutations(obs_temp_list))
            # 对每个排列进行处理
            for perm in permutations:
                # 转换为列表
                perm_list = list(perm)
                # 处理不足4个元素的情况
                temp_obs = perm_list.copy()
                if len(temp_obs) < 4:
                    # 对于数量不满足的填一个固定值
                    while len(temp_obs) < 4:
                        temp_obs.append([-300, -300, -300, -300, -300, -300, -300, 0])
                # 添加到obs列表
                obs.append(temp_obs)
                # 将所有的none设为0，left设为1，right设为2
                if inputs['moveLeft'] == False and inputs['moveRight'] == False:
                    # targets.append("none")
                    targets.append(0)
                elif inputs['moveLeft']:
                    targets.append(1)
                    # targets.append("left")
                elif inputs['moveRight']:
                    targets.append(2)
                    # targets.append("right")

    obs = np.array(obs)
    targets = np.array(targets)
    return obs, targets

def load_or_create_dataset():
    """加载已保存的pickle数据集，如果不存在则创建新的"""
    pickle_file = "./train/train.pkl"
    
    # 检查pickle文件是否存在
    if os.path.exists(pickle_file):
        print(f"Loading dataset from {pickle_file}")
        with open(pickle_file, 'rb') as f:
            all_obs, all_targets = pickle.load(f)
        return all_obs, all_targets
    
    # 如果pickle文件不存在，则处理所有JSON文件
    print("Creating dataset from JSON files...")
    files = os.listdir("./datasets/")
    
    # 初始化空列表而不是空数组，避免hstack的维度问题
    all_obs_list = []
    all_targets_list = []
    
    for file in files:
        if file.endswith(".json"):
            print(f"Processing {file}...")
            obs, targets = read_json_file("./datasets/" + file)
            if obs.shape[0] > 0:
                all_obs_list.append(obs)
                all_targets_list.append(targets)
    
    # 使用np.concatenate合并所有数据
    if all_obs_list:
        all_obs = np.concatenate(all_obs_list, axis=0)
        all_targets = np.concatenate(all_targets_list, axis=0)
    else:
        # 如果没有有效的数据，返回空数组
        all_obs = np.array([])
        all_targets = np.array([])
    
    # 保存到pickle文件
    print(f"Saving dataset to {pickle_file}")
    with open(pickle_file, 'wb') as f:
        pickle.dump((all_obs, all_targets), f)
    
    return all_obs, all_targets

# if __name__ == "__main__":
#     # 读取单个文件的代码保持不变
#     # read_json_file("./datasets/car-avoid-record-182868.json")
#
#     # 使用新函数加载或创建数据集
#     all_obs, all_targets = load_or_create_dataset()
#     X = all_obs.reshape(all_obs.shape[0], -1)  # -1自动计算4×8=32
#     y = all_targets.reshape((-1,1))
#     print("Dataset shape:")
#     print(f"Observations shape: {X.shape}")
#     print(f"Targets shape: {y.shape}")
#     print(f"First 10 targets: {y[:10]}")
