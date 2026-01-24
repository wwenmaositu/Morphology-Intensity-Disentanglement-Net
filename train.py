import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import os
import csv
import argparse
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

# 引入自定义模块
from utils.read_yaml import load_config, seed_everything
from utils.visualization import create_all_visualizations
from utils.metrics import calculate_metrics
from dataset import TransferDataset
from model import MIDNet

# ------------------------------------------------------------------------
# 1. 数据划分辅助函数
# ------------------------------------------------------------------------
def get_split_indices(strategy, test_size, seed, X, y, groups):
    """
    根据策略划分数据集索引
    """
    if strategy == 'group':
        print(f"  [Split] Strategy: GROUP (Patient Independent) | Ratio: {test_size}")
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        return next(splitter.split(X, y, groups=groups))
    else:
        print(f"  [Split] Strategy: RANDOM (Mixed Samples) | Ratio: {test_size}")
        splitter = ShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        return next(splitter.split(X, y))

# ------------------------------------------------------------------------
# 2. 训练 单Epoch
# ------------------------------------------------------------------------
def train_one_epoch(model, loader, opt, crit, device):
    model.train()
    total_loss = 0

    for batch in loader:
        # Unpack: Wave(形态), Intensity(强度), Label
        xw, xi, y = [t.to(device) for t in batch]

        # Forward
        # pred shape: (B, 20, 1)
        pred = model(xw, xi) 
        
        # --- 维度对齐与广播 ---
        if y.dim() == 2: 
            y = y.unsqueeze(-1) # (B, 1) -> (B, 1, 1)
        
        if pred.shape[1] != y.shape[1]:
            # 使用 expand_as 进行广播 
            y = y.expand_as(pred) 
        
        # 计算 Loss (MSE)
        loss = crit(pred, y)

        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item()
        
    return total_loss / len(loader)

# ------------------------------------------------------------------------
# 3. 评估函数
# ------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, crit, device, scaler_stats=None):
    model.eval()
    total_loss = 0
    
    # 只收集标量结果
    preds_list, tars_list = [], []

    for batch in loader:
        xw, xi, y = [t.to(device) for t in batch]
        
        pred = model(xw, xi) # (B, 20, 1)
        
        # --- Loss 计算 (带广播) ---
        y_for_loss = y
        if y_for_loss.dim() == 2: y_for_loss = y_for_loss.unsqueeze(-1)
        if pred.shape[1] != y_for_loss.shape[1]: y_for_loss = y_for_loss.expand_as(pred)
        
        loss = crit(pred, y_for_loss)
        total_loss += loss.item()

        # --- 标量处理 ---
        pred_scalar = pred.mean(dim=1).squeeze(-1) # (B, 20, 1) -> (B,)
        
        # 处理 Label
        if y.dim() == 3: 
            y_scalar = y.mean(dim=1).squeeze(-1)
        elif y.dim() == 2:
            y_scalar = y.squeeze(-1)
        else:
            y_scalar = y

        preds_list.append(pred_scalar.cpu().numpy())
        tars_list.append(y_scalar.cpu().numpy())

    # --- 合并 ---
    preds_all = np.concatenate(preds_list)
    tars_all = np.concatenate(tars_list)

    # --- 反归一化 ---
    if scaler_stats is not None:
        mean_v = scaler_stats['mean']
        std_v = scaler_stats['std']
        preds_real = preds_all * std_v + mean_v
        tars_real = tars_all * std_v + mean_v
    else:
        preds_real, tars_real = preds_all, tars_all

    metrics = calculate_metrics(tars_real, preds_real)
    
    # 返回: 指标, Loss, 真实标量, 预测标量
    return metrics, total_loss / len(loader), tars_real, preds_real

# ------------------------------------------------------------------------
# 4. 主函数
# ------------------------------------------------------------------------
def main():
    # 加载配置
    cfg = load_config()
    seed_everything(cfg.project.seed)
    device = cfg.project.device
    
    # 创建输出目录
    if not os.path.exists(cfg.paths.checkpoint_dir): os.makedirs(cfg.paths.checkpoint_dir)
    if not os.path.exists(cfg.paths.log_dir): os.makedirs(cfg.paths.log_dir)
    if not os.path.exists(cfg.paths.visualization_dir): os.makedirs(cfg.paths.visualization_dir)

    # 1. 加载公共数据集
    print(f"Loading Public Data from {cfg.paths.processed_public_dir}...")
    try:
        Xw = np.load(os.path.join(cfg.paths.processed_public_dir, 'X_wave.npy'))
        Xd_placeholder = np.load(os.path.join(cfg.paths.processed_public_dir, 'X_demo_norm.npy')) 
        y = np.load(os.path.join(cfg.paths.processed_public_dir, 'y.npy'))
        groups = np.load(os.path.join(cfg.paths.processed_public_dir, 'groups.npy'))
        
        # 加载标签统计信息 (用于反归一化)
        stats_path = os.path.join(cfg.paths.processed_public_dir, 'y_stats.npy')
        scaler_stats = None
        if os.path.exists(stats_path):
            scaler_stats = np.load(stats_path, allow_pickle=True).item()
            print(f"[Info] Loaded Stats for Denormalization: {scaler_stats}")
        else:
            print("[Warning] No y_stats.npy found! Metrics will be in normalized scale.")

    except Exception as e:
        print(f"Error loading data: {e}")
        return

    print(f"Data Shape: Wave {Xw.shape}, Y {y.shape}")

    # 2. 数据集划分 (Train / Val / Test)
    strategy = cfg.train.split_strategy
    test_ratio = cfg.train.test_split
    val_ratio = cfg.train.val_split
    
    # A. 划分 Test Set
    tr_val_idx, test_idx = get_split_indices(strategy, test_ratio, cfg.project.seed, Xw, y, groups)
    
    # B. 划分 Train / Val Set
    adj_val_ratio = val_ratio / (1.0 - test_ratio)
    X_sub, y_sub, g_sub = Xw[tr_val_idx], y[tr_val_idx], groups[tr_val_idx]
    tr_sub_idx, val_sub_idx = get_split_indices(strategy, adj_val_ratio, cfg.project.seed, X_sub, y_sub, g_sub)
    
    # 映射回原始索引
    tr_idx = tr_val_idx[tr_sub_idx]
    val_idx = tr_val_idx[val_sub_idx]

    print("-" * 30)
    print(f"Split Strategy: {strategy.upper()}")
    print(f"Train Samples: {len(tr_idx)} | Patients: {len(np.unique(groups[tr_idx]))}")
    print(f"Val   Samples: {len(val_idx)} | Patients: {len(np.unique(groups[val_idx]))}")
    print(f"Test  Samples: {len(test_idx)} | Patients: {len(np.unique(groups[test_idx]))}")
    print("-" * 30)

    # 3. 构建 Dataset 和 DataLoader
    ds_tr = TransferDataset(Xw[tr_idx], Xd_placeholder[tr_idx], y[tr_idx], groups=groups[tr_idx], mode='pretrain', augment=True)
    ds_val = TransferDataset(Xw[val_idx], Xd_placeholder[val_idx], y[val_idx], groups=groups[val_idx], mode='pretrain', augment=False)
    ds_test = TransferDataset(Xw[test_idx], Xd_placeholder[test_idx], y[test_idx], groups=groups[test_idx], mode='pretrain', augment=False)

    loader_tr = DataLoader(ds_tr, batch_size=cfg.train.batch_size, shuffle=True, num_workers=cfg.train.num_workers)
    loader_val = DataLoader(ds_val, batch_size=cfg.train.batch_size, shuffle=False)
    loader_test = DataLoader(ds_test, batch_size=cfg.train.batch_size, shuffle=False)

    # 4. 模型初始化
    print("Initializing MIDNet...")
    # intensity_input_dim=4 对应 (MAP, PP, SBP, DBP)
    model = MIDNet(intensity_input_dim=cfg.data.dims.intensity).to(device)
    
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)
    crit = nn.MSELoss() 

    # 5. 训练循环
    best_val_mae = float('inf')
    save_path = os.path.join(cfg.paths.checkpoint_dir, cfg.paths.model_name)
    csv_path = os.path.join(cfg.paths.log_dir, 'training_log.csv')

    # 初始化日志文件
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', 'Loss', 'Val_Loss', 'Val_MAE', 'Val_R', 'Val_PE'])

    print("Start Training...")
    for ep in range(cfg.train.epochs):
        train_loss = train_one_epoch(model, loader_tr, opt, crit, device)
        
        # 验证阶段
        val_metrics, val_loss, _, _ = evaluate(model, loader_val, crit, device, scaler_stats=scaler_stats)
        
        # 打印日志
        print(f"Epoch {ep+1}/{cfg.train.epochs} | "
              f"Loss: {train_loss:.4f} | "
              f"Val MAE: {val_metrics['MAE']:.4f} | "
              f"Val R: {val_metrics['R']:.4f} | "
              f"Val PE: {val_metrics['PE']:.2f}%")
        
        # 写入 CSV
        with open(csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([ep+1, train_loss, val_loss, val_metrics['MAE'], val_metrics['R'], val_metrics['PE']])

        # 保存最佳模型
        if val_metrics['MAE'] < best_val_mae:
            best_val_mae = val_metrics['MAE']
            torch.save(model.state_dict(), save_path)
            print("  >>> Best Model Saved!")

    # 6. 最终测试与可视化
    print("\n" + "=" * 40)
    print("Final Test Evaluation")
    print("=" * 40)
    
    # 加载最佳模型
    model.load_state_dict(torch.load(save_path))
    
    # 获取测试集的完整结果
    test_metrics, _, test_tars, test_preds = evaluate(
        model, loader_test, crit, device, scaler_stats=scaler_stats
    )
    
    print(f"TEST RESULTS | Strategy: {strategy.upper()}")
    print("-" * 30)
    print(f"MAE       : {test_metrics['MAE']:.4f} L/min")
    print(f"RMSE      : {test_metrics['RMSE']:.4f} L/min")
    print(f"Bias      : {test_metrics['Bias']:.4f} L/min")
    print(f"LoA       : [{test_metrics['LoA_lower']:.4f}, {test_metrics['LoA_upper']:.4f}]")
    print(f"PE        : {test_metrics['PE']:.2f} %")
    print(f"Pearson R : {test_metrics['R']:.4f}")
    print("-" * 30)

    # 保存文本结果
    res_path = os.path.join(cfg.paths.log_dir, 'final_test_results.txt')
    with open(res_path, 'w') as f:
        f.write("Final Test Results (Public Dataset)\n")
        f.write("="*30 + "\n")
        for k, v in test_metrics.items():
            f.write(f"{k}: {v:.6f}\n")

    # 生成可视化
    print(f"Saving plots to {cfg.paths.visualization_dir}...")
    create_all_visualizations(test_tars, test_preds, cfg.paths.visualization_dir)
    print("Done.")
if __name__ == '__main__':
    main()