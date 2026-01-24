import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import os
import csv
import argparse
from sklearn.model_selection import GroupShuffleSplit

from utils.read_yaml import load_config, seed_everything
from utils.metrics import calculate_metrics
from utils.visualization import create_all_visualizations
from dataset import TransferDataset, MLDataset 
from model_baseline import BaselineCNN, BaselineMLP 

def print_metrics_table(metrics, model_name):
    print(f"\n{'-'*30}")
    print(f"FINAL TEST RESULTS | Model: {model_name.upper()}")
    print(f"{'-'*30}")
    print(f"MAE       : {metrics['MAE']:.4f} L/min")
    print(f"RMSE      : {metrics['RMSE']:.4f} L/min")
    print(f"Bias      : {metrics['Bias']:.4f} L/min")
    print(f"LoA       : [{metrics['LoA_lower']:.4f}, {metrics['LoA_upper']:.4f}]")
    print(f"PE        : {metrics['PE']:.2f} %")
    print(f"Pearson R : {metrics['R']:.4f}")
    print(f"{'-'*30}\n")

def save_results(metrics, save_dir):
    path = os.path.join(save_dir, "final_results.txt")
    with open(path, 'w') as f:
        f.write("Final Results\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v:.6f}\n")
    print(f"Saved results to {path}")

@torch.no_grad()
def evaluate_dl(model, loader, device, scaler_stats):
    model.eval()
    preds_list, tars_list = [], []
    for batch in loader:
        # 解耦: xw (Morphology), xi (Intensity)
        xw, xi, y = [t.to(device) for t in batch]
        
        # [核心逻辑] 拼接 -> 104维
        # xw: (B, 20, 100), xi: (B, 4)
        # 1. 扩展 xi 到时间维度: (B, 4) -> (B, 20, 4)
        xi_seq = xi.unsqueeze(1).expand(-1, xw.shape[1], -1)
        # 2. 拼接: (B, 20, 100+4)
        x_merged = torch.cat([xw, xi_seq], dim=-1)
        
        pred = model(x_merged) 
        
        p_scalar = pred.mean(dim=1).squeeze(-1).cpu().numpy()
        
        if y.dim() == 3: y = y.mean(dim=1).squeeze(-1)
        elif y.dim() == 2: y = y.squeeze(-1)
        y_scalar = y.cpu().numpy()
        
        preds_list.append(p_scalar)
        tars_list.append(y_scalar)
        
    preds = np.concatenate(preds_list)
    tars = np.concatenate(tars_list)
    
    if scaler_stats:
        preds = preds * scaler_stats['std'] + scaler_stats['mean']
        tars = tars * scaler_stats['std'] + scaler_stats['mean']
        
    return calculate_metrics(tars, preds), None, tars, preds

def train_dl_model(args, cfg, loaders, device, scaler_stats):
    lstm_tag = "lstm" if args.use_lstm else "no_lstm"
    full_model_name = f"{args.model}_fused_{lstm_tag}"
    
    print(f"\n>>> Start Training: {full_model_name.upper()} (Input: 104-dim Concatenated) <<<")
    
    base_dir = os.path.dirname(cfg.paths.checkpoint_dir)
    output_dir = os.path.join(base_dir, f"baseline_{full_model_name}")
    
    ckpt_dir = os.path.join(output_dir, "model")
    log_dir = os.path.join(output_dir, "logs")
    viz_dir = os.path.join(output_dir, "figs")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(viz_dir, exist_ok=True)

    # 初始化模型 (Baseline 能够处理 104 维输入)
    if args.model == 'cnn':
        model = BaselineCNN(use_lstm=args.use_lstm).to(device)
    elif args.model == 'mlp':
        model = BaselineMLP(input_dim=104, use_lstm=args.use_lstm).to(device)
    else:
        raise ValueError("Unknown DL model type")

    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)
    crit = nn.MSELoss()
    best_mae = float('inf')
    save_path = os.path.join(ckpt_dir, "best_model.pth")
    csv_path = os.path.join(log_dir, "training_log.csv")
    
    loader_tr, loader_val, loader_test = loaders
    
    with open(csv_path, 'w', newline='') as f:
        csv.writer(f).writerow(['Epoch', 'Val_MAE', 'Val_R', 'Val_PE'])

    for ep in range(cfg.train.epochs):
        model.train()
        for batch in loader_tr:
            xw, xi, y = [t.to(device) for t in batch]
            
            xi_seq = xi.unsqueeze(1).expand(-1, xw.shape[1], -1)
            x_merged = torch.cat([xw, xi_seq], dim=-1)
            
            pred = model(x_merged)
            
            if y.dim() == 2: y = y.unsqueeze(-1)
            if pred.shape[1] != y.shape[1]: y = y.expand_as(pred)
            
            loss = crit(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()

        metrics, _, _, _ = evaluate_dl(model, loader_val, device, scaler_stats)
        print(f"[{full_model_name.upper()}] Ep {ep+1} | Val MAE: {metrics['MAE']:.4f} | R: {metrics['R']:.4f}")
        
        with open(csv_path, 'a', newline='') as f:
            csv.writer(f).writerow([ep+1, metrics['MAE'], metrics['R'], metrics['PE']])

        if metrics['MAE'] < best_mae:
            best_mae = metrics['MAE']
            torch.save(model.state_dict(), save_path)
    
    print(f"\nTesting Best {full_model_name.upper()} Model...")
    model.load_state_dict(torch.load(save_path))
    test_metrics, _, test_tars, test_preds = evaluate_dl(model, loader_test, device, scaler_stats)
    
    print_metrics_table(test_metrics, full_model_name)
    save_results(test_metrics, log_dir)
    print(f"Generating visualizations in {viz_dir}...")
    create_all_visualizations(test_tars, test_preds, viz_dir)
    
    return test_metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, 
                        choices=['cnn', 'mlp'],
                        help='Choose baseline model type')
    parser.add_argument('--use_lstm', action='store_true', help='Use LSTM for temporal modeling')
    
    args = parser.parse_args()
    
    cfg = load_config()
    seed_everything(cfg.project.seed)
    device = cfg.project.device
    
    print("Loading Data...")
    try:
        Xw = np.load(os.path.join(cfg.paths.processed_public_dir, 'X_wave.npy'))
        Xd_dummy = np.load(os.path.join(cfg.paths.processed_public_dir, 'X_demo_norm.npy'))
        y = np.load(os.path.join(cfg.paths.processed_public_dir, 'y.npy'))
        groups = np.load(os.path.join(cfg.paths.processed_public_dir, 'groups.npy'))
        stats_path = os.path.join(cfg.paths.processed_public_dir, 'y_stats.npy')
        scaler_stats = np.load(stats_path, allow_pickle=True).item() if os.path.exists(stats_path) else None
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Split
    split = GroupShuffleSplit(n_splits=1, test_size=cfg.train.test_split, random_state=cfg.project.seed)
    tr_val_idx, test_idx = next(split.split(Xw, y, groups=groups))
    adj_val = cfg.train.val_split / (1.0 - cfg.train.test_split)
    split2 = GroupShuffleSplit(n_splits=1, test_size=adj_val, random_state=cfg.project.seed)
    tr_sub, val_sub = next(split2.split(Xw[tr_val_idx], y[tr_val_idx], groups=groups[tr_val_idx]))
    tr_idx = tr_val_idx[tr_sub]
    val_idx = tr_val_idx[val_sub]
    
    # 统一使用 TransferDataset
    print("[INFO] All baselines use TransferDataset (Normalized Wave + Stats). Features will be concatenated to 104 dims.")
    ds_tr = TransferDataset(Xw[tr_idx], Xd_dummy[tr_idx], y[tr_idx], mode='pretrain', augment=True)
    ds_val = TransferDataset(Xw[val_idx], Xd_dummy[val_idx], y[val_idx], mode='pretrain', augment=False)
    ds_test = TransferDataset(Xw[test_idx], Xd_dummy[test_idx], y[test_idx], mode='pretrain', augment=False)
    
    loader_tr = DataLoader(ds_tr, batch_size=cfg.train.batch_size, shuffle=True)
    loader_val = DataLoader(ds_val, batch_size=cfg.train.batch_size, shuffle=False)
    loader_test = DataLoader(ds_test, batch_size=cfg.train.batch_size, shuffle=False)
    
    train_dl_model(args, cfg, (loader_tr, loader_val, loader_test), device, scaler_stats)

if __name__ == '__main__':
    main()