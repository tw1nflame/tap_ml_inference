import torch
import numpy as np
import pandas as pd
import pickle
import os
from model import HetGAT
from utility import *
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from leblanc import leblanc_3

def load_artifacts(model_name="hetgat_2025_12", device="cpu"):
    """
    Загружает веса модели и скейлеры.
    """
    scaler_paths = {
        "node": f"scalers/node_scaler_{model_name}.pkl",
        "edge": f"scalers/edge_scaler_{model_name}.pkl",
        "y": f"scalers/y_scaler_{model_name}.pkl"
    }
    
    model_path = f"models/hetgat_model_{model_name}.pth"
    
    for k, p in scaler_paths.items():
        if not os.path.exists(p):
            raise FileNotFoundError(f"Scaler not found at {p}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weights not found at {model_path}")

    scalers = {}
    with open(scaler_paths["node"], "rb") as f:
        scalers["node"] = pickle.load(f)
    with open(scaler_paths["edge"], "rb") as f:
        scalers["edge"] = pickle.load(f)
    with open(scaler_paths["y"], "rb") as f:
        scalers["y"] = pickle.load(f)

    model = HetGAT(node_feat_dim=24, edge_feat_dim=2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    return model, scalers

def model_inference(model, scalers, D_matrix, C_matrix, T0_matrix, device="cpu"):
    """
    Выполняет предсказание потоков.
    
    Args:
        model: Загруженная модель HetGAT.
        scalers: Словарь со скейлерами ('node', 'edge', 'y').
        D_matrix (np.array): Матрица спроса (N x N).
        C_matrix (np.array): Матрица пропускной способности (N x N).
        T0_matrix (np.array): Матрица времени свободного потока (N x N).
        device: 'cpu' или 'cuda'.
        
    Returns:
        pd.DataFrame: DataFrame со столбцами ['u', 'v', 't0', 'capacity', 'predicted_flow'].
    """
    
    n_nodes = D_matrix.shape[0]
    
    rows, cols = np.where(T0_matrix > 0)
    
    if len(rows) == 0:
        raise ValueError("В матрице T0 нет ребер (все значения 0).")

    real_edge_index = np.vstack((rows, cols))
    
    t0_vals = T0_matrix[rows, cols]
    c_vals = C_matrix[rows, cols]
    real_edge_attrs = np.stack([t0_vals, c_vals], axis=1) # Shape [E, 2]

    v_rows, v_cols = np.where(D_matrix > 0)

    if len(v_rows) == 0:
        virtual_edge_index = np.array([[0], [0]]) 
    else:
        virtual_edge_index = np.vstack((v_rows, v_cols))

    d_flat = D_matrix.reshape(-1, 1)
    d_normalized_flat = scalers["node"].transform(d_flat)

    node_feat = d_normalized_flat.reshape(n_nodes, n_nodes) 

    edge_attr_normalized = scalers["edge"].transform(real_edge_attrs)
    
    x_tensor = torch.tensor(node_feat, dtype=torch.float32).unsqueeze(0).to(device) 
    
    real_edge_index_t = torch.tensor(real_edge_index, dtype=torch.long).to(device)
    virtual_edge_index_t = torch.tensor(virtual_edge_index, dtype=torch.long).to(device)
    
    real_edge_attrs_t = torch.tensor(edge_attr_normalized, dtype=torch.float32).unsqueeze(0).to(device) # [1, E, 2]

    with torch.no_grad():
        pred_alpha = model(x_tensor, real_edge_index_t, virtual_edge_index_t, real_edge_attrs_t)
        
        normalized_capacity = real_edge_attrs_t[:, :, 1] 
        pred_f_normalized = pred_alpha * normalized_capacity # [1, E]

    pred_f_normalized_np = pred_f_normalized.squeeze(0).cpu().numpy()
    
    pred_f_real = scalers["y"].inverse_transform(pred_f_normalized_np.reshape(-1, 1)).flatten()
    
    pred_f_real = np.maximum(pred_f_real, 0)

    result_df = pd.DataFrame({
        'u': rows,
        'v': cols,
        't0': t0_vals,
        'capacity': c_vals,
        'predicted_flow': pred_f_real
    })

    return result_df


if __name__ == "__main__":
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    MODEL_NAME = "hetgat_2025_12_v2"
    
    NET_FILE = "siouxfalls/net.tntp"
    TRIPS_FILE = "siouxfalls/trips.tntp"

    print(f"Устройство: {DEVICE}")

    try:
        print("Чтение TNTP файлов...")
        net_df = pd.read_csv(NET_FILE, skiprows=8, sep='\t')
        net_df.columns = [c.strip().replace('~', '') for c in net_df.columns]
        
        c_base, t0_base = read_tntp_cap_t_0(net_df)
        d_base = read_tntp_od_matrix(TRIPS_FILE)
        
        print(f"Базовая топология загружена. Узлов: {d_base.shape[0]}")            
        
        d_factor = np.random.uniform(0.9, 1.1, d_base.shape) 
        c_factor = np.random.uniform(0.9, 1.1, c_base.shape) 
        
        D_input = d_base * d_factor
        C_input = c_base * c_factor
        T0_input = t0_base 

        print("Запуск ML модели...")
        model, scalers = load_artifacts(MODEL_NAME, DEVICE)
        df_res = model_inference(model, scalers, D_input, C_input, T0_input, DEVICE)

        # 3. Инференс LeBlanc (Ground Truth)
        if df_res is not None:
            print("Запуск алгоритма LeBlanc (Ground Truth)...")
            start_t = time.time()
            
            # Используем e=0.1, так как модель училась на данных с такой точностью
            gt_flow, _, _ = leblanc_3(T0_input, D_input, C_input, e=0.1) 
            
            print(f"LeBlanc выполнен за {time.time() - start_t:.4f} сек.")

            # Сопоставление
            df_res['leblanc_flow'] = df_res.apply(lambda x: gt_flow[int(x.u), int(x.v)], axis=1)
            
            # Метрики
            y_true = df_res['leblanc_flow']
            y_pred = df_res['predicted_flow']

            r2 = r2_score(y_true, y_pred)
            mae = mean_absolute_error(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))

            df_display = df_res.copy()
            df_display['u'] += 1
            df_display['v'] += 1
            df_display['diff'] = df_display['predicted_flow'] - df_display['leblanc_flow']
            
            print("\n=== TOP-10 Ребер (Сортировка по GT Flow) ===")
            cols = ['u', 'v', 'capacity', 'predicted_flow', 'leblanc_flow', 'diff']
            print(df_display.sort_values("leblanc_flow", ascending=False)[cols].head(10))
            
            print("\n=== Итоговые метрики ===")
            print(f"R² Score: {r2:.4f}")
            print(f"MAE:      {mae:.4f}")
            print(f"RMSE:     {rmse:.4f}")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\nОшибка: {e}")