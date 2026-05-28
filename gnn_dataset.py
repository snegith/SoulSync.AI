import os
import psycopg2
import pandas as pd
import numpy as np
from typing import Dict, Tuple
from torch_geometric.data import HeteroData
import torch
from config import POSTGRES  # ✅ use shared config

def _fetch_fused() -> pd.DataFrame:
    conn = psycopg2.connect(**POSTGRES)
    df = pd.read_sql("""
        SELECT fp.timestamp, fp.face_emotion, fp.voice_emotion, fp.music_emotion, fp.fused_emotion,
               vs.heart_rate, vs.spo2, vs.respiration_rate, vs.body_temp,
               am.steps, am.sleep, am.activity, am.heart_rate AS am_heart_rate, am.heart_rate_variability,
               am.skin_temperature, am.respiration_rate AS am_respiration_rate, am.eda,
               am.sleep_stage_light, am.sleep_stage_deep, am.sleep_stage_rem,
               am.sleep_efficiency, am.sleep_awakenings
        FROM fused_predictions fp
        LEFT JOIN vital_signals vs ON fp.timestamp = vs.timestamp
        LEFT JOIN activity_mood_tracker am ON fp.timestamp = am.timestamp
        ORDER BY fp.timestamp
    """, conn)
    conn.close()
    return df

def build_hetero_from_postgres() -> Tuple[HeteroData, Dict]:
    df = _fetch_fused()
    if df.empty:
        raise RuntimeError("fused_predictions is empty. Run generate_data.py and fusion.py first.")

    # Drop rows without fused_emotion
    df = df[df['fused_emotion'].notna()].reset_index(drop=True)

    # Build emotion vocabulary
    col_face, col_voice, col_music, col_fused = "face_emotion", "voice_emotion", "music_emotion", "fused_emotion"
    emos = pd.unique(pd.concat([df[col_face], df[col_voice], df[col_music], df[col_fused]], ignore_index=True).dropna()).tolist()
    emo2idx = {e: i for i, e in enumerate(sorted(emos))}
    num_emo, obs_count = len(emo2idx), len(df)

    # Features
    numeric_cols = [
        "heart_rate", "spo2", "respiration_rate", "body_temp",
        "steps", "sleep", "activity", "am_heart_rate", "heart_rate_variability",
        "skin_temperature", "am_respiration_rate", "eda", "sleep_stage_light",
        "sleep_stage_deep", "sleep_stage_rem", "sleep_efficiency", "sleep_awakenings"
    ]
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = 0.0

    X_obs = torch.tensor(df[numeric_cols].fillna(0.0).to_numpy(dtype=np.float32), dtype=torch.float32)
    X_emo = torch.eye(num_emo, dtype=torch.float32)
    X_user = torch.zeros((1, 1), dtype=torch.float32)
    user2idx = {"user_default": 0}

    y = torch.tensor([emo2idx[e] for e in df[col_fused]], dtype=torch.long)  # ✅ all valid now

    def edges_for(mod_col):
        src, dst = [], []
        for i, e in enumerate(df[mod_col].fillna("")):
            if e in emo2idx:
                src.append(i)
                dst.append(emo2idx[e])
        return torch.tensor([src, dst], dtype=torch.long) if src else torch.empty((2, 0), dtype=torch.long)

    e_face = edges_for(col_face)
    e_voice = edges_for(col_voice)
    e_music = edges_for(col_music)
    e_user_obs = torch.tensor([[0] * obs_count, list(range(obs_count))], dtype=torch.long)

    data = HeteroData()
    data['observation'].x = X_obs
    data['observation'].y = y
    data['emotion'].x = X_emo
    data['user'].x = X_user
    data[('observation', 'FACE', 'emotion')].edge_index = e_face
    data[('observation', 'VOICE', 'emotion')].edge_index = e_voice
    data[('observation', 'MUSIC', 'emotion')].edge_index = e_music
    data[('user', 'HAS', 'observation')].edge_index = e_user_obs

    # Masks (temporal split)
    n = obs_count
    i_train, i_val = int(n * 0.7), int(n * 0.85)
    mask_train = torch.zeros(n, dtype=torch.bool); mask_train[:i_train] = True
    mask_val = torch.zeros(n, dtype=torch.bool); mask_val[i_train:i_val] = True
    mask_test = torch.zeros(n, dtype=torch.bool); mask_test[i_val:] = True

    data['observation'].train_mask = mask_train
    data['observation'].val_mask = mask_val
    data['observation'].test_mask = mask_test

    metadata = {
        "emo2idx": emo2idx,
        "user2idx": user2idx,
        "numeric_cols": numeric_cols,
        "sizes": {"obs": obs_count, "emotion": num_emo, "user": 1}
    }

    return data, metadata
