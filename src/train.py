# src/train.py
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import lightgbm as lgb
from src.utils import setup_logger

logger = setup_logger()

def compute_sameday_morning_stats(df_source, df_target, morning_max_hour, global_morning_mean=None):
    """
    Calculate morning demand averages (0:00 to morning_max_hour) for geohash, region5, and region4
    for the current day and map them to the target dataset (leakage-free).
    """
    df_source_morning = df_source[df_source['hour'] <= morning_max_hour]
    
    if global_morning_mean is None:
        global_morning_mean = df_source_morning['demand'].mean() if len(df_source_morning) > 0 else df_source['demand'].mean()
        
    g_morning = df_source_morning.groupby(['day', 'geohash'], observed=False)['demand'].mean().reset_index()
    g_morning.rename(columns={'demand': 'sameday_geo_morning_mean'}, inplace=True)
    
    r5_morning = df_source_morning.groupby(['day', 'region5'], observed=False)['demand'].mean().reset_index()
    r5_morning.rename(columns={'demand': 'sameday_r5_morning_mean'}, inplace=True)
    
    r4_morning = df_source_morning.groupby(['day', 'region4'], observed=False)['demand'].mean().reset_index()
    r4_morning.rename(columns={'demand': 'sameday_r4_morning_mean'}, inplace=True)
    
    out = df_target.copy()
    out = pd.merge(out, g_morning, on=['day', 'geohash'], how='left')
    out = pd.merge(out, r5_morning, on=['day', 'region5'], how='left')
    out = pd.merge(out, r4_morning, on=['day', 'region4'], how='left')
    
    # Fill missing values with regional and global defaults
    out['sameday_geo_morning_mean'] = out['sameday_geo_morning_mean'].fillna(out['sameday_r5_morning_mean']).fillna(out['sameday_r4_morning_mean']).fillna(global_morning_mean)
    out['sameday_r5_morning_mean'] = out['sameday_r5_morning_mean'].fillna(out['sameday_r4_morning_mean']).fillna(global_morning_mean)
    out['sameday_r4_morning_mean'] = out['sameday_r4_morning_mean'].fillna(global_morning_mean)
    
    return out

def compute_day48_stats(df_source, df_target, global_stats=None):
    """
    Calculate overall and hourly baseline demand statistics for locations and regions
    using only Day 48 data.
    """
    df_d48 = df_source[df_source['day'] == 48]
    
    if global_stats is None:
        global_stats = {
            'mean': df_d48['demand'].mean() if len(df_d48) > 0 else df_source['demand'].mean(),
            'median': df_d48['demand'].median() if len(df_d48) > 0 else df_source['demand'].median()
        }
    
    # Location overall profiles
    g_stats = df_d48.groupby('geohash', observed=False)['demand'].agg(['mean', 'median', 'std']).reset_index()
    g_stats.columns = ['geohash', 'geo_mean_48', 'geo_median_48', 'geo_std_48']
    
    r4_stats = df_d48.groupby('region4', observed=False)['demand'].agg(['mean', 'median', 'std']).reset_index()
    r4_stats.columns = ['region4', 'r4_mean_48', 'r4_median_48', 'r4_std_48']
    
    r5_stats = df_d48.groupby('region5', observed=False)['demand'].agg(['mean', 'median', 'std']).reset_index()
    r5_stats.columns = ['region5', 'r5_mean_48', 'r5_median_48', 'r5_std_48']
    
    # Hourly profiles
    g_hour_stats = df_d48.groupby(['geohash', 'hour'], observed=False)['demand'].mean().reset_index()
    g_hour_stats.rename(columns={'demand': 'geo_hour_mean_48'}, inplace=True)
    
    r4_hour_stats = df_d48.groupby(['region4', 'hour'], observed=False)['demand'].mean().reset_index()
    r4_hour_stats.rename(columns={'demand': 'r4_hour_mean_48'}, inplace=True)
    
    r5_hour_stats = df_d48.groupby(['region5', 'hour'], observed=False)['demand'].mean().reset_index()
    r5_hour_stats.rename(columns={'demand': 'r5_hour_mean_48'}, inplace=True)
    
    out = df_target.copy()
    out = pd.merge(out, g_stats, on='geohash', how='left')
    out = pd.merge(out, r4_stats, on='region4', how='left')
    out = pd.merge(out, r5_stats, on='region5', how='left')
    out = pd.merge(out, g_hour_stats, on=['geohash', 'hour'], how='left')
    out = pd.merge(out, r4_hour_stats, on=['region4', 'hour'], how='left')
    out = pd.merge(out, r5_hour_stats, on=['region5', 'hour'], how='left')
    
    # Impute missing values with global averages
    out['geo_mean_48'] = out['geo_mean_48'].fillna(global_stats['mean'])
    out['geo_median_48'] = out['geo_median_48'].fillna(global_stats['median'])
    out['geo_std_48'] = out['geo_std_48'].fillna(0.0)
    
    out['r4_mean_48'] = out['r4_mean_48'].fillna(global_stats['mean'])
    out['r4_median_48'] = out['r4_median_48'].fillna(global_stats['median'])
    out['r4_std_48'] = out['r4_std_48'].fillna(0.0)
    
    out['r5_mean_48'] = out['r5_mean_48'].fillna(global_stats['mean'])
    out['r5_median_48'] = out['r5_median_48'].fillna(global_stats['median'])
    out['r5_std_48'] = out['r5_std_48'].fillna(0.0)
    
    out['geo_hour_mean_48'] = out['geo_hour_mean_48'].fillna(out['geo_mean_48'])
    out['r4_hour_mean_48'] = out['r4_hour_mean_48'].fillna(out['r4_mean_48'])
    out['r5_hour_mean_48'] = out['r5_hour_mean_48'].fillna(out['r5_mean_48'])
    
    return out

def train_and_evaluate(X_train, y_train, X_test):
    """
    Train a seed-averaged LightGBM Regressor using 5-Fold Cross-Validation.
    Computes out-of-fold statistics during training to prevent target leakage.
    """
    SEEDS = [42, 100, 2026]
    
    # Attach target to train set temporarily to calculate out-of-fold aggregates
    X_train_temp = X_train.copy()
    X_train_temp['demand'] = y_train
    
    oof_predictions_total = np.zeros(len(X_train))
    test_predictions_total = np.zeros(len(X_test))
    
    cols_to_drop = ['Index', 'timestamp', 'demand', 'day']
    
    # Determine the morning limit hour dynamically based on Day 49 training data
    d49_train = X_train_temp[X_train_temp['day'] == 49]
    morning_max_hour_all = int(d49_train['hour'].max()) if len(d49_train) > 0 else 2
    
    # Pre-calculate global averages for test mapping
    df_d48_all = X_train_temp[X_train_temp['day'] == 48]
    global_mean_all = X_train_temp['demand'].mean()
    global_median_all = np.median(X_train_temp['demand'].values)
    global_stats_all = {
        'mean': df_d48_all['demand'].mean() if len(df_d48_all) > 0 else global_mean_all, 
        'median': df_d48_all['demand'].median() if len(df_d48_all) > 0 else global_median_all
    }
    
    df_morning_all = X_train_temp[X_train_temp['hour'] <= morning_max_hour_all]
    global_morning_mean_all = df_morning_all['demand'].mean() if len(df_morning_all) > 0 else global_mean_all
    
    # Map features to test set using the full training set
    X_test_feat = compute_day48_stats(X_train_temp, X_test, global_stats=global_stats_all)
    X_test_feat = compute_sameday_morning_stats(X_train_temp, X_test_feat, morning_max_hour=morning_max_hour_all, global_morning_mean=global_morning_mean_all)
    X_test_final = X_test_feat.drop(columns=cols_to_drop, errors='ignore')
    
    # Ensure identical categorical types
    categorical_cols = ['geohash', 'region4', 'region5', 'RoadType', 'Weather']
    for col in categorical_cols:
        X_test_final[col] = X_test_final[col].astype('category')
        
    logger.info(f"Training features list: {list(X_test_final.columns)}")
    
    for seed in SEEDS:
        logger.info(f"Running Cross-Validation for Seed {seed}...")
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        
        oof_predictions_seed = np.zeros(len(X_train))
        test_predictions_seed = np.zeros(len(X_test))
        
        lgb_params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'n_estimators': 2000,
            'learning_rate': 0.04,
            'num_leaves': 63,
            'max_depth': -1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': seed,
            'n_jobs': -1,
            'verbose': -1
        }
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_temp)):
            df_tr_fold = X_train_temp.iloc[train_idx].copy()
            df_va_fold = X_train_temp.iloc[val_idx].copy()
            
            # Determine fold-specific morning max hour dynamically
            d49_fold = df_tr_fold[df_tr_fold['day'] == 49]
            morning_max_hour_fold = int(d49_fold['hour'].max()) if len(d49_fold) > 0 else 2
            
            # Compute fold-specific profiles to avoid target leakage
            tr_feat = compute_day48_stats(df_tr_fold, df_tr_fold)
            tr_feat = compute_sameday_morning_stats(df_tr_fold, tr_feat, morning_max_hour=morning_max_hour_fold)
            
            va_feat = compute_day48_stats(df_tr_fold, df_va_fold)
            va_feat = compute_sameday_morning_stats(df_tr_fold, va_feat, morning_max_hour=morning_max_hour_fold)
            
            X_tr = tr_feat.drop(columns=cols_to_drop, errors='ignore')
            X_va = va_feat.drop(columns=cols_to_drop, errors='ignore')
            
            y_tr = df_tr_fold['demand'].values
            y_va = df_va_fold['demand'].values
            
            # Ensure categorical types align
            for col in categorical_cols:
                X_tr[col] = X_tr[col].astype('category')
                X_va[col] = X_va[col].astype('category')
                
            model = lgb.LGBMRegressor(**lgb_params)
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
            )
            
            oof_predictions_seed[val_idx] = model.predict(X_va)
            test_predictions_seed += model.predict(X_test_final) / kf.n_splits
            
        seed_r2 = r2_score(y_train, oof_predictions_seed)
        is_d49 = (X_train['day'] == 49).values
        seed_r2_d49 = r2_score(y_train[is_d49], oof_predictions_seed[is_d49])
        logger.info(f"Seed {seed} -> Overall OOF R2: {seed_r2:.5f} | Day 49 OOF R2: {seed_r2_d49:.5f}")
        
        oof_predictions_total += oof_predictions_seed / len(SEEDS)
        test_predictions_total += test_predictions_seed / len(SEEDS)
        
    # Final performance metrics
    overall_r2 = r2_score(y_train, oof_predictions_total)
    is_d48 = (X_train['day'] == 48).values
    is_d49 = (X_train['day'] == 49).values
    overall_r2_d48 = r2_score(y_train[is_d48], oof_predictions_total[is_d48])
    overall_r2_d49 = r2_score(y_train[is_d49], oof_predictions_total[is_d49])
    
    logger.info("=========================================================")
    logger.info("=== SEED-AVERAGED CROSS-VALIDATION COMPLETE ===")
    logger.info(f">>> Overall Out-of-Fold R2 Score: {overall_r2:.5f}")
    logger.info(f">>> Day 48 Out-of-Fold R2 Score:  {overall_r2_d48:.5f}")
    logger.info(f">>> Day 49 Out-of-Fold R2 Score:  {overall_r2_d49:.5f}")
    logger.info("=========================================================")
    
    return test_predictions_total