# src/utils.py
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def load_flow_csv(path):
    return pd.read_csv(path)

def build_feature_pipeline(df, cat_cols, num_cols, models_dir="models"):
    """
    Fit an encoder and scaler on the dataframe and return:
    X_all (numpy array), fitted enc, fitted scaler
    Also saves enc and scaler to models_dir.
    """
    os.makedirs(models_dir, exist_ok=True)
    # Use sparse_output for sklearn >=1.2; it will be ignored in older versions
    enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    X_cat = enc.fit_transform(df[cat_cols])
    scaler = StandardScaler()
    X_num = scaler.fit_transform(df[num_cols])
    # Combine numeric then categorical (numeric first, then one-hot cols)
    X_all = np.hstack([X_num, X_cat])
    joblib.dump(enc, os.path.join(models_dir, "enc.joblib"))
    joblib.dump(scaler, os.path.join(models_dir, "scaler.joblib"))
    return X_all, enc, scaler

# replace existing preprocess_single in src/utils.py with this
import pandas as pd

def preprocess_single(flow_row, enc, scaler, cat_cols, num_cols):
    """
    Build a DataFrame with the same column names used during training,
    transform with scaler and encoder (no sklearn warnings), and return 1D array.
    """
    # numeric values in same order as num_cols
    num_vals = []
    for c in num_cols:
        v = flow_row.get(c)
        try:
            num_vals.append(float(v) if v is not None else 0.0)
        except Exception:
            num_vals.append(0.0)

    # categorical values as a single-row DataFrame with same column names
    cat_vals = {c: [flow_row.get(c, "")] for c in cat_cols}

    num_df = pd.DataFrame([num_vals], columns=num_cols)
    cat_df = pd.DataFrame(cat_vals, columns=cat_cols)

    X_num = scaler.transform(num_df)   # no warning — DataFrame has names
    X_cat = enc.transform(cat_df)      # no warning — DataFrame has names

    X_all = np.hstack([X_num, X_cat])[0]
    return X_all


