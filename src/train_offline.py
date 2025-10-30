import joblib, os
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from .utils import load_flow_csv, build_feature_pipeline

DATA_PATH = "data/sample_cicids_small.csv"

def main():
    if not os.path.exists(DATA_PATH):
        raise SystemExit(f"Data file not found: {DATA_PATH}. Run make_sample_cicids.py first.")
    df = load_flow_csv(DATA_PATH)
    label_col = 'label'
    cat_cols = ['protocol','tcp_flags']
    num_cols = [c for c in df.columns if c not in cat_cols + [label_col,'src_ip','dst_ip']]
    X_all, enc, scaler = build_feature_pipeline(df, cat_cols, num_cols)
    y = df[label_col].values
    X_train, X_test, y_train, y_test = train_test_split(X_all, y, test_size=0.2, random_state=42, stratify=y)
    pca = PCA(n_components=0.95, svd_solver='full')
    X_train_red = pca.fit_transform(X_train)
    X_test_red = pca.transform(X_test)
    gnb = GaussianNB()
    gnb.fit(X_train_red, y_train)
    y_pred = gnb.predict(X_test_red)
    print(classification_report(y_test, y_pred))
    print("Confusion:\n", confusion_matrix(y_test, y_pred))
    os.makedirs('models', exist_ok=True)
    joblib.dump(pca, 'models/pca.joblib')
    joblib.dump(gnb, 'models/gnb.joblib')
    print('Saved models in models/*.joblib')

if __name__ == "__main__":
    main()
