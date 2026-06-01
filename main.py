import os
import cv2
import numpy as np
import time
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ==========================================
# 1. FUNCTION TO LOAD DATASET
# ==========================================
def load_data(data_dir, img_size=(48, 48)):
    labels = ['happy', 'sad']
    hog_features = []
    flatten_features = []
    y = []
    
    print(f"Reading data from directory: {data_dir}...")
    start_time = time.time()
    
    for label_idx, label in enumerate(labels):
        folder_path = os.path.join(data_dir, label)
        
        if not os.path.exists(folder_path):
            print(f"  -> [Warning] Folder {folder_path} not found. Skipping this folder.")
            continue
            
        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)
            
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
                
            img_resized = cv2.resize(img, img_size)
            
            # HOG & Flatten Extraction
            fd = hog(img_resized, orientations=8, pixels_per_cell=(8, 8),
                     cells_per_block=(2, 2), visualize=False)
            hog_features.append(fd)
            flatten_features.append(img_resized.flatten())
            y.append(label_idx)
            
    if len(y) == 0:
        print(f"  -> [Error] No images successfully loaded from {data_dir}.")
        return None, None, None
        
    print(f"  -> Done! Successfully extracted {len(y)} images in {time.time() - start_time:.2f} seconds.")
    return np.array(hog_features), np.array(flatten_features), np.array(y)

# ==========================================
# 2. MAIN PIPELINE FOR THE THREE DATASETS
# ==========================================
TRAIN_DIR = './train'
TEST_DIR = './test'

DATASETS = ['AffectNet', 'CKdataset', 'Ferr']

for dataset_name in DATASETS:
    print("\n" + "="*70)
    print(f"=== DATASET EXPERIMENT: {dataset_name.upper()} ===")
    print("="*70)
    
    train_path = os.path.join(TRAIN_DIR, dataset_name)
    test_path = os.path.join(TEST_DIR, dataset_name)
    
    print("[INFO] Loading Training Data...")
    X_hog_train, X_flat_train, y_train = load_data(train_path)
    
    if X_hog_train is None:
        continue
        
    if os.path.exists(test_path):
        print("\n[INFO] Test folder found! Loading Testing Data...")
        X_test_hog, X_test_flat, y_test = load_data(test_path)
        
        if X_test_hog is None:
            print("  -> [Error] Failed to load test data. Skipping this dataset.")
            continue
    else:
        print(f"\n[INFO] No test folder found for {dataset_name}. Using 80-20 internal split.")
        X_train_hog_split, X_test_hog, y_train_split, y_test = train_test_split(X_hog_train, y_train, test_size=0.2, random_state=42)
        X_train_flat_split, X_test_flat, _, _ = train_test_split(X_flat_train, y_train, test_size=0.2, random_state=42)
        
        X_hog_train = X_train_hog_split
        X_flat_train = X_train_flat_split
        y_train = y_train_split

    # ------------------------------------------
    # MODEL 1: SVM + HOG
    # ------------------------------------------
    print("\n[1] Training SVM Model (RBF Kernel) + HOG...")
    svm_model = SVC(kernel='rbf', random_state=42)
    svm_model.fit(X_hog_train, y_train)
    
    y_pred_svm = svm_model.predict(X_test_hog)
    acc_svm = accuracy_score(y_test, y_pred_svm)
    print(f"    => OVERALL SVM ACCURACY: {acc_svm * 100:.2f}%\n")
    print("    => DETAILED SVM REPORT (Per Class):")
    print(classification_report(y_test, y_pred_svm, target_names=['Happy', 'Sad']))
    
    # ------------------------------------------
    # MODEL 2: RANDOM FOREST + FLATTEN
    # ------------------------------------------
    print("\n" + "-"*40)
    print("[2] Training Random Forest Model + Pixel Flatten...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_flat_train, y_train)
    
    y_pred_rf = rf_model.predict(X_test_flat)
    acc_rf = accuracy_score(y_test, y_pred_rf)
    print(f"    => OVERALL RANDOM FOREST ACCURACY: {acc_rf * 100:.2f}%\n")
    print("    => DETAILED RANDOM FOREST REPORT (Per Class):")
    print(classification_report(y_test, y_pred_rf, target_names=['Happy', 'Sad']))
    
    # ------------------------------------------
    # CONCLUSION
    # ------------------------------------------
    print("\n--- CONCLUSION ---")
    if acc_svm > acc_rf:
        print(f"Best Overall: SVM (Higher by {((acc_svm - acc_rf) * 100):.2f}%)")
    elif acc_rf > acc_svm:
        print(f"Best Overall: Random Forest (Higher by {((acc_rf - acc_svm) * 100):.2f}%)")
    else:
        print("Best Overall: Tie")