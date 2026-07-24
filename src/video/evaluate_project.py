import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import sys

# Them duong dan src/video vao he thong de import de dang
sys.path.insert(0, os.path.dirname(__file__))
from emotion_analyzer import EmotionAnalyzer
from engagement_visualizer import EngagementVisualizer

def calculate_metrics_manual(y_true, y_pred):
    """
    Tinh toan thu cong Accuracy, Precision, Recall, F1-Score va Confusion Matrix
    de khong can phu thuoc vao thu vien sklearn.
    """
    tp = 0 # True Positive
    fp = 0 # False Positive
    tn = 0 # True Negative
    fn = 0 # False Negative
    
    for yt, yp in zip(y_true, y_pred):
        if yt == "Engaged" and yp == "Engaged":
            tp += 1
        elif yt == "Disengaged" and yp == "Engaged":
            fp += 1
        elif yt == "Disengaged" and yp == "Disengaged":
            tn += 1
        elif yt == "Engaged" and yp == "Disengaged":
            fn += 1
            
    total = len(y_true)
    accuracy = (tp + tn) / total if total > 0 else 0
    
    precision_engaged = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall_engaged = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_engaged = 2 * (precision_engaged * recall_engaged) / (precision_engaged + recall_engaged) if (precision_engaged + recall_engaged) > 0 else 0
    
    precision_disengaged = tn / (tn + fn) if (tn + fn) > 0 else 0
    recall_disengaged = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1_disengaged = 2 * (precision_disengaged * recall_disengaged) / (precision_disengaged + recall_disengaged) if (precision_disengaged + recall_disengaged) > 0 else 0
    
    macro_precision = (precision_engaged + precision_disengaged) / 2
    macro_recall = (recall_engaged + recall_disengaged) / 2
    macro_f1 = (f1_engaged + f1_disengaged) / 2
    
    cm = np.array([[tn, fp], [fn, tp]])
    
    return {
        "accuracy": accuracy,
        "precision": precision_engaged,
        "recall": recall_engaged,
        "f1_score": f1_engaged,
        "class_report": {
            "Engaged": {"precision": precision_engaged, "recall": recall_engaged, "f1": f1_engaged, "support": tp + fn},
            "Disengaged": {"precision": precision_disengaged, "recall": recall_disengaged, "f1": f1_disengaged, "support": tn + fp}
        },
        "macro_avg": {"precision": macro_precision, "recall": macro_recall, "f1": macro_f1},
        "confusion_matrix": cm,
        "raw": {"tp": tp, "fp": fp, "tn": tn, "fn": fn}
    }

def main():
    print("================================================================")
    print("BAT DAU CHUONG TRINH CHAY THU VA DANH GIA CHI SO DU DOAN...")
    print("================================================================")
    
    analyzer = EmotionAnalyzer()
    visualizer = EngagementVisualizer()
    
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "Dataset"))
    
    video_datasets = [
        {"path": os.path.join(base_dir, "Disengage", "Disengage1.mp4"), "label": "Disengaged"},
        {"path": os.path.join(base_dir, "Engaged", "Engaged2.mp4"), "label": "Engaged"},
        {"path": os.path.join(base_dir, "Engaged", "Engaged3.mp4"), "label": "Engaged"}
    ]
    
    y_true = []
    y_pred = []
    
    print("\n--- Dang trich xuat va phan tich cac video mau trong Dataset ---")
    
    for dataset in video_datasets:
        video_path = dataset["path"]
        true_label = dataset["label"]
        
        if not os.path.exists(video_path):
            print(f"Loi: Khong tim thay video tai: {video_path}")
            continue
            
        print(f"Phan tich: {os.path.basename(video_path)} | Nhan thuc te: {true_label}")
        
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        video_predictions = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            if frame_count % 15 != 0:
                continue
                
            result = analyzer.analyze_frame(frame)
            if result['has_face'] and result['emotion_probs'] is not None:
                state = visualizer.classify_state(result['emotion_probs'])
                video_predictions.append(state)
                y_true.append(true_label)
                y_pred.append(state)
                
        cap.release()
        
        if video_predictions:
            engaged_count = video_predictions.count("Engaged")
            disengaged_count = video_predictions.count("Disengaged")
            total = len(video_predictions)
            print(f"  -> Nhan dien {total} khung hinh chua mat.")
            print(f"  -> Ket qua du doan: Engaged = {engaged_count} ({engaged_count/total*100:.1f}%), Disengaged = {disengaged_count} ({disengaged_count/total*100:.1f}%)")
        else:
            print("  -> Canh bao: Khong phat hien duoc khuon mat nao.")
            
    if not y_true:
        print("Loi: Khong thu thap duoc du lieu du doan nao de danh gia.")
        return
        
    results = calculate_metrics_manual(y_true, y_pred)
    
    accuracy = results["accuracy"]
    precision = results["precision"]
    recall = results["recall"]
    f1 = results["f1_score"]
    cm = results["confusion_matrix"]
    rep = results["class_report"]
    macro = results["macro_avg"]
    
    print("\n================================================================")
    print("KET QUA DAT DUOC CUA TOAN DU AN (EVALUATION METRICS)")
    print("================================================================")
    print(f"Accuracy  (Do chinh xac tong the) : {accuracy*100:.2f}%")
    print(f"Precision (Do chinh xac du doan)   : {precision*100:.2f}%")
    print(f"Recall    (Do nhay / Thu hoi)      : {recall*100:.2f}%")
    print(f"F1-Score  (Diem F1)                : {f1*100:.2f}%")
    print("----------------------------------------------------------------")
    print("Bang bao cao phan loai chi tiet (Classification Report):")
    print(f"               precision    recall  f1-score   support")
    print(f"  Disengaged      {rep['Disengaged']['precision']:.2f}      {rep['Disengaged']['recall']:.2f}      {rep['Disengaged']['f1']:.2f}        {rep['Disengaged']['support']}")
    print(f"     Engaged      {rep['Engaged']['precision']:.2f}      {rep['Engaged']['recall']:.2f}      {rep['Engaged']['f1']:.2f}        {rep['Engaged']['support']}")
    print(f"    accuracy                          {accuracy:.2f}        {len(y_true)}")
    print(f"   macro avg      {macro['precision']:.2f}      {macro['recall']:.2f}      {macro['f1']:.2f}        {len(y_true)}")
    print("================================================================")
    
    os.makedirs(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "outputs")), exist_ok=True)
    output_img_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "outputs", "evaluation_metrics.png"))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. Bieu do cot
    metrics_list = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    values_list = [accuracy, precision, recall, f1]
    colors_list = ['#3498db', '#2ecc71', '#e67e22', '#9b59b6']
    
    bars = ax1.bar(metrics_list, values_list, color=colors_list, edgecolor='black', width=0.6)
    ax1.set_ylim(0, 1.1)
    ax1.set_ylabel('Score (0.0 - 1.0)', fontsize=12)
    ax1.set_title('Evaluation Metrics for Student Engagement Classification', fontsize=12, fontweight='bold', pad=15)
    ax1.grid(True, linestyle='--', alpha=0.5, axis='y')
    
    for bar in bars:
        height = bar.get_height()
        ax1.annotate(f'{height*100:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
                    
    # 2. Confusion Matrix Heatmap
    im = ax2.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax2)
    
    ax2.set(xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=["Disengaged", "Engaged"], 
            yticklabels=["Disengaged", "Engaged"],
            title='Confusion Matrix',
            ylabel='True Label',
            xlabel='Predicted Label')
           
    plt.setp(ax2.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    fmt = 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax2.text(j, i, format(cm[i, j], fmt),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12, fontweight='bold')
                    
    plt.suptitle('MODEL PERFORMANCE EVALUATION FOR CLASSROOM ENGAGEMENT', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    plt.savefig(output_img_path, dpi=150)
    plt.close()
    
    print(f"\nDa ve va luu bieu do ket qua tai: {output_img_path}")
    print("================================================================")

if __name__ == "__main__":
    main()
