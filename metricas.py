import os
import numpy as np
import nibabel as nib
import argparse
from sklearn.metrics import jaccard_score, f1_score, accuracy_score
import matplotlib.pyplot as plt

def compute_metrics(gt, pred):
    gt_flat = gt.flatten()
    pred_flat = pred.flatten()
    return {
        "IoU": jaccard_score(gt_flat, pred_flat, average='binary', zero_division=0),
        "Dice": f1_score(gt_flat, pred_flat, average='binary', zero_division=0),
        "Accuracy": accuracy_score(gt_flat, pred_flat)
    }

def remove_outliers(vals):
    arr = np.array(vals)
    q1, q3 = np.percentile(arr, [25,75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr
    mask = (arr >= lo) & (arr <= hi)
    return arr[mask], mask, lo, hi

def main():
    parser = argparse.ArgumentParser(
        description="Avaliação de segmentações 4D contra GT 3D (primeiro frame)")
    parser.add_argument('--gt_dir', type=str,
        default=r"C:/Users/paulo/Desktop/Dataset/database/testing",
        help="Diretório base das GTs")
    parser.add_argument('--pred_base', type=str,
        default=r"C:/Users/paulo/Desktop/volumes_4d_pred_{structure}",
        help="Pasta base das máscaras 4D preditas, use {structure} no nome")
    args = parser.parse_args()

    structures = ['vd','mio','ve']
    class_map = {'vd':1,'mio':2,'ve':3}

    # coletar IoU por estrutura
    all_iou, all_dice, all_acc = {}, {}, {}
    for s in structures:
        iou_list, dice_list, acc_list, pts = [], [], [], []
        pred_dir = args.pred_base.format(structure=s)
        for pid in range(101,151):
            patient = f"patient{pid}"
            gt_path   = os.path.join(args.gt_dir, patient, f"{patient}_frame01_gt.nii.gz")
            pred_path = os.path.join(pred_dir, f"pred_mask_{s}_{patient}_4d.nii.gz")
            if not os.path.exists(gt_path) or not os.path.exists(pred_path):
                print(f"⚠️ Arquivo ausente para {patient} ({s})")
                continue
            gt_nii   = nib.load(gt_path)
            gt_mask  = (gt_nii.get_fdata().astype(int)==class_map[s]).astype(np.uint8)
            pred_vol = nib.load(pred_path).get_fdata()
            pred_mask= pred_vol[...,0].astype(np.uint8)
            m = compute_metrics(gt_mask, pred_mask)
            iou_list.append(m['IoU'])
            dice_list.append(m['Dice'])
            acc_list.append(m['Accuracy'])
            pts.append(pid)
            print(f"✅ {s.upper()} {patient}: IoU={m['IoU']:.4f}, Dice={m['Dice']:.4f}, Acc={m['Accuracy']:.4f}")
        all_iou[s]  = iou_list
        all_dice[s]= dice_list
        all_acc[s] = acc_list

    # remover outliers e imprimir médias
    filt_iou = {}
    for s in structures:
        vals = all_iou[s]
        iou_filt, mask, lo, hi = remove_outliers(vals)
        filt_iou[s] = iou_filt
        removed = [p for p,v in enumerate(vals,101) if not mask[p-101]]
        if removed:
            print(f"\n⚠️ {s.upper()} outliers removidos (pacientes): {removed}")
            print(f"    intervalo: [{lo:.3f}, {hi:.3f}]")
        print(f"\n📊 MÉDIAS SEM OUTLIERS PARA {s.upper()}:")
        print(f" • IoU = {iou_filt.mean():.4f}")
        print(f" • Dice = {np.array(all_dice[s])[mask].mean():.4f}")
        print(f" • Acc = {np.array(all_acc[s])[mask].mean():.4f}\n")

    # ——— plots ———

    # 1) Boxplot COM outliers
    fig, ax = plt.subplots()
    ax.boxplot([all_iou[s] for s in structures],
               labels=[s.upper() for s in structures])
    ax.set_title("Distribuição de IoU (com outliers)")
    ax.set_ylabel("IoU")
    plt.tight_layout()
    plt.show()

    # 2) Boxplot SEM outliers
    fig, ax = plt.subplots()
    ax.boxplot([filt_iou[s] for s in structures],
               labels=[s.upper() for s in structures],
               showfliers=False)
    ax.set_title("Distribuição de IoU (sem outliers)")
    ax.set_ylabel("IoU")
    plt.tight_layout()
    plt.show()

    # 3) Diagrama de Diferença Crítica (IoU médio)
    # preparar ranks
    data_matrix = np.array([all_iou[s] for s in structures])
    # rank por coluna (paciente), menor rank=melhor IoU
    ranks = np.argsort(np.argsort(-data_matrix, axis=0), axis=0)+1
    avg_ranks = ranks.mean(axis=1)
    k,N = len(structures), ranks.shape[1]
    from math import sqrt
    q_alpha=2.343  # k=3, alfa=0.05
    cd = q_alpha*sqrt(k*(k+1)/(6.0*N))
    methods = [s.upper() for s in structures]
    order = np.argsort(avg_ranks)
    sorted_methods = [methods[i] for i in order]
    sorted_ranks   = avg_ranks[order]
    fig, ax = plt.subplots(figsize=(6,2))
    ax.hlines(1, 1, k, color='black')
    for m,r in zip(sorted_methods, sorted_ranks):
        ax.plot(r, 1, 'o')
        ax.text(r, 1.1, m, ha='center')
    # conectar métodos não-significativos
    for i in range(len(sorted_ranks)-1):
        if abs(sorted_ranks[i]-sorted_ranks[i+1]) <= cd:
            ax.hlines(1.05, sorted_ranks[i], sorted_ranks[i+1], linewidth=4)
    ax.set_xlim(1, k); ax.set_ylim(0.9,1.2); ax.set_yticks([])
    ax.set_xlabel("Average Rank (IoU)")
    ax.set_title("Critical Difference Diagram")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
