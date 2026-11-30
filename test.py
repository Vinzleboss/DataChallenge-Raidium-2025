"""DICE sur l'entraînement vs la validation, pour diagnostiquer
sous-apprentissage (train bas) ou défaut de généralisation (train >> val).

Script autonome : n'importe PAS main.py (évite de recalculer les pseudo-labels).
Reconstruit exactement le même split que main.py (même SPLIT_SEED, même random_split).
"""
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, random_split

from config import (NUM_CLASSES, N_ANNOTATED, TRAIN_VAL_SPLIT, SPLIT_SEED,
                    ANNOTATED_LABELS_JSON, Y_TRAIN_CSV, TRAIN_IMAGES_DIR, device)
from model import UnetCNN, UnetCNN5            # adapte le nom du module
from data import CTDataset        # adapte : là où CTDataset est défini
from data import load_dataset        # adapte : là où load_dataset est défini

CHEMINS = {
    "ref": "/Users/vincenzo/DataChallenge_Raidium/models/Unet_profondeur_augmentee.pt",
    "weighted": "/Users/vincenzo/DataChallenge_Raidium/models/Weighted_CE.pt",
}
N_TRAIN_EVAL = 160
BATCH = 8


def dice_image(p, t, A):
    """DICE par classe (1..54), nan hors de A ou si absente de la prédiction ET de la vérité."""
    ligne = np.full(NUM_CLASSES, np.nan)
    for c in A:
        if c == 0:
            continue
        pc, tc = (p == c), (t == c)
        somme = pc.sum() + tc.sum()
        if somme > 0:
            ligne[c - 1] = 2 * (pc & tc).sum() / somme
    return ligne


@torch.no_grad()
def dice_par_classe(model, loader, L, device):
    model.eval()
    lignes = []
    for x, y, idx in loader:
        pred = model(x.to(device)).argmax(dim=1).cpu().numpy()
        for p, t, i in zip(pred, y.numpy(), idx.tolist()):
            lignes.append(dice_image(p, t, L[i]))
    with np.errstate(all="ignore"):
        return np.nanmean(np.stack(lignes), axis=0)


if __name__ == "__main__":
    with open(ANNOTATED_LABELS_JSON) as f:
        L = json.load(f)

    # --- données : uniquement les 800 annotées, vrais masques ---
    images = load_dataset(TRAIN_IMAGES_DIR)[:N_ANNOTATED]
    labels = pd.read_csv(Y_TRAIN_CSV, index_col=0)
    masks = labels.values.T.astype(np.uint8).reshape(-1, 256, 256)[:N_ANNOTATED]
    del labels

    # --- même split que main.py ---
    full = CTDataset(images, masks, range(N_ANNOTATED), transform=None)
    gen = torch.Generator().manual_seed(SPLIT_SEED)
    train_sub, val_sub = random_split(full, TRAIN_VAL_SPLIT, generator=gen)

    rng = np.random.default_rng(0)
    idx_train = rng.choice(list(train_sub.indices), size=N_TRAIN_EVAL, replace=False)
    train_eval = CTDataset(images, masks, idx_train, transform=None)
    val_eval = CTDataset(images, masks, list(val_sub.indices), transform=None)

    train_loader = DataLoader(train_eval, batch_size=BATCH, shuffle=False)
    val_loader = DataLoader(val_eval, batch_size=BATCH, shuffle=False)

    # --- évaluation ---
    res = {}
    for nom, chemin in CHEMINS.items():
        if chemin == "/Users/vincenzo/DataChallenge_Raidium/models/Weighted_CE.pt" :
            model = UnetCNN().to(device)
        else :
            model = UnetCNN5().to(device)
        model.load_state_dict(torch.load(chemin, map_location=device, weights_only=True))
        res[nom] = (dice_par_classe(model, train_loader, L, device),
            dice_par_classe(model, val_loader, L, device))
        del model

    print(f"\nDICE moyen — train ({N_TRAIN_EVAL} annotées, sans augmentation) vs val ({len(val_eval)})")
    print("modèle    | train  | val    | écart")
    for nom, (dt, dv) in res.items():
        print(f"{nom:9s} | {np.nanmean(dt):.4f} | {np.nanmean(dv):.4f} | {np.nanmean(dt) - np.nanmean(dv):+.4f}")

    print("\nPar classe (modèle weighted) — classes où l'écart train-val est le plus fort")
    dt, dv = res["weighted"]
    ecart = dt - dv
    ordre = np.argsort(np.nan_to_num(ecart, nan=-np.inf))[::-1]
    print("classe | train | val   | écart")
    for k in ordre[:15]:
        if np.isnan(ecart[k]):
            continue
        print(f"{k + 1:6d} | {dt[k]:.3f} | {dv[k]:.3f} | {ecart[k]:+.3f}")

    np.savez("train_vs_val_dice.npz",
             **{f"{n}_train": r[0] for n, r in res.items()},
             **{f"{n}_val": r[1] for n, r in res.items()})