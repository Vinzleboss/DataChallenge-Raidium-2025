import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from config import NUM_CLASSES
from config import Y_TRAIN_CSV

## Création d'une fonction qui me permettra de pondérer efficacement les zones
## Problème : Les différentes classes n'ont pas la même taille et les grandes structures sont avantagées. Ainsi, je veux pouvoir permettre à chaque classe
# d'avoir le même poids. Les petites structures (glandes surrénales par exemple, pancréas ...) sont plus facilement pénalisées par le dice score, je dois alors avoir une précision maximale sur ces dernières.
# En effet, le dice score est le rapport entre 2 fois l'intersection entre pixels prédits et pixels "vrais" et la somme des pixels prédits et pixels vrais
# Un écart entre prédiction et ground truth pour une plus petite structure sera largement plus impactante que pour une grande structure comme le foie.
# Je vais donc faire une moyenne de la densité de pixels pour chacune de mes classes et ainsi calculer un coefficient de pondération par classe pour ma cross entropy modified qui me permettra de favoriser les petites structures sans impacter drastiquement les grosses

def densite_classe(classe, mask) :
    bool_classe = (mask == classe)
    densite = bool_classe.float().mean(dim=(1,2))
    return densite

mask_brut = pd.read_csv(Y_TRAIN_CSV, index_col=0) #masque de la forme 65536 x 2000

mask_refined = mask_brut.values.T.astype(np.uint8).reshape(-1,256,256)


mask_torch_labelled = torch.from_numpy(mask_refined[:800])
densite_classe_arr = np.zeros(54)

for i in range(1, NUM_CLASSES+1):
    d = densite_classe(i, mask_torch_labelled)
    d = d[d>0]
    densite_classe_arr[i-1] = d.median().item() if len(d)>0 else np.nan

del mask_brut
del mask_refined

poids_bruts = 1/densite_classe_arr #On teste avec l'inverse au début peut-être faudra-t-il adoucir cela. Aussi peut-être faudra-t-il mettre un poids devant la dice loss pour que dice et cross entropy comptent autant


poids_bruts = 54*poids_bruts
poids_normalises = poids_bruts/poids_bruts.mean()
poids_55 = np.concatenate(([1.0], poids_normalises))

def cross_entropy_modified(logits, y, A):
    poids_tensor = torch.from_numpy(poids_55).float().to(logits.device)
    B = logits.shape[0]
    A_mask = torch.zeros(B,NUM_CLASSES+1, dtype=torch.bool, device = logits.device)
    for i in range(B):
        A_mask[i, A[i]] = True

    A_maskextend = A_mask[:,:,None,None]
    logits_Abarre = logits.masked_fill(A_maskextend,float('-inf'))
    lse_Abarre = torch.logsumexp(logits_Abarre, dim=1)
    lse_all = torch.logsumexp(logits, dim=1)
    neglogSall = lse_all - lse_Abarre

    y0 = y == 0
    neglogS = torch.sum(neglogSall*y0, dim=(1,2))
    weights = torch.sum(y0, dim=(1,2))
    modifiedentropy = 1/weights.clamp(min=1) * neglogS

    ydiff0 = y !=0
    classicentropall = F.cross_entropy(logits,y,weight = poids_tensor ,reduction="none")

    classicentrop = torch.sum(classicentropall*ydiff0, dim=(1,2))
    weightsent = torch.sum(poids_tensor[y]*ydiff0, dim=(1,2))
    entrop = 1/weightsent.clamp(min=1e-1) * classicentrop

    lossall = entrop + modifiedentropy
    loss = torch.sum(lossall) * 1/B

    return loss

def soft_dice_loss(logits, y, A, epsilon = 1.0):
    B = logits.shape[0]
    A_mask = torch.zeros(B, NUM_CLASSES+1, dtype=torch.bool, device = logits.device)
    for i in range(B):
        A_mask[i,A[i]] = True
    A_mask[:,0] = False
    prob_pred = F.softmax(logits, dim = 1)
    H,W = y.shape[1:]
    y_groundtruth = torch.zeros(B,NUM_CLASSES+1, H,W, device=logits.device, dtype=torch.float)
    for c in range(1,NUM_CLASSES+1):
        y_groundtruth[:,c] = (y==c)

    pred = torch.sum(prob_pred, dim=(2,3))
    truth = torch.sum(y_groundtruth, dim=(2,3))
    intersect = torch.sum(prob_pred*y_groundtruth, dim=(2,3))

    dice_c = (2*intersect + epsilon)/(pred+truth+epsilon)

    dice_c_real = A_mask.to(torch.float)*dice_c
    weight = torch.sum(A_mask).clamp(min=1)

    dice_score = 1/weight * torch.sum(dice_c_real)
    return 1 - dice_score
    

def CE_Modified_plus_DiceLoss(logits, y, A) :
    return soft_dice_loss(logits,y,A) + cross_entropy_modified(logits,y,A)


