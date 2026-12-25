# Architecture logicielle

> Comment le code est organisé et **pourquoi**. Pour l'architecture *du modèle*, voir les
> docstrings de `src/avt2_dwf/models/`. Pour celle *du papier* : https://arxiv.org/abs/2403.14974.

## 1. Principes directeurs

1. **Séparation des responsabilités** : données, modèle, entraînement, évaluation sont
   des sous-packages indépendants. Aucun ne connaît les détails internes des autres.
2. **Config-driven** : le comportement est piloté par des YAML Hydra, jamais par du code modifié.
3. **Le modèle ne touche jamais le disque** : il reçoit des tenseurs, renvoie des tenseurs.
4. **Scripts minces** : `scripts/*.py` parsent la config et délèguent ; zéro logique métier.
5. **Composants réutilisables** : les briques bas niveau vivent dans `models/components/`.

## 2. Arborescence et rôles

```
src/avt2_dwf/
├── data/
│   ├── preprocessing/   # vidéo brute → tenseurs sur disque (one-shot)
│   ├── datasets/        # torch Dataset (lit le disque précalculé)
│   ├── transforms.py    # augmentations
│   ├── splits.py        # 7:1:2 + test 1:1
│   └── dataloaders.py    # build_dataloader(cfg)
├── models/
│   ├── components/      # patch_embed (+PatchEmbed2D), attention, mlp, pos_embed, transformer_block, transformer_encoder
│   ├── face_transformer.py
│   ├── audio_transformer.py
│   ├── dwf.py
│   ├── classifier.py
│   └── avt2_dwf.py      # assemblage
├── training/            # trainer, losses, optim, tracking
├── evaluation/          # metrics, evaluator, predict, registry, compare (tableau + ROC), format_shortcut
└── utils/               # seed, logging, io (paths), config
```

## 3. Flux de données (runtime)

```
DataLoader ──► batch {video:(B,T,C,H,W), audio:(B,...), label:(B,)}
                 │
                 ▼
          AVT2DWF.forward()
                 │
   ┌─────────────┴─────────────┐
   ▼                           ▼
FaceTransformer            AudioTransformer
   │ F_class:(B,D)             │ A_class:(B,D)
   └─────────────┬─────────────┘
                 ▼
               DWF ──► W_F,(B,1)  W_A,(B,1)
                 ▼
        V = concat(W_F·F, W_A·A) :(B,2D)
                 ▼
            Classifier ──► logits:(B,2)
```

## 4. Frontières entre modules (contrats)

| Module | Entrée | Sortie | Ne fait PAS |
|--------|--------|--------|-------------|
| preprocessing | chemins vidéo bruts | fichiers tenseurs sur disque | apprentissage |
| datasets | chemins précalculés | dict de tenseurs | détection de visage |
| models | tenseurs | tenseurs / logits | I/O disque |
| training | modèle + dataloaders | checkpoints + logs | définir l'architecture |
| evaluation | modèle + dataloader | dict de métriques | entraîner |

## 5. Décisions structurantes (résumé)

| Décision | Pourquoi | Écarté |
|----------|----------|--------|
| Hydra/OmegaConf | composition d'expériences, overrides CLI | argparse, config.py |
| PyTorch vanilla | objectif pédagogique, tout visible | Lightning |
| ViT custom (visuel) | n-frame-wise spécifique au papier | timm clé-en-main |
| Preprocessing précalculé sur disque | S3FD/MFCC lents, éviter de recalculer | calcul à la volée |
| `src/`-layout + editable install | imports propres, packaging standard | flat layout |

## 6. Extensibilité

- **Nouveau dataset** : ajouter `data/datasets/<nom>.py` + `configs/data/<nom>.yaml`.
- **Nouveau backbone** : ajouter `models/<nom>.py`, le référencer dans la config modèle.
- **Nouvelle modalité** : nouvel encodeur + adapter le DWF pour N modalités.
- **Nouvelle loss** : ajouter dans `training/losses.py` + `configs/training`.

## 7. Ablations, robustesse, contrôles de fuite, FakeAVCeleb

- **Ablations** : `model=face_only`, `audio_only`, `concat` (et `*_small`) ; le champ `fusion` de la config
  modèle vaut `dwf` par défaut. L'encodeur inutilisé n'est pas construit : sa sortie ne dépend pas de son entrée.
- **Robustesse** : `scripts/preprocess_reencoded.py +reencode=<condition>` accepte aussi `bruit_gauss_s8`,
  `bruit_gauss_s16`, `redim_x0.5`, `redim_x0.25` (appliquées à tous les clips) ; la compression reste `tous_crf32`.
- **Fuites** : `scripts/check_leaks.py` signale un locuteur ou un fichier présent dans deux splits, et un écart de
  format (codec, débit, résolution) entre labels. Les dossiers d'images sont hachés par contenu. Le manifeste n'a pas de colonnes codec, débit, résolution (ses colonnes sont
  figées et la reprise d'un run les vérifie) : avec `+raw_root=<sources>` elles sont lues dans les fichiers (PyAV, Pillow) ; sans
  cela, ou si un label n'a pas la valeur (débit d'un dossier d'images), le champ est « non contrôlé », jamais « passé ».
- **Registre** : chaque évaluation écrit l'intervalle d'AUC par locuteur (refusé sous 5 locuteurs de test, avec la raison),
  le nombre de locuteurs et les scores par clip ; `scripts/compare_runs.py '+runs=[a,b]'` en tire un tableau et des courbes ROC.
- **FakeAVCeleb** : l'identité est le composant connexe des `idXXXXX` cités par le chemin et le nom de fichier.
  Le README public du corpus (https://github.com/DASH-Lab/FakeAVCeleb/blob/main/dataset/README.md) ne décrit que
  l'accès au téléchargement : ni l'arborescence, ni les noms de fichiers, ni `meta_data.csv`. Que les noms des faux
  contiennent une seconde identité (source et cible) n'est donc **pas établi** par une source publique ; le regroupement
  par composantes connexes est correct dans les deux cas et reste à confirmer sur le corpus réel. Un clip sans aucun `idXXXXX` est refusé (il formerait son propre groupe et fuirait) ;
  le nombre de composantes et la taille de la plus grande sont journalisés.
