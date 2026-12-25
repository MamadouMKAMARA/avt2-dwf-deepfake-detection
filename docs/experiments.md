# Journal des expériences

> **Note (2026-12).** Les entrées ont été écrites au moment des runs. Le 0,998 AUC se lit avec les réserves
> du README, section [How far to trust the 0.998](../README.md#how-far-to-trust-the-0998) : raccourci de format
> confirmé (entrée du 2026-12-22), séparation d'identité partielle, une seule graine et 140 clips de test (7 locuteurs),
> calibration faible, apport de la fusion non prouvé. Pour la publication, seules des mentions de
> lieu, de source de téléchargement et de contexte ont été neutralisées ; les résultats sont inchangés.

> Une entrée par run significatif. Le plus récent en haut. Ne pas éditer les entrées
> passées (historique immuable) ; ajouter une nouvelle entrée si on relance.

## Protocole des expériences à lancer

> État au 2026-12-25 : seuls les **intervalles des trois modèles réentraînés (E2, sans réentraînement)** sont faits,
> voir l'entrée du 2026-12-25 ; le reste n'est pas lancé. Ce protocole est écrit avant les mesures (étapes E1 à E4 et E6). Les commandes ont été vérifiées en syntaxe seulement (`bash -n` sur les
> `.sbatch`, `--cfg job` de Hydra sur chaque script avec ses surcharges) ; aucun entraînement n'a été lancé pour
> cela. Les chemins `<...>` sont des placeholders. Choix sur la validation, jamais sur le test.

### Règles communes

- **Intervalle** : 95 %, par rééchantillonnage des locuteurs de test (1 000 tirages, mêmes tirages pour toutes
  les conditions d'un même run). Refusé sous 5 locuteurs, avec la raison. À écrire **à côté de chaque intervalle** :
  le nombre de locuteurs de test (colonne `n_test_speakers` du registre `results/registry.csv`).
- **Tableau d'AUC par locuteur**, à joindre à chaque résultat (DF-TIMIT : environ 7 locuteurs de test, donc
  des intervalles larges). Les scores par clip sont dans `outputs/predictions/<run>/test_best.csv`
  (colonnes `id,label,speaker,margin_fake`) :

  ```bash
  python - outputs/predictions/<run>/test_best.csv <<'PY'
  import csv, sys, collections
  from sklearn.metrics import roc_auc_score
  by = collections.defaultdict(lambda: ([], []))
  for r in csv.DictReader(open(sys.argv[1])):
      by[r["speaker"]][0].append(int(float(r["label"])))
      by[r["speaker"]][1].append(float(r["margin_fake"]))
  for s, (y, m) in sorted(by.items()):
      print(s, len(y), f"{roc_auc_score(y, m):.3f}" if len(set(y)) == 2 else "n/a (un seul label)")
  print(len(by), "locuteurs de test")
  PY
  ```

- **Graines** 42, 1 et 2 ; la graine change aussi les locuteurs du test : le dire à côté de chaque score.
- **Avant d'interpréter** : `orig` doit redonner le score connu du run (0,998 / 0,858 pour les modèles de juin) sur 140 clips et 7 locuteurs
  (graine 42) ; sinon rien n'est interprété.
- **Comparer des runs** : `python scripts/compare_runs.py '+runs=[a,b]'` (tableau Markdown et courbes ROC).

### E1 — Intervalles par locuteur des trois modèles existants

- **Question** : quelle est la précision réelle de 0,858 (gelé), 0,998 (fine-tuné) et 0,587 (DFDC) ?
- **Mesure principale** : AUC test et intervalle par locuteur, avec le nombre de locuteurs, pour chaque modèle ;
  tableau d'AUC par locuteur. Aucun réentraînement.
- **Commandes** (`GROUP` comme à l'entraînement ; graine 42 par défaut) :

  ```bash
  sbatch --export=ALL,MODEL=avt2_dwf,RUN=<run_gele> slurm/evaluate.sbatch
  sbatch --export=ALL,MODEL=avt2_dwf,RUN=<run_finetune> slurm/evaluate.sbatch
  sbatch --export=ALL,MODEL=avt2_dwf,RUN=<run_finetune>,DATA=dfdc,GROUP=false,CROSS=true slurm/evaluate.sbatch
  ```

- **Réserve DFDC** : le manifeste n'a pas d'identité (`group_split: false`) ; chaque clip est alors son propre
  « locuteur ». L'intervalle DFDC rééchantillonne des clips, pas des personnes : à écrire comme tel, avec le nombre
  de clips.
- **Réussite** : trois lignes avec intervalle et nombre de locuteurs. **Arrêt** : `orig` ne redonne pas 0,858 ou
  0,998 (installation ou découpage différents).
- **Durée** : évaluation seule, moins de 30 min par modèle (limite du `.sbatch`), plus le prétraitement de DF-TIMIT
  (~46 min au dernier passage) et celui de DFDC (durée non mesurée).

### E2 — Trois graines du modèle complet

- **Question** : le 0,998 est-il un coup de chance ?
- **Données** : alignées (vrais en H.264 CRF 23, faux inchangés), le raccourci étant confirmé. Option sans
  recalcul d'entraînement : évaluer les trois checkpoints du 2026-12-22 (**fait** le 2026-12-25).
  `slurm/evaluate.sbatch` ne transmet ni la graine ni `data.processed_root` : lancer la commande à la main, dans un job
  GPU, une fois par graine :

  ```bash
  python scripts/evaluate.py model=avt2_dwf +run_name=<run> seed=<graine> data.processed_root=data/processed/dftimit_vrais_h264 model.face_transformer.pretrained=null
  ```

  Option avec réentraînement (nouveaux checkpoints, nouveaux scores) :

  ```bash
  python scripts/preprocess_reencoded.py +reencode=vrais_h264     # une fois, dans un job GPU (S3FD)
  sbatch --array=0-2 --export=ALL,PROCESSED=data/processed/dftimit_vrais_h264 slurm/ablation.sbatch
  ```

- **Mesure principale** : AUC test aligné par graine, moyenne et étendue, intervalle par locuteur de chaque graine,
  nombre de locuteurs, tableau par locuteur. Complément : test d'origine.
- **Lecture fixée avant** : moyenne au-dessus de 0,90, le modèle détecte surtout les visages truqués ; sous 0,70, le
  0,998 reposait surtout sur le format ; entre les deux, les deux jouent.
- **Réussite** : trois runs terminés avec intervalles. **Arrêt** : un run échoue deux fois (erreur technique) :
  corriger avant de relancer ; ne pas remplacer un score sans le dire.
- **Durée** : ~35 min par run sur 3090 (≈ 2,5 min par époque, arrêt vers l'époque 13) ; ~4 h 30 par run sur P100
  (20 min par époque), 4 jobs en parallèle.

### E3 — Ablations : visage seul, audio seul, concaténation contre DWF

- **Question** : la fusion DWF sert-elle ? Sur DF-TIMIT l'audio n'est pas truqué : l'audio seul doit rester au hasard.
- **Variantes** : `avt2_dwf` (les 3 runs d'E2), `face_only`, `audio_only`, `concat`, 3 graines chacune,
  soit 12 runs dont 9 nouveaux. Même recette que E2 pour toutes (ImageNet, lr 2e-5, batch 4) ; pour `audio_only`
  cette recette n'est pas réglée : le dire si le score est bas.
- **Ordre, pour que la règle d'arrêt serve** : lancer `audio_only` d'abord, lire, puis le reste.

  ```bash
  sbatch --array=6-8 --export=ALL,PROCESSED=data/processed/dftimit_vrais_h264 slurm/ablation.sbatch   # audio_only
  # lire l'AUC test de audio_only, puis seulement :
  sbatch --array=3-5,9-11%4 --export=ALL,PROCESSED=data/processed/dftimit_vrais_h264 slurm/ablation.sbatch
  python scripts/compare_runs.py '+runs=[abl_dftimit_avt2_dwf_s42,abl_dftimit_face_only_s42,abl_dftimit_audio_only_s42,abl_dftimit_concat_s42]'
  ```

- **Mesure principale** : AUC test par variante, moyenne et étendue sur les 3 graines, intervalle par locuteur,
  nombre de locuteurs, tableau par locuteur. Si E2 a utilisé un autre nom de run (`TAG=...`), passer le même `TAG`.
- **Arrêt** : **audio seul au-dessus de 0,60 d'AUC test sur DF-TIMIT = fuite à chercher** avant de continuer :
  `python scripts/check_leaks.py data=dftimit data.processed_root=data/processed/dftimit_vrais_h264`, puis écart de format entre labels (codec, débit) y compris côté audio.
- **Réussite** : 12 runs avec intervalles ; audio seul compatible avec 0,5. Pas de conclusion « DWF meilleure »
  si les étendues des 3 graines se recouvrent.
- **Durée** : 9 runs nouveaux ~5 h sur 3090 ; sur P100 ~4 h 30 par run, trois vagues de 4 jobs au plus.

### E4 — FakeAVCeleb, split par identité

- **Question** : sur un corpus où l'audio peut être truqué, le DWF et l'audio comptent-ils ?
- **Préalable** : accès FakeAVCeleb (formulaire) ; espace disque vérifié (le prétraitement complet de DFDC
  avait échoué faute de place). La structure des noms de fichiers n'est **pas établie** par une source publique :
  regarder le corpus avant tout.
- **Étapes** :

  ```bash
  sbatch --export=ALL,DATA=fakeavceleb,MAX_CLIPS=100 slurm/preprocess.sbatch               # mesure du temps sur 100 clips
  python scripts/check_leaks.py data=fakeavceleb +raw_root=<dossier des fichiers sources>   # sortie 1 = fuite
  sbatch --export=ALL,DATA=fakeavceleb slurm/preprocess.sbatch
  python scripts/check_leaks.py data=fakeavceleb +raw_root=<dossier des fichiers sources>   # sur le manifeste final
  sbatch --array=0-11%4 --export=ALL,DATA=fakeavceleb,PROCESSED=data/processed/fakeavceleb slurm/ablation.sbatch
  ```

- **Mesure principale** : AUC test par variante, moyenne et étendue, intervalle par **identité** (composante connexe
  des `idXXXXX`), nombre d'identités de test, tableau par identité.
- **Réussite** : `check_leaks` sans fuite ; 12 runs avec intervalles. **Arrêt** : un `idXXXXX` manque dans un nom
  de clip (le script refuse), un locuteur ou un fichier dans deux splits, ou moins de 5 identités de test.
- **Durée** : à mesurer sur 100 clips (le plan ne donne pas d'estimation) ; ensuite 12 runs au rythme d'E3.

### E6 — Robustesse : compression, bruit, redimensionnement

- **Question** : que devient l'AUC sous compression forte, bruit gaussien et redimensionnement ?
- **Conditions** (tous les clips, vrais et faux) : `tous_crf32`, `bruit_gauss_s8`, `bruit_gauss_s16`, `redim_x0.5`,
  `redim_x0.25` ; références `orig` et le format d'entraînement (`vrais_h264`).
- **Commandes** :

  ```bash
  jid=$(sbatch --parsable --array=0-4 --export=ALL,STAGE=preprocess slurm/robustness.sbatch)
  sbatch --dependency=afterok:$jid --array=0 \
      --export=ALL,STAGE=evaluate,MODEL=avt2_dwf,RUN=<run_name>,SEED=42,REFERENCE=vrais_h264 slurm/robustness.sbatch
  ```

- **Mesure principale** : AUC test par condition avec intervalle par locuteur, et intervalle de la différence avec
  `orig` (mêmes tirages, donc appariés), nombre de locuteurs, tableau par locuteur pour chaque condition.
- **Réussite** : toutes les conditions évaluées sur les mêmes 140 clips et 7 locuteurs. **Arrêt** : les dossiers ne
  listent pas les mêmes clips (le script s'arrête) ; `orig` ne redonne pas le score du run.
- **Durée** : prétraitement ~46 min par condition, 5 en parallèle ; évaluation des conditions : à mesurer.

### Tout enchaîner en une commande

- Avec SLURM : `python scripts/run_all_experiments.py --run-gele <run> --run-finetune <run>` (fuites, E1, E2, E3 avec la règle d'arrêt audio seul > 0,60 puis E6, tableaux avec `compare_runs`) ; code de sortie 3 et « fuite à chercher » si la règle s'applique.
- `--dry-run` affiche et valide toutes les commandes sans rien lancer ; E4 (FakeAVCeleb) reste hors de la chaîne ; DFDC seulement avec `--with-dfdc`.
- `--synthetic [--audio-auc 0.65]` fait tourner toute la chaîne sur de fausses données dans un dossier temporaire, sans SLURM.

### Avant de lancer

- Installer le paquet et vérifier que PyTorch voit le GPU ; sans réseau sur les nœuds de calcul, charger à l'avance les
  poids ImageNet et le détecteur S3FD.
- Adapter les scripts `slurm/` (voir `slurm/README.md`) et prévoir la place : un dossier prétraité par condition.
- Vérifier que la graine 42 donne 140 clips de test et 7 locuteurs, et que `check_leaks` ne signale rien.
- Ordre : E1, E2, E3 (audio seul d'abord), E6, E4.

---

## Convention de nommage des runs

`<date>_<dataset>_<variante>_<seed>` — ex. `2024XXXX_dftimit_full_s42`.
Le dossier Hydra correspondant : `outputs/runs/<timestamp>/`.

## Tableau de synthèse

| Run ID | Dataset | Variante | ACC (val) | AUC (val) | Cible | Statut | Config |
|--------|---------|----------|-----|-----|-------|--------|--------|
| 20260617_dftimit_small | DF-TIMIT (LQ+HQ) | full, split **leaky** | ~0,85 | **~0,90\*** | — | ⚠️ exploratoire | `avt2_dwf_small` |
| 20260619_dftimit_small_leaky | DF-TIMIT (LQ+HQ) | full, split **leaky** | ~0,80 | **~0,888\*** | — | ⚠️ fuite | `avt2_dwf_small` |
| 20260619_dftimit_small_grouped | DF-TIMIT (LQ+HQ) | full, split **groupé** | ~0,58 | **~0,52** | — | ✅ honnête | `avt2_dwf_small` |
| 20260619_dftimit_paper_leaky | DF-TIMIT (LQ+HQ) | config **papier**, leaky | ~0,60 | ~0,37 | — | sous-apprend | `avt2_dwf` |
| 20260620_dftimit_grouped_imagenet_frozen | DF-TIMIT (LQ+HQ) | config papier, **ImageNet gelé**, **groupé** | **0,643 (test)** | **0,858 (test)** / ~1,0 (val pic) | ~0,98-1,0 | ✅ honnête | `avt2_dwf` + imagenet |
| 20260620_dftimit_grouped_imagenet_finetuned | DF-TIMIT (LQ+HQ) | config papier, **ImageNet full fine-tuning** (lr 2e-5), **groupé** | **0,700 (test)** | **0,998 (test)** / ~1,0 (val) | ~0,98-1,0 | ✅ honnête | `avt2_dwf` + imagenet |
| 20260621_crossdataset_dftimit_to_dfdc | **DF-TIMIT → DFDC** (zéro-shot) | éval cross-dataset du modèle full-FT (v0.3) | **0,586** | **0,587** | — | ✅ chute attendue | `avt2_dwf` (v0.3) |

\* **`val_auc` gonflé** : split stratifié mais **non groupé par locuteur** (fuite d'identité) +
surapprentissage (train_loss ~0,01). Chiffre **non comparable au papier**. Le run **groupé** (~0,52)
révèle que ce ~0,89 est **quasi entièrement de la fuite** — voir l'entrée détaillée ci-dessous.

\*\* `val_acc`/`val_loss` incohérents avec l'AUC = **mauvaise calibration** (sépare bien les scores,
seuil 0,5 non optimal sur val 62 % fake). L'AUC (séparabilité) est la métrique fiable ici.

> Variantes : `full`, `visual_only`, `av_concat`, `patchwise`, `cross_<A>_to_<B>`.

---

### 20261225_dftimit_intervalles_alignes — Intervalles par locuteur des trois modèles réentraînés
- **Date :** 2026-12-25 · GPU (P100, 7 min 39 pour six évaluations) · aucun réentraînement.
- **Objectif :** ajouter un intervalle à 95 % aux scores du 2026-12-22 (1 000 tirages des locuteurs de test).
- **Contrôle :** les six AUC du 2026-12-22 sont retrouvées ; 140 clips et 7 locuteurs par test.

  | Graine | AUC aligné | IC 95 % | AUC d'origine | IC 95 % |
  |---|---|---|---|---|
  | 42 | 0,771 | [0,627 ; 0,923] | 0,791 | [0,657 ; 0,932] |
  | 1 | 0,928 | [0,806 ; 0,993] | 0,952 | [0,877 ; 0,996] |
  | 2 | 0,947 | [0,897 ; 0,997] | 0,963 | [0,914 ; 1,000] |

- **AUC par locuteur** (clips alignés, environ 20 clips chacun ; n/a = vrais clips seulement) :
  - graine 42 : faks0 1,000 · felc0 0,645 · fjas0 0,525 · mccs0 0,891 · mcem0 0,958 · mdbb0 0,793 · mreb0 n/a ;
  - graine 1 : fdac1 1,000 · felc0 0,808 · fjas0 0,573 · fpkt0 n/a · mdab0 1,000 · mrjo0 0,855 · mwbt0 1,000 ;
  - graine 2 : fcmh0 1,000 · fdrd1 0,873 · fjre0 0,986 · mdab0 1,000 · mgwt0 1,000 · mmdm2 1,000 · mtas1 n/a.
- **Lecture :** les trois modèles restent au-dessus du hasard. Certains locuteurs sont bien plus difficiles (fjas0 près
  du hasard dans ses deux tests), ce qui peut expliquer une partie de l'écart entre graines ; non démontré, car la
  graine change aussi l'entraînement.
- **Limites :** intervalles qui se recouvrent ; 18 locuteurs distincts sur les trois tests (trois reviennent deux fois),
  donc pas d'intervalle pour la moyenne de 0,882.
- **Correction de l'entrée `20260619_dftimit_split_comparison` :** les ~0,888 (ép. 48) et ~0,52 (ép. 19) n'étaient pas les
  meilleurs scores de validation. Les checkpoints enregistrent **0,902 (ép. 39)** pour le split leaky et
  **0,632 (ép. 9)** pour le split groupé, soit un écart de 0,27 et non 0,37. En test, le modèle groupé donne 0,556
  (réévalué le 2026-12-22). Le README utilise ces valeurs.
- **Essai du 2026-12-23 :** `preprocess_reencoded.py` (`tous_crf23`) lancé sur DF-TIMIT, arrêté à 244 clips sur 1 070, sans score.

---

### 20261222_dftimit_format_aligne — Raccourci de format confirmé ; réentraînement aligné : test AUC 0,882 en moyenne
- **Date :** 2026-12-22 · GPU (P100, ~20 min/epoch, batch 4).
- **Objectif :** savoir si le 0,998 vient du format des fichiers (vrais en JPEG, faux en H.264).
- **Test sans réentraînement** (mêmes 140 clips que le 0,998, 7 personnes, intervalles à 95 % par personne) :

  | Clips de test | Full-FT | Gelé |
  |---|---|---|
  | Origine | 0,998 [0,994 ; 1,000] | 0,858 [0,783 ; 0,976] |
  | Tous en H.264 CRF 23 | 0,748 [0,615 ; 0,892] | 0,682 [0,535 ; 0,843] |
  | Vrais seuls en H.264 CRF 23 | 0,667 [0,497 ; 0,835] | 0,643 [0,467 ; 0,806] |
  | Tous en H.264 CRF 32 | 0,595 [0,417 ; 0,771] | 0,536 [0,361 ; 0,672] |

- **Réentraînement** (vrais en H.264 CRF 23, faux inchangés, recette full-FT identique, 140 clips de test par graine) :

  | Graine | AUC test aligné | ACC test aligné | AUC test d'origine |
  |---|---|---|---|
  | 42 | 0,771 | 0,700 | 0,791 |
  | 1 | 0,928 | 0,829 | 0,952 |
  | 2 | 0,947 | 0,843 | 0,963 |
  | Moyenne | **0,882** | 0,790 | 0,902 |

- **Lecture :** une part importante du 0,998 tenait au format. Réentraîné sans cet écart, le modèle garde un signal utile.
- **Limites :** 3 graines ; la graine change aussi les personnes du test ; pas d'intervalle pour les modèles
  réentraînés ; formats rapprochés mais pas identiques ; pas encore testé sur DFDC.
- **Scripts** (ajoutés au dépôt le 2026-12-23, commandes dans le README) : `scripts/preprocess_reencoded.py`
  (`tous_crf23`, `vrais_h264`, `tous_crf32`) et `scripts/evaluate_format_shortcut.py`.
  - Test sans réentraînement : mêmes réglages d'encodage et même calcul d'intervalle que le script utilisé. Appliqué
    aux scores par clip d'origine (hors dépôt), le calcul redonne les AUC et les intervalles des deux modèles.
  - Différences : le script d'origine ne prétraitait que les 140 clips de test ; la nouvelle version traite tous
    les clips, car `evaluate.py` et l'évaluation recalculent le découpage à partir du manifeste. Le CRF des vrais
    n'est plus réglable par variable d'environnement.
  - Réentraînement : le script de préparation des données n'est pas dans le dépôt. `vrais_h264` suit le protocole
    décrit ci-dessus, mais ce n'est pas la commande qui a produit les scores publiés.
  - Pas encore exécutés sur DF-TIMIT (essais sur de petites données synthétiques seulement).

---

### 20260621_crossdataset_dftimit_to_dfdc — Cross-dataset : 0,998 → 0,587 (la généralisation ne tient pas)
- **Date :** 2026-06-21 · GPU.
- **Objectif :** mesurer la **généralisation inter-jeux** — prendre le meilleur modèle DF-TIMIT (full-FT,
  test AUC 0,998) et l'évaluer **tel quel (zéro-shot)** sur un autre dataset, **DFDC**.
- **Protocole :** ~290 clips DFDC (sous-ensemble du jeu, labels officiels via metadata.csv ;
  preprocessing identique S3FD+MFCC) ; éval avec `data.train_split=0 val=0 test=1.0` (tout en test), balance 1:1,
  `pretrained=null` (poids du checkpoint). Aucun ré-entraînement.
- **Résultat :** **test AUC 0,587 / ACC 0,586** ≈ **hasard**. Chute de **~0,41 AUC** vs intra-DF-TIMIT (0,998).
- **Lecture :** le modèle a appris des artefacts **spécifiques à DeepfakeTIMIT** (méthode de faceswap datée),
  pas des indices **généralisables** ; + fort **écart de domaine** (DFDC = réel, varié, autres techniques,
  audio non truqué). ⇒ **démonstration empirique du défi central du papier** : *intra-dataset facile,
  cross-dataset difficile*. Justifie l'entraînement **multi-dataset** + le **DWF** (robustesse) du papier.
- **Limites du run :** sous-ensemble DFDC modeste (~290 clips, le preprocessing complet n'a pas abouti, faute d'espace
  disque) ; 1 seed ; éval visuelle dominante (audio DFDC non truqué → DWF peu sollicité). Le **sens** du
  résultat (chute nette) est robuste malgré ces limites.
- **Décision / suites :** pour *réduire* l'écart cross-dataset → **entraîner sur plusieurs datasets**
  (FakeAVCeleb/DFDC) comme le papier, pas seulement DF-TIMIT. C'est la voie naturelle (Option A).

---

### 20260620_dftimit_grouped_imagenet_finetuned — Full fine-tuning : test AUC 0,998 (honnête)
- **Date :** 2026-06-20/21 · GPU (3090, ~2,5 min/epoch, batch 4).
- **Objectif :** comparer le **full fine-tuning** (backbone ImageNet **dégelé**, lr bas) au **gel** (0,858).
- **Config :** `model=avt2_dwf`, `pretrained=imagenet`, `freeze_face_backbone=false`, **lr 2e-5** (bas, pour
  ne pas casser les features pré-entraînées), split **groupé**, cosine+warmup, early-stop patience 10.
- **Résultat TEST (1:1, `best.pt` epoch 3) :** **ACC 0,700 | AUC 0,998.** (`val_auc` 1,0 atteint dès
  l'epoch 3 ; `train_loss`→0 ensuite = mémorisation, mais le **best.pt sélectionné à l'epoch 3** est *avant*
  le sur-apprentissage → généralise.)
- **Comparaison (split groupé honnête, test) :** from-scratch ~0,52 → **gelé 0,858** → **full-FT 0,998**.
  Le full fine-tuning **gagne largement** : geler garde des features **ImageNet génériques** (plafond 0,86),
  alors que dégeler **spécialise** le backbone sur les artefacts de faceswap → 0,998.
- **Mise à jour de la lecture (important) :** sur le split **anti-fuite**, un modèle **pré-entraîné +
  fine-tuné** atteint ~**0,998** = **ballpark du papier (~98-100 %), mais honnêtement**. ⇒ la **fuite de
  locuteur** gonflait surtout les modèles **faibles/from-scratch** (qui se rabattaient sur l'identité → 0,52
  en honnête) ; un modèle **fort** trouve les **vrais artefacts** → haute AUC **même sans fuite**. Donc le
  ~99 % du papier est **plausiblement réel** (pas seulement de la fuite). Nuance par rapport à l'hypothèse
  de l'entrée `20260619_dftimit_split_comparison`.
- **Limites :** **intra-dataset** (cross-dataset = vraie épreuve, non fait) ; calibration (ACC 0,70 < AUC
  0,998, seuil non optimal) ; 1 seed ; `best.pt` epoch 3 (très tôt → vérifier la robustesse sur d'autres seeds).
- **Décision / suites :** **meilleur modèle DF-TIMIT = full-FT (test AUC 0,998)** ; suite = cross-dataset
  (Option A, FakeAVCeleb) pour la généralisation inter-jeux.

---

### 20260620_dftimit_grouped_imagenet_frozen — Pretraining ImageNet : le hasard → ~1,0 (honnête)
- **Date :** 2026-06-20 · GPU (P100, ~19,5 min/epoch, batch 2).
- **Objectif :** voir si un **backbone visuel pré-entraîné (ImageNet ViT-B/16, gelé)** permet à la config
  **papier** de dépasser le hasard sur le split **groupé** (honnête), là où le from-scratch échouait (0,52).
- **Config :** `model=avt2_dwf` (ViT-B 136 M), `face_transformer.pretrained=imagenet`,
  `freeze_face_backbone=true` (backbone gelé ; entraînés : `pos_embed` visage + audio from-scratch + DWF +
  classif), split **groupé**, AdamW lr 1e-4 + cosine, batch 2, early-stop patience 10 (sur `val_auc`).
- **Résultats (val) :** `train_loss` ~0,2-0,35 (apprend, vs ~ln2 from-scratch) ; **`val_auc` pic ~1,0**
  (≈ epoch 13 ; plage 0,92-0,9995 sur les epochs 15-23) ; early-stop epoch 23. `val_acc`/`val_loss`
  incohérents (calibration, cf. note \*\*).
- **Lecture :** énorme saut vs le from-scratch groupé (**0,52 → ~1,0**). Le pretraining débloque à la fois
  l'**optimisation** ET la **généralisation** : sur **locuteurs inconnus**, le modèle détecte les deepfakes
  à AUC quasi-parfaite. ⇒ le 0,52 venait du **from-scratch sur trop peu de données**, pas d'une fatalité
  « DF-TIMIT = que de la fuite ». On rejoint le **ballpark du papier** (~98-100 % intra), **mais avec un
  split anti-fuite assumé**. Tranche la question « pré-entraîné ou from-scratch ? » : **pré-entraîné, clairement.**
- **Pourquoi c'est plausible (pas suspect) :** DeepfakeTIMIT = faceswap daté aux artefacts assez constants
  → détectables inter-locuteurs par des features visuelles génériques (ImageNet). L'audio DF-TIMIT n'est
  **pas truqué** → la discrimination vient bien du **visuel**.
- **Résultat TEST (officiel, 1:1, 70/70, `best.pt` epoch 13) :** **ACC 0,643 | AUC 0,858.** L'écart
  **val 1,0 → test 0,858** est attendu : `val_auc` = métrique de **sélection** (early-stop) sur une petite
  val (130 clips) → optimiste ; le **test est le chiffre non biaisé**. `ACC 0,64` < `AUC 0,86` = mauvaise
  calibration (seuil). vs papier ~98-100 % : en dessous, mais (a) **split groupé anti-fuite** (le papier
  probablement non → fuite incluse), (b) backbone **gelé** + peu de tuning + audio from-scratch + 1 seed.
- **Limites :** (1) **intra-dataset** → la vraie épreuve reste le **cross-dataset (Table III)**, non testé ;
  (2) calibration (AUC fiable, pas l'ACC) ; (3) 1 seed.
- **Décision / suites :** (a) **chiffre honnête de référence = test AUC 0,858** (vs 0,52 from-scratch) ;
  (b) variante **full fine-tuning** (sans gel, lr bas) pour comparer ; (c) à terme cross-dataset (Option A).

---

### 20260619_dftimit_split_comparison — Split groupé vs leaky (la fuite, mesurée)
- **Date :** 2026-06-19 · GPU (3090).
- **Objectif :** quantifier la **fuite de locuteur** en comparant, **à code/seed identiques**, le split
  stratifié-par-label (leaky) au split **groupé par locuteur** (honnête). On ne change *que* `data.group_split`.
- **Config commune :** `model=avt2_dwf_small` (patch 32 → 1470 tokens, embed_dim 384, depth 6 ; 20 M params),
  AdamW lr 1e-4 + cosine (warmup 5), CE, ≤50 epochs (early-stop patience 10 sur `val_auc`), batch 8, seed 42,
  test balance 1:1. Données : 1070 clips (430 real / 640 fake).
- **Équilibre des splits (groupé) :** train {fake 440, real 310} · val {fake 80, real 50} · test 70/70 (1:1).
  Les 3 splits contiennent les 2 labels ; ratios ≈ 70/12/18 (placement de **locuteurs entiers**).
- **Résultats (val) :**

  | Split | `train_loss` | `val_acc` | **`val_auc` (pic)** | epoch d'arrêt |
  |-------|------|------|------|------|
  | **leaky** (`avt2_dwf_small_leaky`) | ~0,0001 (mémorisé) | ~0,80 | **~0,888** (ep. 48) | 49 |
  | **groupé** (`avt2_dwf_small_grouped`) | ~0,60 (en baisse) | ~0,58 | **~0,52** (ep. 19) | 19 |

- **Lecture :** l'écart **~0,888 → ~0,52** (≈ **0,37 AUC**) **est** la fuite de locuteur. En groupé, l'AUC
  est **au niveau du hasard** (et `val_acc` 0,58 < baseline classe-majoritaire ~0,615) → le modèle
  **n'apprend pas à détecter les deepfakes** mais à **reconnaître les locuteurs** ; sur des sujets inconnus
  il n'a aucun pouvoir discriminant. La légère montée du val_auc groupé (0,47→0,52) est du **bruit** autour
  de 0,5. Le leaky **sur-apprend** (`train_loss`≈0, `val_loss`=1,35↑).
- **Limite / hypothèse :** le papier annonce ~98-100 % sur DF-TIMIT (intra-dataset) **sans préciser** un
  split groupé par locuteur → une part de ces chiffres pourrait aussi relever de la fuite (critique connue
  des benchmarks deepfake). À formuler comme **question ouverte**, pas comme certitude.
- **Décision / suites :** (1) **chiffre honnête de référence = ~0,52 (hasard)** sur DF-TIMIT avec cette
  config ; (2) pour dépasser le hasard en groupé : **backbone pré-entraîné (ImageNet ViT)** et/ou **plus de
  données (FakeAVCeleb/DFDC)** — chantiers à part ; (3) résultat **central** (le protocole
  d'évaluation est décisif). NB : métriques **val** ; éval `test` 1:1 (protocole Table II) via
  `scripts/evaluate.py` à faire pour un chiffre final.

---

### 20260617_dftimit_small — 1er entraînement réel
- **Date :** 2026-06-17 · GPU (P100).
- **Objectif :** valider l'entraînement de bout en bout sur les vraies données DF-TIMIT.
- **Config :** `model=avt2_dwf_small` (patch 32 → 1470 tokens, embed_dim 384, depth 6 ; 20 M params),
  AdamW lr 1e-4 + cosine (warmup 5), CE, 50 epochs, batch 8, split 7:1:2 stratifié, test balance 1:1.
- **Données :** 1070 clips (430 real / 640 fake), `data/processed/dftimit`.
- **Résultats (val) :** `train_loss` 0,69→~0,01 ; **`val_auc` pic ~0,899 (epoch 40)** ; `val_acc` ~0,85 ;
  `val_loss` ↑ (sur-confiance). ~40 s/epoch.
- **Lecture :** l'archi apprend (M3 ✅). **MAIS** chiffre **gonflé** (fuite de locuteur : même sujet en
  train+val) + **surapprentissage**. Non comparable au papier.
- **Décision / suites :** (1) **split groupé par locuteur** ; (2) régularisation/anti-overfit ;
  (3) évaluateur sur le **test** 1:1 (protocole Table II) ; (4) config plus proche du papier.

---

## Modèle d'entrée (à dupliquer)

### <Run ID>
- **Date / auteur :**
- **Objectif :** (ex. reproduire Table II DF-TIMIT)
- **Config :** chemin vers la config résolue + overrides CLI
- **Données :** dataset, split, taille train/val/test, équilibre test
- **Hyperparamètres clés :** lr, batch, epochs, optimizer, scheduler
- **Matériel :** GPU, durée
- **Résultats :** ACC = … / AUC = … (test set)
- **Cible papier :** …
- **Écart :** …
- **Observations :** courbes (lien TensorBoard/W&B), instabilités, overfitting…
- **Décision :** (relancer ? ajuster quoi ?) — reporter dans `docs/architecture.md` (§5) si structurant.

---

## Sanity checks attendus avant tout « vrai » run

- [ ] Overfit sur 100 vidéos → train acc ~100 % (sinon bug d'architecture ou de loss).
- [ ] Loss décroît sur les premières itérations.
- [ ] Les poids DWF varient selon les échantillons (pas constants).
- [ ] AUC sur données aléatoires ≈ 0,5 (sanity du calcul de métrique).
