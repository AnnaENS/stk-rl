# Pilote SuperTuxKart — politique neuronale apprise par gradient

Agent pour le projet RL (UM5IN872, Master MIND, Sorbonne Université) et le classement ML-Arena « SuperTuxKart Grand Prix ».

- **Conduite** : un réseau de neurones π_θ(a | s) (MLP 2×256, LayerNorm). Il sort une gaussienne pour la direction et l'accélération, et un bouton appris (Bernoulli) : « déraper ici ».
- **Apprentissage** : behavioral cloning (BC) du bot STK, puis PPO avec une récompense façonnée (progression, objets, bananes, boosts).
- **Dérapage** : un pilote écrit à la main (`SkidPilot`), fondé sur une loi de STK que nous avons mesurée. Il exécute le geste ; le réseau décide **où** déraper.
- **Boutons** (rescue, fire, nitro) : des règles, avec plusieurs stratégies d'objets (`none`, `asap`, `attack`, `bagging`).
- **Entraînement** : départs téléportés au hasard sur les 17 pistes de ML-Arena, par morceaux de 300 pas, avec les bots placés autour de notre kart (peloton). Il y a aussi des courses complètes depuis la grille et une ligue contre d'anciennes versions de l'agent.

## Structure

```
stk_actor/            ce qui est soumis (format pystk2-gymnasium, imports relatifs)
  pystk_actor.py      get_actor(...) -> actor(state, obs) ; ITEM_MODE, MIN_ACC, player_name
  policy.py           agent complet : réseau + règles des boutons (+ pilote de dérapage)
  features.py         observation -> vecteur de features ; groupes activables à la main
  rules.py            pilote heuristique, règles des boutons, stratégies d'objets, SkidPilot
  model.py            réseau acteur-critique, sauvegarde / chargement
training/             entraînement et évaluation (non soumis)
  train_env.py        départs aléatoires, ligue, récompense façonnée, 17 pistes ML-Arena
  ppo.py              PPO (et REINFORCE pour comparer), toutes les options de récompense
  bc.py               démonstrations du bot STK + behavioral cloning
  evaluate.py         courses complètes à 4 karts, règles ML-Arena, contre bots ou agents
  select_best.py      évalue les derniers checkpoints d'un run et garde le meilleur
  league.py           adversaires de la ligue (anciennes versions, heuristique, bots)
  replays.py          replays des records du monde du jeu -> fantômes / données d'imitation
  idm.py              modèle de dynamique inverse (essai négatif, voir plus bas)
  assets.py           téléchargement unique des fichiers du jeu avant les processus parallèles
make_submissions.py   construit dist/stk_actor/ (dossier à téléverser)
train.sh              pipeline complet (BC -> PPO -> sélection -> ligue -> évaluation)
plot_logs.py          courbes d'apprentissage
runs_example/         checkpoints de la chaîne finale (voir « Résultats »)
```

## Installation

```bash
uv venv && source .venv/bin/activate      # ou python3 -m venv .venv
uv pip install -r requirements.txt         # ou pip install -r requirements.txt
export PYTHONPATH=$PWD                      # fish : set -x PYTHONPATH $PWD
```

Au premier lancement, les fichiers de SuperTuxKart sont téléchargés (environ 600 Mo). Le simulateur tourne sur **CPU**, avec une course par cœur ; le GPU n'apporte rien pour un réseau aussi petit. Ordres de grandeur : 900 pas/s sur un MacBook M1 (5 courses en parallèle), environ 210 à 350 pas/s sur Kaggle (4 cœurs).

## Reproduire l'agent final

Chaque étape repart du meilleur checkpoint de la précédente (3 M de pas, environ 1 h sur M1) :

```bash
# 0. BC du bot niveau 2, 20 segments de piste, état de dérapage, drift appris
python -m training.bc collect --difficulty 2 --n-paths 20 --features-on misc last_drift --out runs/demos.npz
python -m training.bc train --data runs/demos.npz --out runs/bc --learned-buttons drift      # -> bc_p20_drift.pt

COMMON="--critic-warmup 5 --lr 1e-4 --num-envs 5 --rollout-steps 1024 --total-steps 3000000 --save-every 25"
# 1. PPO                                                                    -> best_drift.pt
python -m training.ppo --init runs_example/bc_p20_drift.pt $COMMON --out runs/mac_drift
# 2. + fantôme du record du monde (trajectoire)                             -> best_ghost.pt
python -m training.ppo --init runs_example/best_drift.pt $COMMON --line-coef 0.05 --skid-match 0.02 --out runs/mac_ghost
# 3. plein gaz + bonus de ramassage d'objets                                -> best_items.pt
python -m training.ppo --init runs_example/best_drift.pt $COMMON --min-acc 1.0 --item-bonus 1.0 --out runs/mac_items
# 4. + pénalité bananes + fantôme + herbe autorisée sous boost              -> best_all.pt
python -m training.ppo --init runs_example/best_items.pt $COMMON --min-acc 1.0 --item-bonus 1.0 \
    --bad-item-penalty 2.0 --line-coef 0.05 --boost-offroad-free --out runs/mac_all
# 5. dérapage : SkidPilot exécute, le réseau choisit où                     -> best_pilot.pt
python -m training.ppo --init runs_example/best_items.pt $COMMON --min-acc 1.0 --item-bonus 1.0 \
    --bad-item-penalty 2.0 --use-drift --drift-source pilot --drift-logit 0.0 --boost-bonus 0.5 --out runs/mac_pilot

# après chaque run : garder le meilleur des derniers checkpoints (68 courses contre 3 bots)
python -m training.select_best runs/mac_pilot --races 68 --workers 5 --out runs/best_pilot.pt
```

`train.sh` enchaîne la même chose avec une phase de ligue (pratique sur Kaggle ou un cluster) :

```bash
SKIP_BC=1 INIT=runs_example/best_items.pt PPO_STEPS=6000000 LEAGUE_STEPS=500000 RACES=34 \
EXTRA="--min-acc 1.0 --item-bonus 1.0 --bad-item-penalty 2.0 --use-drift --drift-source pilot --drift-logit 0.0 --boost-bonus 0.5" \
bash train.sh
```

Chaque run écrit `log.csv` : retour, progression (m / 100 pas), rang contre les bots, hors-piste, écart-type, KL, part du temps en dérapage, boosts pour 100 pas.

## Évaluer

```bash
python -m training.evaluate --agent runs/best_pilot.pt --races 68 --seed 5000               # contre 3 bots
python -m training.evaluate --agent runs/best_pilot.pt --opponents runs_example/best_all.pt \
    runs_example/best_all.pt runs_example/best_all.pt --races 68 --seed 7000                # face à face
python -m training.evaluate --agent runs/best_pilot.pt --rule hold_timeout=80              # changer une règle
```

Points comme sur ML-Arena (4 − place) ; la course s'arrête 600 pas après le premier arrivé. Toutes les configurations utilisent les mêmes graines et les mêmes pistes, et chaque résultat est ajouté à `results.csv`.

Voir une course (fenêtre du jeu, ou vidéo avec `--record course.mp4 --cameras 1`) :

```bash
python make_submissions.py --policy runs_example/best_all.pt --player-name NOUS
pystk2 race --num-karts 4 --laps 1 --max-paths 20 --track gran_paradiso_island dist/stk_actor/
```

## Soumettre sur ML-Arena

1. `python make_submissions.py --policy <checkpoint> --item-mode attack --player-name MON_EQUIPE`
2. Tester avec les réglages de la plateforme : `pystk2 race --num-karts 4 --laps 1 --max-paths 20 --max-steps 3000 --action-timeout 1 dist/stk_actor/`
3. Téléverser à plat les fichiers de `dist/stk_actor/` (`pystk_actor.py`, `policy.py`, `features.py`, `rules.py`, `model.py`, `pystk_actor.pth`) plus le `agent.py` de la plateforme, sans le modifier. Runtime : `torch-kart`.

Contraintes vérifiées : 7 fichiers, 1 Mo, aucun signalement de bandit (`torch.load(..., weights_only=True)`, pas d'`assert`), environ 1 ms par action (limite : 1 s). Les réglages du pilote de dérapage sont enregistrés dans le checkpoint, donc la soumission les retrouve toute seule.

## Résultats

Rang moyen (1 = premier, 4 = dernier) contre 3 bots STK niveau 2, sur 136 courses (graines 5000 et 9000, les 17 pistes), plein gaz pour tous :

| Agent | Contre 3 bots | Face à face |
|---|---|---|
| `bc_p20_drift` (BC seul) | 3,16 | |
| `best_drift` (PPO) | 2,88 | |
| `best_ghost` (+ fantôme) | 2,88 | 2,16 contre 3 `best_drift` (41 % de victoires) |
| `best_items` (+ objets) | **2,84** | 2,28 contre 3 `best_ghost` (34 %) |
| `best_all` (+ bananes, + fantôme) | 2,93 | **2,29 contre 3 `best_items` (32 %)** |

À niveau égal, un agent fait 2,5 de moyenne et 25 % de victoires en face à face. L'erreur standard est d'environ 0,13 pour 68 courses.

Le classement de `select_best` (le meilleur de 8 checkpoints) est flatté d'environ 0,2 place. Les chiffres ci-dessus sont donc mesurés sur d'autres graines.

## Ce qui a marché, ce qui a échoué (pour le rapport)

**Ce qui a marché**
- **PPO après le BC** : de 3,16 à 2,88. Le BC seul plafonne, c'est le RL qui apprend la course.
- **Plein gaz** (`MIN_ACC = 1.0`) : le réseau mettait 0,93 à 0,98 d'accélération. Le forcer à 1 fait passer de 3,06 à 2,88 sans réentraîner.
- **Objets** : la stratégie `attack` vaut près d'un demi-rang (2,91 contre 3,37 sans objets). Récompenser le ramassage des boîtes (`--item-bonus`) donne `best_items`, le meilleur contre les bots. Garder l'objet jusqu'à avoir une cible vaut mieux que tirer vite (`hold_timeout` 3 s : 3,02 ; 8 s : 2,82 ; 20 s : 2,78).
- **Fantôme du record du monde** (`--line-coef`) : la trajectoire du recordman sert de guide pendant l'entraînement. Pas de gain contre les bots, mais un net gain en face à face.
- **Pénalité hors-piste** : la retirer (`--offroad-penalty 0`) fait sortir l'agent de la piste sans qu'il trouve de raccourci (progression de 206 à 215, contre 225 à 234 avec la pénalité ; rang 3,3 contre 3,1).

**Le dérapage, en détail**
- Le premier du classement finit Gran Paradiso (1 431 m) en 512 pas. Sans boost, la vitesse max de notre kart (23 m/s) donne au mieux environ 590 pas. **Il faut des boosts**, et la vidéo des meilleurs agents montre des dérapages presque permanents.
- Les replays des records du monde fournis avec le jeu (`training/replays.py`) le confirment : les recordmen dérapent 93 % du temps et roulent à 36 m/s de moyenne.
- **Toutes les tentatives naïves échouent** :
  - dérapages réglés à la main : 3,44 à 3,94 ;
  - dérapages forcés en RL : la progression baisse de 230 à 190-210 ;
  - bonus pour déraper aux mêmes endroits que le record : le RL refuse de déraper ;
  - « snaking » (dérapages enchaînés en zigzag) : 833 à 1 321 pas au lieu de 600.
- **La loi cachée, mesurée** (implémentée dans `SkidPilot`, `stk_actor/rules.py`) : pendant un dérapage du côté d, le kart tourne **toujours** du côté d ; le volant u ne règle que l'intensité (vitesse de rotation ≈ d · (0,78 + 0,44 · u · d) rad/s, entre 0,34 et 1,22). Le réseau, qui braquait comme hors dérapage, finissait donc dans le mur.
- **`SkidPilot`** suit la piste par poursuite pure. Il ne dérape que si le virage est assez serré et assez long, dose le volant en inversant la loi ci-dessus, relâche après au moins 1 s (boost), et abandonne près du bord. Seul (sans RL) : 303 pas au lieu de 348 sur Zen Garden, 522 au lieu de 579 sur Cocoa Temple, mais pire sur Snowmountain. Il faut donc choisir **où** déraper.
- **Le réseau choisit, le pilote exécute** (`--drift-source pilot --drift-logit 0`) : le bouton de dérapage réexplore, et l'agent dérape 9 à 17 % du temps avec de vrais boosts, sans perte de vitesse.

**Ce qui a échoué**
- **Cloner le bot niveau 3** (plus rapide) : 3,71 contre 3,32 pour le niveau 2. En partie parce que ses courses sont plus rapides pour **tous** les karts : la difficulté change aussi la vitesse max du joueur (15, 23 puis 25 m/s aux niveaux 0, 2 et 3).
- **Cloner les records du monde** : 0 course terminée. Deux raisons. D'abord la **causal confusion** : le clone recopie son action précédente (« je dérapais, donc je dérape ») au lieu de regarder la piste. Ensuite, les gestes du recordman en dérapage n'ont pas de sens pour notre kart quand il ne dérape pas.
- **Modèle de dynamique inverse** (`training/idm.py`, l'idée de VPT avec des états au lieu de vidéos) : appris sur 180 000 transitions simulées (erreur moyenne sur le volant : 0,19), il sert à retraduire les replays en actions de notre kart. Résultat : au mieux 16 % de courses finies, car les états à 36 m/s sont hors de ce que notre kart atteint. Mélangé aux démonstrations du bot : 3,34 contre 3,22, sans gain.
- **Effondrement de l'exploration** (premiers runs Kaggle) : l'écart-type tombe à 0,05 et le KL monte à 0,1. Correctifs : plancher `--min-log-std -1.6` et arrêt des époques quand le KL dépasse `--target-kl 0.03`.

## Constats techniques

- **Pas de signal de collision** dans les observations : le blocage est détecté par la vitesse (rescue après 2,5 s presque à l'arrêt).
- **Axes** : `steer > 0` tourne du côté x > 0 ; z est vers l'avant. Il n'y a pas de `look_back`.
- **Téléportation** : `pystk2.WorldState.set_kart_location` ne marche qu'après le « Go » (environ 30 pas), avec `use_subprocess=False` ; la vitesse passée en argument est ignorée. Après une téléportation, `distance_down_track` reste à 0 : la progression est recalculée en projetant le kart sur les nœuds de la piste.
- **Récompense non exploitable** : seule l'avancée de la progression maximale est récompensée (au plus 6 m par pas). Une version précédente pouvait être exploitée en tombant puis en étant secouru en boucle. Quand un morceau est tronqué, sa dernière récompense est complétée par γ·V(état final).
- **BC → RL** : les premières mises à jour n'entraînent que le critique (`--critic-warmup`), pour ne pas casser l'acteur issu du BC.
- **Replays** : `~/.cache` (Linux) ou `~/Library/Caches` (macOS)`/PySuperTuxKart2/<version>/data/replay/wr_<piste>_*.replay`. Une ligne par image : temps, position, quaternion (x, y, z, w), vitesse, volant, suspensions, état de dérapage (1 à 4 = en dérapage), objets, événements.
- **`max_paths=20`** comme sur ML-Arena : la simulation est environ 4 fois plus rapide qu'avec des chemins illimités.

## Enlever ou ajouter des entrées

`DEFAULT_FEATURES` (dans `stk_actor/features.py`) liste les groupes d'entrées : `speed`, `steer_limit`, `center`, `paths` (`n_paths` segments), `karts`, `items`, `powerup`, `attachment`, `last_action`, `misc`, `last_drift`. On les change avec `--features-off`, `--features-on` et `--n-paths` (ppo, bc collect). La configuration est enregistrée dans chaque checkpoint, donc l'agent soumis calcule toujours les mêmes entrées qu'à l'entraînement.
