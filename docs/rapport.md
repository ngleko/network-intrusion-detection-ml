# Détection d'intrusion réseau par machine learning (CICIDS2017)

## Résumé

Nous avons construit un système qui reçoit un flux réseau, décrit par 77 statistiques, et décide s'il est normal (Benign) ou malveillant. Une seconde étape nomme ensuite le type d'attaque.

- **Données :** CICIDS2017 (Canadian Institute for Cybersecurity), 2,3 millions de flux, 14 types d'attaque.
- **Détecteur (étape 1) :** un seul modèle XGBoost entraîné sur tous les jours fusionnés, chaque attaque étant renommée « malveillant ». Sur un jeu de test évalué une seule fois, il obtient un F1 macro de 0,996, détecte 99,22 % des attaques et déclenche 0,10 % de fausses alertes.
- **Apport méthodologique principal :** un protocole d'évaluation sans fuite. Un découpage aléatoire donnerait 0,998, un score gonflé par des quasi-doublons. Nous découpons chaque type d'attaque dans l'ordre chronologique, choisissons le modèle sur un jeu de validation et n'évaluons le test qu'une seule fois.
- **Nommer l'attaque (étape 2) :** un second modèle, appliqué aux flux signalés comme malveillants, nomme correctement l'attaque dans environ 96 % des cas (le modèle multi-classe et la version un-contre-tous donnent le même résultat). Il ne détecte pas plus d'attaques, mais il dit à l'analyste de quelle attaque il s'agit.
- **Ce qui a été mesuré au-delà du score principal :** une nouvelle session d'une attaque connue est moins bien détectée (GoldenEye 69 %, PortScan 79 %), et un type d'attaque jamais vu à l'entraînement n'est détecté qu'à 57-63 %. Quand il est détecté, la seconde étape lui donne un type faux mais avec assurance.
- **Prototype :** une classe d'inférence qui donne la décision et, pour une attaque, son type. Elle est utilisable en ligne de commande, dans un notebook de démonstration et par une API REST (FastAPI, image Docker). Testée sur 16 exemples tirés du test.

Le rapport suit la chaîne de construction d'un système d'IA :

| Étape | Section | Question traitée |
|---|---|---|
| Problème | 1 | Que veut-on prédire, et pourquoi ? |
| Données | 2 | D'où viennent les données, que contiennent-elles, comment les découper sans fuite ? |
| Modèle | 3 | Quelles approches existent, lesquelles retenons-nous ? |
| Entraînement | 4 | Comment régler et choisir le modèle sans toucher au test ? |
| Évaluation | 5 | Que vaut le détecteur, et où se trompe-t-il ? |
| Nommer l'attaque | 6 | Une seconde étape peut-elle dire de quelle attaque il s'agit ? |
| Utilisation | 7 | Comment un utilisateur obtient-il une prédiction ? |
| Limites et conclusion | 8, 9 | Que montrent les expériences ? |

---

## 1. Problème

Nous voulons détecter automatiquement le trafic réseau malveillant : c'est un problème de classification supervisée sur des données tabulaires.

**Contexte.** Un système de détection d'intrusion (IDS) surveille le trafic d'un réseau et signale les comportements suspects. Les IDS à signatures reconnaissent des motifs écrits à la main. Un IDS fondé sur le machine learning apprend lui-même, à partir d'exemples étiquetés, à distinguer le trafic normal des attaques.

**Objectif.** Construire un prototype qui reçoit la description d'un flux réseau et répond BENIGN ou ATTACK avec un score de confiance, puis, dans un second temps, indique de quelle attaque il s'agit.

**Formulation.**

| Élément | Choix |
|---|---|
| Entrée | Un flux réseau, décrit par 77 statistiques (durée, volumes, tailles de paquets, timing, flags TCP) |
| Sortie de l'étape 1 | 0 = Benign, 1 = Malveillant (quel que soit le type d'attaque) |
| Sortie de l'étape 2 | Un type d'attaque parmi 13, pour les flux signalés comme malveillants |
| Ce qu'on optimise | Détecter un maximum d'attaques avec très peu de fausses alertes |

**Pourquoi une première cible binaire (la prémisse de l'« intention »).** Le dataset distingue 14 types d'attaque, mais certains sont trop rares pour être appris de façon fiable : 11 lignes pour Heartbleed, 21 pour SQL Injection, 36 pour Infiltration. Nous avons donc changé la question « de quelle attaque s'agit-il ? » en « est-ce malveillant ? », et fusionné tous les jeux en un seul. Le nom d'attaque d'origine est conservé dans une colonne séparée et sert uniquement à évaluer le modèle type par type. Le type d'attaque est réintroduit ensuite comme une seconde étape distincte (section 6), si bien que la question de détection et la question de nommage ne sont pas mélangées.

**Les questions de l'évaluation.** Nous évaluons sur une échelle de questions, de la plus facile à la plus difficile :

1. **A, suite d'une attaque connue :** le modèle détecte-t-il la suite d'une session qu'il a déjà commencé à voir ? (le jeu de test officiel)
2. **B, nouvelle session d'un type connu :** détecte-t-il une session entière nouvelle d'un type connu ?
3. **C, type jamais vu :** détecte-t-il un type d'attaque absent de l'entraînement ?

**Contrainte de sécurité.** Une attaque manquée coûte plus cher qu'une fausse alerte. Mais trop de fausses alertes rendent l'outil inutilisable, puisque les analystes finissent par les ignorer. Les métriques choisies (section 5) tiennent compte des deux.

---

## 2. Données

Nous utilisons 2 313 810 flux réseau étiquetés issus de CICIDS2017. Ils sont découpés en entraînement, validation et test dans l'ordre chronologique, sans mélange et sans fuite.

### 2.1 Source

- **Producteur :** le Canadian Institute for Cybersecurity (UNB). Le trafic a été capturé sur un réseau de test, du lundi 3 au vendredi 7 juillet 2017.
- **Contenu :** le lundi ne contient que du trafic normal. Les attaques ont lieu du mardi au vendredi. Le trafic de fond est généré à partir du comportement simulé de 25 utilisateurs.
- **Extraction :** l'outil CICFlowMeter transforme les paquets capturés en flux, décrits par plus de 80 statistiques. Article de référence : Sharafaldin et al. (2018).
- **Version utilisée :** le mirror Kaggle `dhoogla/cicids2017`, au format parquet, soit 8 fichiers « no-metadata ». Les adresses IP, ports et horodatages en sont retirés : le modèle ne peut donc pas reconnaître la machine de l'attaquant au lieu de l'attaque elle-même.

| Fichier | Contenu |
|---|---|
| Benign-Monday | trafic normal uniquement |
| Bruteforce-Tuesday | FTP-Patator, SSH-Patator |
| DoS-Wednesday | DoS Hulk, GoldenEye, slowloris, Slowhttptest, Heartbleed |
| WebAttacks-Thursday | force brute web, XSS, injection SQL |
| Infiltration-Thursday | infiltration |
| Botnet-Friday | bot |
| Portscan-Friday | scan de ports |
| DDoS-Friday | DDoS |

### 2.2 Description

| Élément | Valeur |
|---|---|
| Lignes (flux) | 2 313 810, réparties dans 8 fichiers |
| Variables explicatives | 77, toutes numériques |
| Cible | `Label` : Benign + 14 types d'attaque, convertie en 0 / 1 pour l'étape 1 |
| Part d'attaques | 14,54 % (336 492 flux) ; Benign 1 977 318 (85,5 %) |
| Valeurs manquantes ou infinies | 0 |
| Doublons exacts | 82 004, tous Benign, présents dans plusieurs fichiers |
| Conflits d'étiquette (mêmes features, labels différents) | 566 lignes |

Une ligne n'est pas du trafic brut. C'est un **flux** : l'ensemble des paquets d'une connexion résumés en statistiques. On ne dispose pas du contenu des paquets, seulement de statistiques sur leur comportement.

| Famille | Nombre | Exemples |
|---|---|---|
| Timing | 23 | Flow Duration, Flow IAT Mean, Idle Max |
| Taille des paquets | 17 | Bwd Packet Length Std, Avg Packet Size |
| Flags TCP | 12 | SYN Flag Count, PSH Flag Count |
| Volume | 9 | Total Fwd Packets, Fwd Packets Length Total |
| Débit | 6 | Flow Bytes/s, Bwd Packets/s |
| En-têtes et fenêtres | 4 | Init Fwd Win Bytes, Fwd Header Length |
| Rafales | 4 | Fwd Avg Bytes/Bulk |
| Protocole et ratio | 2 | Protocol, Down/Up Ratio |

Le préfixe « Fwd » désigne les paquets envoyés par celui qui ouvre la connexion, et « Bwd » ceux qui lui sont renvoyés.

Le déséquilibre entre classes est modéré entre Benign et malveillant (85,5 / 14,5), mais extrême entre types d'attaque : de 172 846 lignes (DoS Hulk) à 11 lignes (Heartbleed).

### 2.3 Exploration

Les constats qui ont guidé nos choix :

- **L'ordre des lignes suit la chronologie.** Chaque attaque occupe une zone continue de son fichier, dans l'ordre de l'horaire officiel. Le mercredi : slowloris (positions 1-11 %, lancé à 9 h 47), Slowhttptest (11-12 %, 10 h 14), Hulk (12-45 %, 10 h 43) puis GoldenEye (45-100 %, 11 h 10). C'est ce qui rend possible un découpage chronologique.
- **Les distributions ont des queues très longues.** 28 variables sur 77 ont une asymétrie supérieure à 10. Par exemple, `Flow Bytes/s` a une médiane de 3 152 et un maximum de 2 milliards. Les arbres n'en souffrent pas ; les méthodes fondées sur des distances demandent une transformation log.
- **Certaines valeurs négatives sont une convention, d'autres des artefacts.** `Init Win Bytes = -1` signifie « fenêtre non observée ». Des durées négatives (88 à 2 808 lignes selon la variable) sont des artefacts de calcul : elles sont gardées et documentées.
- **Quelques variables séparent nettement les classes.** `Bwd Packet Length Std` a une médiane de 0 pour le Benign et de 2 121 pour les attaques.

### 2.4 Préparation

1. Chargement des 8 fichiers dans l'ordre alphabétique, avec deux colonnes de traçabilité, `Source` (fichier) et `Position` (numéro de ligne). Elles ne sont jamais utilisées comme variables : la liste des features est explicite (les 77 statistiques de flux) et un `assert` vérifie qu'aucune autre colonne n'entre dans le modèle.
2. Correction d'un caractère mal encodé dans les noms des attaques web (`Web Attack � XSS` devient `Web Attack - XSS`).
3. Fusion de tous les types d'attaque en un seul label « Malveillant » (`y` = 1), le nom d'origine étant conservé dans une colonne séparée, pour l'évaluation uniquement.
4. Découpage en trois jeux (2.5).
5. Dans chaque jeu, suppression des lignes avec NaN ou Infinity (aucune ici) et des doublons exacts.
6. Retrait de la validation des lignes identiques au train, et du test des lignes identiques au train ou à la validation. Ce sont des flux Benign répétés dans plusieurs fichiers (15 608 retirés de la validation, 20 790 du test, aucune attaque). Les garder reviendrait à tester le modèle sur des lignes déjà vues.

Le détecteur garde les 77 features. La seconde étape (section 6) retire les 8 colonnes constantes sur le train (69 features). Pour XGBoost, cela ne change rien, puisqu'une colonne constante ne peut jamais servir à couper : un détecteur entraîné sur les 69 features donne exactement les mêmes matrices de confusion de validation et de test.

Aucune normalisation n'est appliquée pour les modèles à base d'arbres. La baseline linéaire et le diagnostic des quasi-doublons utilisent une transformation `sign(x)·log(1+|x|)` suivie d'une standardisation.

### 2.5 Jeux d'entraînement, de validation et de test

**Découpage sans mélange.** Au sein d'une même attaque, les flux consécutifs sont quasi identiques (les outils d'attaque répètent le même motif). Un mélange aléatoire placerait des quasi-copies d'une même attaque des deux côtés du découpage, et le score de test mesurerait la mémorisation plus que la généralisation.

Chaque groupe (fichier, type d'attaque) est donc coupé dans son ordre d'origine : les 64 % premières lignes vont en train, les 16 % suivantes en validation, les 20 % dernières en test. Couper par type d'attaque et non par fichier est important, car un fichier contient plusieurs attaques à des moments différents : couper un fichier à 80 % laisserait la plupart des types d'attaque hors du test. L'ordre à l'intérieur de chaque groupe est intact, et les trois parties sont ensuite fusionnées en un jeu train, un jeu validation et un jeu test.

| Jeu | Flux après nettoyage | Part malveillante | Types d'attaque présents | Usage |
|---|---|---|---|---|
| Train | 1 445 943 | 14,9 % | 14 / 14 | Apprendre |
| Validation | 349 369 | 15,4 % | 14 / 14 | Comparer les modèles, choisir les hyperparamètres |
| Test | 436 494 | 15,4 % | 14 / 14 | Mesure finale, utilisée une seule fois |

Le nettoyage retire 82 004 lignes, toutes Benign : aucune donnée d'attaque n'est perdue. Trois types ont moins de 30 lignes de test (Heartbleed 3, SQL Injection 5, Infiltration 8) ; leurs scores ne sont pas interprétables seuls.

### 2.6 Pourquoi ce découpage : comparaison avec trois découpages courants

Nous avons comparé le découpage retenu à trois découpages courants, avec la configuration du modèle final et le même nettoyage. Chacun donne un score trompeur :

| Découpage | Score obtenu | Ce qui ne va pas |
|---|---|---|
| Aléatoire (`shuffle=True`) | F1 macro 0,998, ROC-AUC 1,000 | Score gonflé : des flux quasi identiques d'une même attaque se retrouvent en train et en test |
| Jour entier en test (vendredi) | Recall des attaques 0,5 % | Le test ne contient que des types d'attaque jamais vus, donc la question posée n'est plus la même |
| Séquentiel par fichier | F1 macro 0,974 | Seuls 6 types d'attaque sur 14 apparaissent dans le test |
| **Séquentiel par (fichier, type), retenu** | voir section 5 | Tous les types sont présents ; la séparation chronologique est conservée |

`python -m nids.analysis splits` réexécute cette comparaison (notebook 02, section 7). La preuve de la fuite du découpage aléatoire vient d'une mesure de quasi-doublons. Avec ce découpage, 22,7 % des flux GoldenEye du test ont un quasi-identique dans le train, contre 0 % avec le découpage retenu ; pour PortScan, 21,5 % contre 4,9 %.

Deux fuites restent mesurées et documentées : les outils d'attaque produisent des flux très répétitifs (section 5.4), et une même session d'attaque peut être coupée entre train et test (benchmark B, section 5.3).

---

## 3. Modèle

### 3.1 Les deux étapes du système

| Étape | Idée | Sections |
|---|---|---|
| **Étape 1 : un détecteur sur données fusionnées** | Fusionner tous les jeux, passer de « détecter l'attaque » à « détecter l'intention » : un modèle binaire, malveillant ou normal | 4 et 5 |
| **Étape 2 : détecteur + identificateur** | L'étape 1 décide malveillant ou non ; les flux signalés passent à une étape 2 qui nomme l'attaque | 6, avec deux versions de l'étape 2 |

### 3.2 Approches existantes dans la littérature

| Approche | Principe | Intérêt pour notre problème |
|---|---|---|
| Signatures (règles écrites à la main) | Reconnaître des motifs d'attaque connus | Hors machine learning, et ne détecte que ce qui a été décrit |
| Modèles classiques sur les flux (arbre de décision, RandomForest, k-NN, SVM, LDA, régression logistique) | Apprendre une frontière entre flux normaux et malveillants | Très utilisés sur CICIDS2017 : Rosay et al. (2022) en comparent sept, et RandomForest obtient leurs meilleurs scores |
| Gradient boosting (XGBoost) | Additionner des arbres, chacun corrigeant les erreurs des précédents | Référence sur données tabulaires (Chen et Guestrin, 2016 ; Grinsztajn et al., 2022) |
| Deep learning (MLP, réseaux convolutifs ou récurrents) | Apprendre des représentations à partir des données | Pas d'avantage net sur des données tabulaires (Grinsztajn et al., 2022). Dans le comparatif de Rosay et al., le MLP est légèrement en dessous des arbres |
| Détection d'anomalies (modéliser le trafic normal) | Signaler ce qui s'écarte du normal | Peut détecter l'inconnu, mais produit beaucoup de fausses alertes en conditions réelles (Sommer et Paxson, 2010) |

### 3.3 Les pièges décrits par la littérature, et notre réponse

| Source | Ce qu'elle établit | Ce que nous en faisons |
|---|---|---|
| Arp et al. (2022), USENIX Security | Dix pièges fréquents du machine learning en sécurité, présents dans 30 articles de conférences de premier plan. Parmi eux, le data snooping : utiliser le test avant l'évaluation finale, ignorer l'ordre temporel des données | Découpage chronologique, choix du modèle sur une validation, test évalué une seule fois et verrouillé |
| Engelen et al. (2021), IEEE SPW | Des erreurs dans la génération du trafic, la construction des flux, l'extraction des features et l'étiquetage de CICIDS2017. Plus de 20 % des traces ont dû être reconstruites ou réétiquetées | Nous mesurons les conflits d'étiquette (566 lignes) et en tenons compte dans l'analyse des erreurs |
| Rosay et al. (2022), ICISSP | Des features dupliquées (par exemple Average Packet Size et Packet Length Mean), des features mal calculées, et la fin des connexions TCP découpée en flux séparés, étiquetés de façon incohérente | Cela explique deux de nos résultats : la redondance des features (5.5) et la part des flux sans données dans les erreurs (5.4) |
| Sommer et Paxson (2010), IEEE S&P | La détection d'intrusion est plus difficile pour le machine learning que d'autres domaines, et les bons résultats en laboratoire se transposent mal | Nous mesurons aussi la détection d'une nouvelle session d'attaque (benchmark B, 5.3) et de types jamais vus (benchmark C, 5.6) |

Les comparatifs publiés sur CICIDS2017 découpent souvent les données au hasard (Rosay et al. tirent aléatoirement 50 / 25 / 25 % de chaque classe). Nos expériences montrent qu'un tel découpage gonfle les scores (2.6). Nos chiffres ne sont donc pas directement comparables aux leurs.

### 3.4 Choix retenus et justification

| Choix | Justification | Preuve |
|---|---|---|
| Une famille de modèles à base d'arbres | Données tabulaires, variables aux queues très longues : les arbres comparent des seuils et n'ont pas besoin de normalisation | Littérature (3.2). Dans notre comparaison, la régression logistique déclenche environ 24 fois plus de fausses alertes que XGBoost |
| XGBoost plutôt que RandomForest | Sur la validation, meilleur recall (99,52 % contre 98,91 %) et meilleur recall moyen par type (0,913 contre 0,886) | Section 4 |
| Deux baselines : un classifieur constant et une régression logistique | Elles montrent le piège de l'accuracy et ce qu'apporte un modèle non linéaire | Section 4.2 |
| Pas de deep learning | Pas d'avantage attendu sur des données tabulaires, pour un coût d'entraînement bien plus élevé | Grinsztajn et al. (2022) |

Une réserve : l'étude de Grinsztajn et al. porte sur des jeux de taille moyenne (environ 10 000 lignes), alors que le nôtre en compte 2,3 millions. C'est notre propre comparaison sur la validation qui confirme le choix pour ce jeu.

### 3.5 L'algorithme : gradient boosting avec XGBoost

Le modèle additionne K arbres de décision. Chaque nouvel arbre est entraîné pour corriger les erreurs commises par la somme des arbres précédents. Le score est transformé en probabilité par la fonction logistique :

$$F(x) = \sum_{k=1}^{K} f_k(x), \qquad p(x) = \frac{1}{1 + e^{-F(x)}}$$

L'entraînement minimise une perte logistique pondérée, plus un terme qui pénalise les arbres trop complexes :

$$\mathcal{L} = \sum_{i} w_i \, \ell\big(y_i, p(x_i)\big) + \sum_{k} \Omega(f_k), \qquad w_i = \begin{cases} \text{scale\_pos\_weight} & \text{si } y_i = 1 \\ 1 & \text{sinon} \end{cases}$$

Le poids `scale_pos_weight = n_benign / n_attack` (5,71 sur notre train) fait peser chaque erreur sur une attaque autant que 5,7 erreurs sur un flux normal. Les deux classes ont ainsi le même poids total. La prédiction est ATTACK si p(x) ≥ 0,5.

| Hyperparamètre | Valeur retenue | Rôle |
|---|---|---|
| n_estimators | 300 | Nombre d'arbres |
| max_depth | 6 | Profondeur maximale de chaque arbre |
| learning_rate | 0,1 | Poids de chaque nouvel arbre |
| scale_pos_weight | n_benign / n_attack | Compensation du déséquilibre |
| tree_method | hist | Recherche des seuils par histogrammes, plus rapide |
| random_state | 42 | Reproductibilité |
| Seuil de décision | 0,5 | Passage du score à la décision |

---

## 4. Entraînement (étape 1, le détecteur)

Tous les choix ont été faits sur la validation seulement. La meilleure configuration (XGBoost, 300 arbres, profondeur 6, pondéré) a ensuite été réentraînée sur train + validation, puis évaluée une seule fois sur le test.

### 4.1 Protocole

1. Entraîner chaque configuration de la grille sur le train (1 445 943 lignes), puis l'évaluer sur la validation (349 369 lignes).
2. Choisir la meilleure selon une règle fixée à l'avance (4.4).
3. Réentraîner cette configuration sur train + validation (1 795 312 lignes), en recalculant `scale_pos_weight`.
4. Évaluer une seule fois sur le test. Le résultat est enregistré dans `models/test_evaluation.json`, qui sert aussi de verrou : le script refuse ensuite de réévaluer le test.

**Pourquoi pas de validation croisée.** Des plis tirés au hasard réintroduiraient la fuite par quasi-doublons. Des plis contigus feraient disparaître certains types d'attaque de l'entraînement. Une validation unique, placée chronologiquement entre le train et le test, reproduit les conditions du test sans ces deux défauts.

### 4.2 Grille et résultats sur la validation

| Modèle | Configuration | F1 macro | Recall des attaques | Fausses alertes | Recall moyen par type |
|---|---|---|---|---|---|
| Dummy (baseline) | Prédit toujours Benign | 0,458 | 0 % | 0 % | 0 |
| Régression logistique (baseline) | Log + standardisation, poids équilibrés | 0,955 | 97,83 % | 2,51 % | 0,806 |
| RandomForest | 100 arbres, profondeur libre | 0,9958 | 98,89 % | 0,054 % | 0,887 |
| RandomForest | 100 arbres, profondeur 20 | 0,9959 | 98,91 % | 0,055 % | 0,886 |
| XGBoost | Profondeur 6, 100 arbres, pondéré | 0,9962 | 99,39 % | 0,122 % | 0,906 |
| XGBoost | Profondeur 6, 100 arbres, sans poids | 0,9962 | 99,16 % | 0,079 % | 0,896 |
| **XGBoost (retenu)** | **Profondeur 6, 300 arbres, pondéré** | **0,9969** | **99,52 %** | 0,105 % | **0,913** |
| XGBoost | Profondeur 6, 300 arbres, sans poids | 0,9968 | 99,29 % | 0,070 % | 0,901 |
| XGBoost | Profondeur 10, 100 arbres, pondéré | 0,9963 | 99,34 % | 0,109 % | 0,903 |
| XGBoost | Profondeur 10, 100 arbres, sans poids | 0,9963 | 99,14 % | 0,070 % | 0,895 |
| XGBoost | Profondeur 10, 300 arbres, pondéré | 0,9967 | 99,33 % | 0,084 % | 0,903 |
| XGBoost | Profondeur 10, 300 arbres, sans poids | 0,9966 | 99,25 % | 0,072 % | 0,898 |

Tous les XGBoost utilisent `learning_rate = 0,1`. Les RandomForest utilisent `class_weight="balanced_subsample"` et `max_samples=0,25` (chaque arbre voit un quart des lignes), pour tenir dans le temps de calcul disponible (un seul processeur). Sur la machine de l'exécution finale, un entraînement prend 13 à 42 secondes pour XGBoost, environ 35 secondes pour RandomForest et environ 40 secondes pour la régression logistique.

Lecture :

- **Les baselines jouent leur rôle.** Le Dummy aurait 84,6 % d'accuracy sans détecter une seule attaque. La régression logistique détecte 98 % des attaques, mais déclenche 2,51 % de fausses alertes, soit environ 24 fois plus que XGBoost. L'apport du modèle non linéaire porte donc surtout sur les fausses alertes.
- **Les modèles à base d'arbres sont très proches** : de 0,9958 à 0,9969 de F1 macro. Le résultat dépend peu des hyperparamètres testés.
- **XGBoost détecte plus d'attaques que RandomForest**, qui rate deux fois plus d'attaques mais déclenche deux fois moins de fausses alertes. Pour un IDS, une attaque manquée coûte plus cher, ce qui fait pencher le choix vers XGBoost.

### 4.3 Gestion du déséquilibre

Environ 85 % des flux sont Benign : prédire « Benign » à chaque fois donnerait déjà 85 % d'accuracy. Nous n'avons pas rééchantillonné (ni suréchantillonnage, ni suppression de lignes), parce que le suréchantillonnage duplique surtout des flux quasi identiques. Le déséquilibre est géré dans le modèle par des poids de classe (`scale_pos_weight` pour XGBoost, `class_weight="balanced"` pour RandomForest).

Sur les quatre paires de configurations XGBoost comparables, la pondération augmente toujours le recall (+0,1 à +0,2 point) et le recall moyen par type (+0,5 à +1,2 point). En contrepartie, les fausses alertes passent d'environ 0,07 % à environ 0,10 %. Nous gardons la pondération, parce que rater une attaque coûte plus cher qu'une fausse alerte.

La pondération change surtout la position du seuil de décision : les PR-AUC avec et sans pondération sont très proches (0,998 sur la validation). Régler le seuil sur la validation serait une alternative équivalente.

### 4.4 Règle de sélection

La règle a été fixée avant de lire les résultats :

1. le meilleur F1 macro sur la validation, arrondi à 0,001 ;
2. en cas d'égalité, le meilleur recall moyen par type (types d'au moins 30 lignes) ;
3. puis le moins de fausses alertes.

L'arrondi évite de départager des modèles sur des écarts de l'ordre du bruit. Quatre configurations XGBoost sont à égalité à 0,997. La configuration retenue l'emporte grâce à son recall moyen par type : 0,913, contre 0,903, 0,901 et 0,898.

### 4.5 Reproductibilité

- Toutes les valeurs qui influencent les résultats sont dans un seul fichier, `nids/config.py`.
- Les fichiers sont lus dans l'ordre alphabétique et le découpage ne comporte aucun hasard. Tout tirage aléatoire utilise `random_state = 42`.
- Les versions des bibliothèques sont figées dans `requirements.txt`.
- Le modèle est sauvegardé avec sa fiche (`metadata.json`) : configuration, versions, données d'entraînement, métriques.
- Vérifications : deux constructions successives des jeux sont identiques. Un réentraînement de la configuration retenue redonne exactement les scores de validation de la grille.

---

## 5. Évaluation du détecteur

Sur le test, évalué une seule fois, le modèle obtient un F1 macro de 0,9960 : il détecte 99,22 % des attaques et déclenche 0,103 % de fausses alertes. Ce score décrit la détection de la suite d'attaques déjà vues. Il cache des faiblesses sur certains types (Bot 82 %, PortScan 90 %) et baisse face à une nouvelle session d'attaque ou à un type jamais vu.

### 5.1 Benchmark, baselines et métriques

- **Benchmark A** (les données d'évaluation) : le jeu de test (436 494 lignes, 14 types d'attaque), qui mesure la suite de sessions déjà commencées. Le benchmark B (5.3) met de côté une session d'attaque entière ; le benchmark C (5.6) retire des types d'attaque entiers.
- **Baselines :** un classifieur qui répond toujours Benign, et une régression logistique (section 4).

| Métrique | Pourquoi |
|---|---|
| F1 macro (métrique principale) | Moyenne des F1 des deux classes : la classe minoritaire (attaques) pèse autant que l'autre |
| Recall des attaques | Part des attaques détectées. Pour un IDS, c'est la priorité |
| Précision des attaques | Part des alertes justifiées |
| Taux de fausses alertes | Part du trafic normal signalé à tort : au-delà de quelques pour mille, l'outil devient inutilisable |
| Recall par type et recall moyen par type | Le recall global est dominé par les gros types (Hulk, DDoS) et masque les petits |
| PR-AUC, ROC-AUC | Qualité du classement des flux, indépendamment du seuil |
| Accuracy | Écartée : répondre toujours « Benign » donne déjà environ 85 % |

### 5.2 Résultat officiel sur le test

| Métrique | Validation (modèle entraîné sur le train) | Test (modèle final, train + validation) |
|---|---|---|
| F1 macro | 0,9969 | 0,9960 |
| Recall des attaques | 99,52 % | 99,22 % (66 783 / 67 306) |
| Précision des attaques | 99,42 % | 99,43 % |
| Taux de fausses alertes | 0,105 % | 0,103 % (380 / 369 188) |
| Recall moyen par type (types d'au moins 30 lignes) | 0,913 | 0,964 (minimum : Bot, 81,9 %) |
| PR-AUC / ROC-AUC | 0,998 / - | 0,999 / 0,9997 |

Matrice de confusion (lignes : réalité, colonnes : prédiction) :

| | Prédit Benign | Prédit Attack |
|---|---|---|
| Réel Benign | 368 808 | 380 |
| Réel Attack | 523 | 66 783 |

Le score du test est cohérent avec celui de la validation (0,9969 puis 0,9960) : le choix des hyperparamètres ne s'est donc pas sur-ajusté à la validation. Le test joue le rôle de « golden set » : évalué une seule fois, avec un résultat enregistré dans un fichier verrou pour qu'il ne puisse pas être relancé silencieusement.

Recall par type d'attaque sur le test :

| Type d'attaque | Recall | Flux de test |
|---|---|---|
| DoS GoldenEye | 100,0 % | 2 058 |
| Web attack - brute force | 100,0 % | 294 |
| DDoS | 99,84 % | 25 603 |
| DoS Slowhttptest | 99,81 % | 1 046 |
| DoS slowloris | 99,63 % | 1 077 |
| FTP-Patator | 99,24 % | 1 187 |
| DoS Hulk | 98,99 % | 34 570 |
| SSH-Patator | 98,14 % | 644 |
| Web attack - XSS | 93,13 % | 131 |
| PortScan | 90,05 % | 392 |
| Bot | 81,94 % | 288 |
| Infiltration | 75,0 % | 8 |
| Web attack - SQL injection | 60,0 % | 5 |
| Heartbleed | 0,0 % | 3 |

La plupart des types sont détectés à plus de 98 %. Trois types interprétables restent en dessous : XSS (93,1 %), PortScan (90,1 %) et Bot (81,9 %). Heartbleed (0 sur 3), SQL Injection (3 sur 5) et Infiltration (6 sur 8) ont trop peu de lignes pour être interprétés seuls : un seul flux change le recall de 12 à 33 points. DoS Hulk concentre 349 des 523 attaques manquées, mais son recall reste de 99,0 % en raison de son volume.

**Bot dépend de la période.** Bot passe de 11 % sur la validation à 82 % sur le test. Ce n'est pas une amélioration du modèle : le modèle final a été entraîné avec la validation, qui contient les sessions Bot situées juste avant celles du test. Voir le début d'une session aide beaucoup à détecter sa suite, ce que mesure le benchmark B. Cela suggère aussi que le modèle reconnaît les sessions qu'il a vues plus que le comportement du bot lui-même.

### 5.3 Benchmark B : une nouvelle session d'une attaque connue

Le benchmark A coupe chaque attaque en deux : le modèle voit le début d'une session et doit reconnaître la suite. Le benchmark B met une session entière de côté. Une session (ou épisode) est une suite de flux d'un même type, interrompue par au moins 10 000 flux d'un autre type. Le modèle a la même configuration que le modèle final.

Trois types ont des sessions assez équilibrées pour ce test : au moins 30 lignes dans la dernière session, et au moins 10 % du type dans les précédentes.

| Type | A : suite de session | B : nouvelle session | Distance médiane de la nouvelle session au train |
|---|---|---|---|
| SSH-Patator | 98,1 % | 99,2 % (1 534 lignes) | 0,04 |
| PortScan | 90,1 % | 79,3 % (1 627 lignes) | 0,13 |
| DoS GoldenEye | 100 % | 68,8 % (9 164 lignes) | 0,66 |

- SSH-Patator : la nouvelle session ressemble aux précédentes, et le modèle généralise.
- GoldenEye et PortScan : la nouvelle session est différente des précédentes, et le benchmark A était optimiste de 11 à 31 points.

Sur l'ensemble du test du benchmark B, le F1 macro est de 0,984 et le recall des attaques de 95,2 %. Le benchmark A mesure donc surtout la capacité à reconnaître une attaque en cours.

### 5.4 Analyse des erreurs : les données mal classées sont-elles « spéciales » ?

Oui. Les 523 attaques manquées et les 380 fausses alertes ont des profils précis. Les distances sont calculées sur les features transformées en log puis standardisées, par rapport aux données vues à l'entraînement (train + validation).

| Profil | Mesure | Interprétation |
|---|---|---|
| Les attaques manquées sont atypiques | Distance médiane à l'attaque vue la plus proche : 3,39, contre 0,065 pour les attaques détectées (environ 50 fois plus). 87 % sont plus proches d'un flux normal que d'une attaque | Le modèle n'a jamais vu d'attaque qui leur ressemble |
| Les fausses alertes sont dans une zone ambiguë | Leurs plus proches voisins sont quasi identiques dans les deux classes (distances médianes 0,005 et 0,003) | Les deux classes se chevauchent à cet endroit |
| Les flux sans données sont sur-représentés | 13 % du test, mais 39 % des attaques manquées et 54 % des fausses alertes. Fausses alertes 7 fois plus fréquentes sur ces flux (0,40 % contre 0,055 %) | Sans données, le modèle ne dispose que du timing et des flags |
| Une partie des erreurs est du bruit d'étiquetage | 32 fausses alertes ont un jumeau exact étiqueté attaque à l'entraînement, et 1 attaque manquée un jumeau Benign | Impossible à corriger pour n'importe quel modèle |
| Les erreurs sont groupées dans le temps | Les Hulk et DDoS manqués sont à la fin de l'attaque, en blocs (68 % et 92 %). Les Bot manqués sont dispersés | Fins de connexion d'une attaque qui s'arrête ; dérive progressive pour Bot |

Le profil type d'une fausse alerte est une connexion TCP d'environ 1 seconde, avec 3 paquets envoyés, 1 reçu et aucune donnée. Ce profil correspond à un défaut décrit par Rosay et al. (2022) : la fin d'une connexion TCP est découpée en flux séparés, aux statistiques semblables en trafic normal et en attaque, et étiquetés de façon incohérente. Le lien est probable, mais nous ne l'avons pas vérifié sur les paquets bruts.

Les erreurs sont aussi plus souvent incertaines que les bonnes prédictions : 35 % des attaques manquées et 40 % des fausses alertes ont un score entre 0,2 et 0,8, contre moins de 1 % des prédictions correctes. La majorité des attaques manquées le sont toutefois avec assurance (score médian 0,02). Changer le seuil n'en corrigerait donc qu'une partie.

### 5.5 Robustesse : le modèle dépend-il d'une seule feature ?

Dans le modèle final, `Bwd Packet Length Std` représente 55 % de l'importance (gain). Nous avons réentraîné la même configuration sans cette feature, puis sans les cinq plus importantes, en comparant sur la validation.

| Variante | F1 macro (validation) | Feature la plus importante |
|---|---|---|
| Toutes les features | 0,9969 | Bwd Packet Length Std |
| Sans Bwd Packet Length Std | 0,9969 | Bwd Packet Length Mean (37 %) |
| Sans les 5 plus importantes | 0,9968 | Bwd Packet Length Mean (44 %) |

Le modèle ne dépend pas d'une seule feature : les features de taille de paquets sont redondantes, ce que confirme la duplication de features relevée par Rosay et al. (2022). Une forte importance ne signifie pas qu'une feature est indispensable.

### 5.6 Benchmark C : types d'attaque jamais vus (diagnostic)

Pour vérifier si le détecteur trouve des types d'attaque qu'il n'a jamais vus, nous l'avons entraîné sans DDoS ni attaques web (ces fichiers ne sont que dans le test, avec une part du trafic Benign du lundi). Ce diagnostic ne sert pas à choisir le modèle.

| F1 macro | Recall malveillant | Précision | Fausses alertes | PR-AUC |
|---|---|---|---|---|
| 0,844 | 62,6 % | 97,9 % | 0,57 % | 0,902 |

Quand le modèle signale un flux, il a presque toujours raison (précision 97,9 %), mais il manque environ un tiers des attaques qu'il n'a jamais vues. Presque tous les manques sont du DDoS (recall 62,2 % sur 128 014 flux), alors que le modèle avait vu les attaques DoS voisines. Les attaques web sont mieux détectées (brute force 86,7 %, XSS 92,6 %). Le modèle apprend donc les attaques qu'il a vues plus qu'une notion générale de « malveillant ».

C'est le troisième échelon de l'échelle de la section 1 : **99,2 % pour la suite d'attaques connues (A), 69-99 % pour une nouvelle session d'un type connu (B), et environ 63 % pour les types jamais vus (C).**

### 5.7 Limites du détecteur

- Il juge chaque flux isolément, alors que beaucoup d'erreurs s'expliqueraient en regardant les flux voisins.
- Il ne reconnaît bien que ce qui ressemble à ce qu'il a vu (benchmark B, attaques manquées atypiques, benchmark C).
- Les scores héritent des défauts du dataset : étiquettes douteuses et features mal calculées.
- Trois types d'attaque ont trop peu de lignes pour être évalués.

---

## 6. Étape 2 : nommer l'attaque

Le détecteur dit « malveillant » mais pas quelle attaque. L'étape 2 garde le détecteur tel quel et ajoute un modèle qui nomme l'attaque. Code : `nids/stage2.py` ; notebooks 09 (multi-classe) et 10 (un-contre-tous).

### 6.1 Conception

- **Étape 1 (détecteur) :** exactement le modèle final des sections 4 et 5 (`models/model.json`).
- **Étape 2 (identificateur) :** un modèle multi-classe entraîné **uniquement sur des flux malveillants**. Chaque flux signalé par l'étape 1 passe à l'étape 2, qui donne le type d'attaque (13 types). Un flux non signalé est appelé Benign.
- **Même protocole que pour le détecteur :** même découpage séquentiel 64/16/20 par (fichier, type d'attaque), même dédoublonnage, mêmes features moins les 8 colonnes constantes (69, voir 2.4), tous les choix faits sur la validation, test évalué une seule fois et verrouillé (`models/test_evaluation_etape2.json`). Le modèle multi-classe final, réentraîné sur les attaques de train + validation, est enregistré dans `models/stage2_model.json` et utilisé par l'inférence (section 7).

Un modèle *binaire* choisit entre deux réponses. Un modèle *multi-classe* choisit entre trois ou plus. L'étape 2 choisit parmi 13 types d'attaque, à partir des 69 statistiques d'un flux déjà signalé comme malveillant. Elle répond toujours par un type qu'elle connaît : elle n'a pas de réponse « aucun de ceux-là », ce qui compte pour les attaques jamais vues (6.5).

**Un seul modèle pour tous les types.** Nous utilisons **un seul** modèle multi-classe plutôt qu'un modèle par fichier. La plupart des fichiers ne contiennent qu'un seul type d'attaque (DDoS, Bot, PortScan, Infiltration) : un modèle par fichier n'aurait rien à départager, et il n'y aurait pas de règle claire pour décider quel modèle par fichier répond pour un flux donné.

### 6.2 Sélection de l'étape 2 (validation, vraies attaques uniquement)

Les types d'attaque sont très déséquilibrés (DoS Hulk a 110 621 flux de train, Heartbleed 7). Nous avons donc comparé un RandomForest avec poids de classe, XGBoost avec poids équilibrés et XGBoost sans poids. La règle, fixée avant de regarder le test : F1 macro sur les types d'au moins 30 flux de validation (arrondi à 0,001), puis recall moyen par type.

| Modèle d'étape 2 | F1 macro (types >= 30 flux) | Recall moyen par type | Accuracy |
|---|---|---|---|
| RandomForest (équilibré) | 0,8125 | 0,8267 | 99,19 % |
| **XGBoost (poids équilibrés)** | **0,8240** | 0,8329 | 99,25 % |
| XGBoost (sans poids) | 0,8214 | 0,8345 | 99,28 % |

Les trois modèles sont très proches : le choix entre eux n'est donc pas très significatif. Sur la validation, ce sont les mêmes types qui sont difficiles pour les trois (Bot, attaques web).

### 6.3 Résultat final (test, évalué une seule fois)

Les deux étapes ont été réentraînées sur train + validation.

**Détection.** L'étape 1 étant le détecteur, les chiffres de détection sont identiques (F1 macro 0,9960, recall malveillant 99,22 %, précision 99,43 %, fausses alertes 0,10 %). L'étape 2 ne détecte pas plus d'attaques. Ce qu'elle ajoute, c'est le type.

**Nommage.** Sur les 67 306 attaques du test, 523 ont été manquées par l'étape 1 et 2 036 ont été signalées mais avec un mauvais type : environ **96,2 % sont donc à la fois détectées et correctement nommées**. L'étape 2 seule, sur des flux qui sont réellement des attaques, a une accuracy de 96,55 %.

| Type d'attaque | Flux de test | Recall (bon type) | Manquées par l'étape 1 | Signalées, mauvais type |
|---|---|---|---|---|
| DDoS | 25 603 | 99,84 % | 40 | 0 |
| DoS GoldenEye | 2 058 | 99,76 % | 0 | 5 |
| DoS Slowhttptest | 1 046 | 99,04 % | 2 | 8 |
| FTP-Patator | 1 187 | 99,07 % | 9 | 2 |
| SSH-Patator | 644 | 98,14 % | 12 | 0 |
| DoS Hulk | 34 570 | 94,21 % | 349 | 1 651 |
| DoS slowloris | 1 077 | 85,05 % | 4 | 157 |
| Bot | 288 | 81,94 % | 52 | 0 |
| PortScan | 392 | 77,81 % | 39 | 48 |
| Web attack - brute force | 294 | 68,03 % | 0 | 94 |
| Web attack - XSS | 131 | 39,69 % | 9 | 70 |
| Infiltration | 8 | 75,0 % | 2 | 0 |
| Web attack - SQL injection | 5 | 40,0 % | 2 | 1 |
| Heartbleed | 3 | 0,0 % | 3 | 0 |

Le F1 macro sur Benign et les 11 types d'au moins 30 flux de test est de 0,805, et le recall moyen par type (mêmes 11 types) est de 0,857, contre 0,964 pour le détecteur sur la question binaire. Les deux valeurs ne portent pas sur la même tâche : ici 14 classes doivent être justes, là seulement deux.

**Ce qui se passe mal.**

- **Les attaques web sont confondues entre elles.** 93 des 294 flux de brute force sont appelés XSS, et 68 des 131 flux XSS sont appelés brute force. Ces flux sont très proches dans les 77 statistiques : le type est donc le point faible du pipeline, même si ces flux sont bien détectés comme malveillants.
- **DoS Hulk est parfois appelé PortScan** (1 418 flux, 4,1 % de Hulk). Cela explique aussi la faible précision de PortScan pour l'étape 2 seule (19 %). Nous n'avons pas vérifié pourquoi. Des flux avec presque aucune donnée échangée se ressemblent d'une attaque à l'autre, ce qui pourrait être la cause, et concorde avec le poids des flux sans données dans les erreurs du détecteur (5.4).
- **Les erreurs s'additionnent.** Une attaque manquée par l'étape 1 n'atteint jamais l'étape 2 : le taux de nommage ne peut donc pas dépasser les 99,22 % de détection.
- **Les types rares** (Heartbleed 3 flux de test, SQL Injection 5, Infiltration 8) ne sont pas interprétables.

### 6.4 Variante : un modèle par attaque (un-contre-tous)

Le modèle multi-classe ne peut répondre que par un type qu'il connaît. Une alternative est d'entraîner **un modèle binaire par type d'attaque** : « cette attaque / pas cette attaque ». La classe « pas » regroupe tout le reste, flux normaux et toutes les autres attaques. C'est l'approche *un-contre-tous* (one-vs-rest).

**Conception.**

- **Étape 1 :** inchangée, donc résultats de détection identiques.
- **Étape 2b :** 13 modèles XGBoost binaires, un par type d'attaque, entraînés sur **tous** les flux du train. Un flux signalé par l'étape 1 passe par les 13 modèles. Si le meilleur score est d'au moins 0,5, le flux reçoit ce type. Si **aucun modèle n'atteint 0,5**, la réponse est **« Inconnu »** : malveillant, mais d'aucun type connu du système.
- **Espoir :** la réponse « inconnu » permettrait d'éviter de nommer une nouvelle attaque avec un mauvais type.
- Mêmes jeux, mêmes métriques, choix sur la validation uniquement, test évalué une seule fois et verrouillé (`models/test_evaluation_etape2_un_contre_tous.json`). L'étape 2 multi-classe est réentraînée dans le même notebook pour la comparaison.
- **Réglages.** Chaque modèle binaire a 150 arbres (le multi-classe en a 300 ; un ensemble de 13 modèles un-contre-tous est coûteux à entraîner), donc la comparaison n'est pas parfaitement équivalente. Deux réglages de poids de classe ont été comparés sur la validation (aucun, ou `scale_pos_weight` plafonné à 100), et le plafonné a été retenu. Le seuil de 0,5 a été fixé à l'avance.

**Validation.**

| Étape 2 (seule, sur les vraies attaques) | Bon type | Mauvais type | Inconnu | F1 macro (types >= 30 flux) |
|---|---|---|---|---|
| Multi-classe | 99,25 % | 0,75 % | 0 % | 0,8240 |
| Un-contre-tous, sans poids | 98,90 % | 0,22 % | 0,88 % | 0,8254 |
| **Un-contre-tous, poids plafonné à 100** | 99,03 % | 0,22 % | 0,75 % | **0,8340** |

Le seuil n'est pas un levier utile : le faire passer de 0,3 à 0,9 ne change le taux d'inconnu que de 0,64 % à 0,83 %. Les modèles répondent presque toujours près de 0 ou près de 1.

**Test (évalué une seule fois).** Les 67 306 attaques du test, à travers tout le pipeline :

| | Multi-classe | Un-contre-tous |
|---|---|---|
| Bon type | 64 747 (96,20 %) | 64 799 (96,28 %) |
| Manquées par l'étape 1 | 523 | 523 |
| Signalées, **inconnu** | 0 | 324 |
| Signalées, **mauvais type** | 2 036 (3,02 %) | 1 660 (2,47 %) |
| Flux Benign signalés (fausses alertes) | 380 nommés | 339 nommés + 41 inconnus |

| Type d'attaque | Flux de test | Multi-classe : bon type | Un-contre-tous : bon type | Un-contre-tous : inconnu | Un-contre-tous : mauvais type |
|---|---|---|---|---|---|
| DDoS | 25 603 | 99,84 % | 99,82 % | 7 | 0 |
| DoS GoldenEye | 2 058 | 99,76 % | 99,76 % | 1 | 4 |
| DoS Slowhttptest | 1 046 | 99,04 % | 98,95 % | 1 | 8 |
| FTP-Patator | 1 187 | 99,07 % | 97,89 % | 16 | 0 |
| SSH-Patator | 644 | 98,14 % | 92,39 % | 37 | 0 |
| DoS Hulk | 34 570 | 94,21 % | 94,74 % | 161 | 1 309 |
| DoS slowloris | 1 077 | 85,05 % | 77,72 % | 40 | 196 |
| Bot | 288 | 81,94 % | 81,94 % | 0 | 0 |
| PortScan | 392 | 77,81 % | 73,98 % | 57 | 6 |
| Web attack - brute force | 294 | 68,03 % | **88,44 %** | 1 | 33 |
| Web attack - XSS | 131 | 39,69 % | **12,21 %** | 3 | 103 |
| Infiltration | 8 | 75,0 % | 75,0 % | 0 | 0 |
| Web attack - SQL injection | 5 | 40,0 % | 40,0 % | 0 | 1 |
| Heartbleed | 3 | 0,0 % | 0,0 % | 0 | 0 |

**Ce que nous concluons sur la variante.**

- **Les deux secondes étapes nomment à peu près aussi bien.** 96,20 % contre 96,28 % des attaques sont détectées et correctement nommées, soit 52 flux d'écart sur 67 306 : avec un seul découpage et une seule graine, nous ne lisons pas cela comme une amélioration.
- **Le un-contre-tous transforme surtout certaines erreurs en « je ne sais pas ».** Les mauvais noms passent de 2 036 à 1 660, mais 324 flux deviennent « inconnu » : le nombre de flux non correctement nommés reste presque le même (1 984 contre 2 036). C'est une erreur plus honnête, mais pas moins d'erreurs.
- **L'effet dépend fortement de l'attaque.** Le brute force s'améliore beaucoup (68,0 % à 88,4 %) et XSS s'effondre (39,7 % à 12,2 %, 103 flux sur 131 mal nommés). Ensemble, les deux attaques web gagnent légèrement (252 à 276 flux corrects sur 425) : le modèle n'a pas résolu la confusion entre attaques web, il l'a déplacée. SSH-Patator (98,1 % à 92,4 %), slowloris et PortScan perdent. 102 des 131 flux XSS sont désormais appelés brute force.
- **Cela coûte plus cher.** 13 modèles au lieu d'1, chacun entraîné sur tout le train. Le modèle multi-classe est plus simple à construire et à maintenir pour un même résultat de nommage. Le un-contre-tous ne vaut son coût que si la réponse « inconnu » est utile à l'application, par exemple pour envoyer ces 324 flux à un humain, et le résultat montre qu'elle ne concerne que peu de cas.

### 6.5 Type d'attaque jamais vu à travers les deux étapes (diagnostic)

L'étape 2 ne peut répondre que par un type qu'elle connaît. Pour voir ce qui se passe face à une attaque jamais vue, nous avons retiré le DDoS de l'entraînement de tous les modèles et fait passer les 25 603 flux DDoS du test à travers eux. Ce diagnostic ne sert à rien choisir, et il n'est **pas comparable** aux 62,6 % de la section 5.6, qui mettait de côté des fichiers entiers.

L'étape 1 a signalé 14 618 des 25 603 flux DDoS (57,1 %). Ce que dit la seconde étape à leur sujet :

| | Multi-classe | Un-contre-tous |
|---|---|---|
| Appelés Bot | 11 592 | 0 |
| Appelés DoS Hulk | 3 026 | 14 547 |
| Appelés PortScan | 0 | 71 |
| **Appelés Inconnu** | 0 | **0** |

Le modèle multi-classe n'a pas de réponse « inconnu » : une nouvelle attaque est donc présentée comme une attaque connue (Bot ou DoS Hulk), même quand la détection fonctionne. L'espoir que le un-contre-tous réponde « inconnu » **n'a pas été confirmé** : le modèle DoS Hulk s'est déclenché sur 14 547 de ces flux avec un score élevé. DDoS et Hulk sont deux attaques DoS et se ressemblent probablement dans ces statistiques, mais nous ne l'avons pas vérifié. Le système est aussi sûr de lui, et aussi faux, que le modèle multi-classe. C'est un seul cas : il ne prouve pas que le un-contre-tous ne peut jamais répondre « inconnu » face à une nouvelle attaque, seulement qu'il ne l'a pas fait ici.

---

## 7. Utilisation : architecture du prototype

Un utilisateur fournit les 77 statistiques d'un flux et reçoit une réponse BENIGN ou ATTACK, avec un score et, pour une attaque, son type. Il peut le faire dans un notebook, en ligne de commande ou par une API REST ; les trois utilisent la même classe `Predictor` (`nids/predict.py`).

### 7.1 Pipeline d'inférence

```
1. CICFlowMeter (hors projet)   trafic réseau découpé en flux, 77 statistiques par flux
2. Vérification                 77 features présentes, numériques, finies
3. Remise en ordre              ordre d'entraînement (models/feature_columns.json)
4. Étape 1, XGBoost binaire     score d'attaque comparé au seuil 0,5 : BENIGN ou ATTACK
5. Étape 2, si ATTACK           XGBoost multi-classe : type d'attaque
```

- **En amont (hors projet) :** un outil comme CICFlowMeter transforme le trafic capturé en flux et calcule leurs 77 statistiques.
- **Vérification :** les 77 features doivent être présentes, numériques et finies. Sinon, `Predictor` lève une erreur qui indique le problème (features manquantes, ou valeurs non numériques / non finies) avant d'atteindre le modèle.
- **Remise en ordre :** les features sont remises dans l'ordre exact de l'entraînement, lu dans `models/feature_columns.json`, car XGBoost se fie à la position des colonnes.
- **Détection :** le détecteur `models/model.json`, chargé une seule fois à la création de `Predictor`, calcule le score d'attaque, comparé au seuil lu dans `models/metadata.json` (0,5).
- **Nommage :** pour chaque flux au-dessus du seuil, le modèle de l'étape 2 donne le type d'attaque, à partir des 69 features listées dans `models/stage2_metadata.json`.
- **Réponse :** `{"label": "ATTACK", "attack_score": 0.9997, "threshold": 0.5, "attack_type": "DDoS"}`.

### 7.2 Trois façons de l'utiliser

| Accès | Commande | Usage |
|---|---|---|
| Notebook | `notebooks/07_demo_inference.ipynb` | Démonstration commentée sur les 16 exemples |
| Ligne de commande | `python -m nids.predict --examples`, `--example 3` ou `--file flux.json` | Test rapide, un seul exemple, ou un fichier contenant un flux (`{feature: valeur}`) ou une liste de flux |
| API REST | `uvicorn nids.api:app`, ou l'image Docker ; `POST /predict` avec `{"flows": [...]}` | Intégration dans un autre outil (SIEM, collecteur de flux) ; une requête invalide reçoit une erreur 422 qui indique le problème |

Les trois accès utilisent la même classe `Predictor` : ils ne peuvent donc pas donner des réponses différentes.

### 7.3 Exemples isolés pour l'inférence

Le fichier `examples/exemples_inference.json` (produit par `python -m nids.examples`) contient 16 flux tirés du test, donc jamais vus par le modèle :

| Exemples | Contenu | Prédiction du modèle |
|---|---|---|
| 1-2 | Trafic normal (lundi, vendredi) | BENIGN, correct |
| 3-13 | Une attaque de chaque grand type (DDoS, Hulk, GoldenEye, slowloris, Slowhttptest, FTP, SSH, PortScan, Bot, Web Brute Force, XSS) | ATTACK, correct |
| 14 | Flux Hulk sans aucune donnée échangée | BENIGN (erreur, score 0,39) |
| 15 | Flux Bot | BENIGN (erreur, score 0,23) |
| 16 | Flux normal dans une zone ambiguë | ATTACK (erreur, score 0,72) |

Les trois erreurs sont volontaires : elles montrent en démonstration les limites décrites en 5.4. `Predictor` redonne les 16 réponses attendues sur ces exemples. Le type donné par l'étape 2 est juste pour 10 des 11 attaques détectées (le flux slowloris est appelé DoS Slowhttptest, une autre attaque DoS lente), et la fausse alerte (exemple 16) est appelée DoS GoldenEye : une fausse alerte reçoit aussi un type d'attaque.

### 7.4 Limites du prototype

- Il reçoit des statistiques déjà calculées, pas du trafic brut. En production, il faudrait placer un extracteur de flux en amont.
- `attack_score` est un score de confiance, pas une probabilité calibrée : la pondération `scale_pos_weight` le décale vers le haut.
- L'API n'a ni authentification ni limitation des requêtes : elle est prévue pour un réseau interne, derrière un proxy.

---

## 8. Limites et pistes d'amélioration

La limite principale est que le système reconnaît surtout ce qu'il a déjà vu, flux par flux. Chaque limite ci-dessous s'appuie sur une mesure ou une source.

| Limite | Ce qui la montre | Piste d'amélioration |
|---|---|---|
| Chaque flux est jugé isolément | Erreurs concentrées sur les flux sans données et sur les fins d'attaque (5.4) | Ajouter des features agrégées sur plusieurs flux (même source, même fenêtre de temps) |
| Généralisation limitée à une nouvelle session (benchmark B) | GoldenEye passe de 100 % à 69 %, PortScan de 90 % à 79 % (5.3) | Entraîner sur des sessions plus variées ; suivre le recall par type |
| Types d'attaque jamais vus (benchmark C) mal détectés et mal nommés | Recall d'environ 63 % (5.6) ; l'étape 2 les appelle Bot ou DoS Hulk, et le un-contre-tous ne répond jamais « inconnu » (6.5) | Un mécanisme « inconnu » qui ne dépend pas des scores des modèles d'attaque : détecteur d'anomalies entraîné sur du trafic normal seul, ou distance aux flux d'attaque connus |
| Confusion entre attaques voisines | Brute force web / XSS / SSH-Patator, Hulk appelé PortScan (6.3) | Regrouper par famille d'attaque, ou ajouter des features qui les séparent |
| Défauts du dataset (étiquettes, calcul des features) | 566 conflits d'étiquette ; 32 fausses alertes impossibles à éviter (Engelen et al., 2021 ; Rosay et al., 2022) | Comparer avec une version corrigée du dataset, comme celle proposée par Rosay et al. |
| Trois types trop rares pour être évalués | Heartbleed (3 lignes de test), SQL Injection (5), Infiltration (8) | Regrouper par famille d'attaque, collecter ou générer plus d'exemples, ou utiliser un autre dataset |
| Recherche d'hyperparamètres réduite | 12 configurations ; RandomForest limité à un quart des lignes par arbre ; étape 2 un-contre-tous à 150 arbres | Lancer la grille complète prévue (44 configurations, `--size full`) en analyse de sensibilité |
| Un découpage, une graine | Aucun intervalle de confiance ; les petits écarts (par exemple entre les candidats d'étape 2) ne sont pas interprétables | Répéter l'évaluation avec plusieurs graines |
| Seuil fixe de 0,5 et score non calibré | La pondération déplace surtout le seuil (4.3) | Régler le seuil sur la validation selon un budget de fausses alertes ou le coût relatif des deux erreurs ; calibrer le score |
| Données de laboratoire (2017) | Trafic généré sur un réseau de test | Valider sur un autre dataset (par exemple CSE-CIC-IDS2018) ou sur un trafic réel |
| API sans authentification | Prévue pour un réseau interne (7.4) | Ajouter authentification, journalisation des décisions et suivi de la dérive des scores |

---

## 9. Conclusion

Deux travaux ont été menés sur le même dataset et le même protocole : une évaluation sans fuite et un détecteur binaire sur données fusionnées (étape 1), et une extension qui nomme l'attaque (étape 2, en deux versions). Ensemble, ils répondent à deux questions : *peut-on distinguer les flux malveillants des flux normaux ?* et *peut-on ensuite dire de quelle attaque il s'agit ?*

### Ce qui a fonctionné

- **Reconnaître des attaques connues à partir de statistiques de flux est presque résolu.** Un seul modèle XGBoost, entraîné sur tous les jours fusionnés avec chaque attaque renommée « malveillant », détecte 99,22 % des attaques du test avec 0,10 % de fausses alertes. Un modèle simple sur données tabulaires suffit, sans réseau de neurones. La régression logistique, la baseline, fait nettement moins bien sur les fausses alertes (environ 24 fois plus).
- **Fusionner tout et prédire « malveillant » est un bon choix de conception.** Garder le nom d'attaque d'origine uniquement pour l'évaluation a donné un modèle simple, évité le problème des types rares (3 à 8 flux de test) et permis malgré tout une analyse détaillée par type d'attaque.
- **Nommer l'attaque est possible en seconde étape.** Ajouter un modèle multi-classe après le détecteur nomme correctement environ 96 % des attaques. Il ne détecte pas plus d'attaques, puisque le détecteur est le même, mais il apporte une information dont un analyste a besoin : quelle attaque est en cours.
- **Le résultat est robuste aux choix d'implémentation.** Le modèle ne dépend pas d'une seule feature (les features de taille de paquets sont redondantes), et RandomForest, XGBoost et les différents candidats d'étape 2 tombent tous à des valeurs proches.

### Ce que les expériences enseignent

1. **Le score dépend de la question posée, bien plus que du modèle.** Un même type de modèle obtient 99,2 % de recall sur la suite d'attaques connues, 69 à 99 % sur une nouvelle session d'un type connu (GoldenEye 69 %, PortScan 79 %, SSH-Patator 99 %), et seulement 57 à 63 % sur des types jamais vus (deux diagnostics indépendants). Le détecteur a surtout appris les attaques qu'on lui a montrées, pas une notion générale de « malveillant ». Un score élevé sur le test standard ne doit donc pas se lire « le système détecte les attaques », seulement « il reconnaît des attaques semblables à celles qu'il a vues ».
2. **Un seul chiffre global cache les points faibles.** Le recall global de 99,2 % cache un recall de 82 % pour Bot (et 11 % sur la validation, donc dépendant de la période), des attaques web correctement nommées seulement 40 à 68 % du temps, et des types avec si peu de flux (Heartbleed, SQL Injection, Infiltration) qu'on ne peut rien en dire. Le recall par type d'attaque a été la métrique la plus utile du projet, et l'accuracy aurait été trompeuse (85 % pour un modèle qui répond toujours « benign »).
3. **Le protocole d'évaluation doit être construit avec soin.** Les flux d'attaque sont des quasi-copies les uns des autres, et les flux normaux sont répétés d'un fichier à l'autre. Un découpage aléatoire donne 0,998 de F1 macro et un découpage chronologique conscient des fuites 0,996 : le chiffre principal a peu bougé, mais seul le second est défendable, et les grands écarts apparaissent ailleurs (attaques vues contre non vues, validation contre test pour Bot). Découper sans mélange par type d'attaque, retirer les doublons exacts entre jeux, choisir le modèle sur une validation et ne toucher le test qu'une fois rendent les 99,2 % crédibles.
4. **Les erreurs du détecteur ne sont pas aléatoires.** Les 523 attaques manquées sont des flux atypiques qui ne ressemblent à rien de ce que le modèle a vu, et les fausses alertes sont surtout des fins de connexion TCP sans données, dans une zone où les deux classes se chevauchent, en partie à cause du bruit d'étiquetage du dataset. Une partie de l'erreur restante ne peut être corrigée par aucun modèle.
5. **Les deux erreurs n'ont pas le même coût.** Le détecteur manque 523 attaques et déclenche 380 fausses alertes sur 436 494 flux. Pour un vrai IDS, une attaque manquée et une fausse alerte ne coûtent pas pareil : le seuil de décision (0,5 ici) et les poids de classe doivent être fixés d'après le coût de chaque erreur, et non laissés par défaut. Nous avons gardé la pondération précisément parce qu'une attaque manquée coûte plus cher.
6. **Un classifieur tend à répondre par une classe qu'il connaît, et avec assurance.** La seconde étape multi-classe a appelé les flux DDoS jamais vus « Bot » ou « DoS Hulk », ce qui est pire que pas de réponse, car cela paraît fiable. Donner au système une réponse « inconnu » explicite (un modèle par attaque, « inconnu » si aucun ne se déclenche) n'a pas réglé cela : les modèles étaient tout aussi sûrs d'eux, et les mêmes flux DDoS ont été appelés « DoS Hulk ». Refuser de répondre ne peut pas reposer sur le score de modèles qui n'ont vu que des attaques connues.
7. **Une conception plus complexe n'est pas forcément meilleure.** Un modèle par attaque a donné le même taux de nommage qu'un seul modèle multi-classe (96,28 % contre 96,20 %), avec 13 fois plus de modèles, et a déplacé les erreurs d'un type d'attaque à l'autre au lieu de les supprimer.

### Limites de ce travail

- Un seul dataset, capturé en 2017 sur un réseau contrôlé : les résultats ne disent rien d'un réseau réel ni des attaques d'aujourd'hui.
- Plusieurs types d'attaque sont trop rares pour être jugés (3 à 8 flux de test), et certains outils d'attaque produisent des flux quasi identiques du début à la fin, ce qui rend le test plus facile qu'une situation réelle.
- Les résultats viennent d'un découpage et d'une graine. Il n'y a pas d'intervalle de confiance : les petits écarts ne doivent pas être interprétés.
- Le prototype reçoit des statistiques de flux déjà calculées, pas du trafic brut.

### Pistes pour la suite

- Donner au système un moyen de refuser de répondre qui ne dépende pas de la confiance des modèles d'attaque, par exemple un détecteur d'anomalies entraîné sur du trafic normal seul, ou une distance aux flux d'attaque connus, puisqu'un seuil sur les scores n'a pas fonctionné.
- Ajouter du contexte aux décisions (features agrégées sur plusieurs flux) pour réduire les erreurs sur les flux sans données et les fins d'attaque.
- Tester le modèle sur un autre dataset (par exemple CSE-CIC-IDS2018) pour mesurer ce qu'il reste des 99,2 % hors de CICIDS2017.
- Collecter ou générer plus d'exemples des attaques rares, ou les regrouper par famille, puis répéter l'évaluation avec plusieurs graines.
- Fixer le seuil d'après un budget de fausses alertes et calibrer le score.

---

## Annexes

### A. Dépôt et reproductibilité

Le code du pipeline n'existe qu'une fois, dans le paquet `nids/` ; les notebooks, la ligne de commande et l'API l'importent, ce qui empêche toute divergence entre eux.

```
network-intrusion-detection-ml/
├── data/download.py      téléchargement des 8 fichiers parquet dans data/raw/
├── nids/                 le pipeline : une seule version, utilisée partout
│   ├── config.py           réglages (chemins, découpage 64/16/20, graine)
│   ├── data.py             chargement, découpage, nettoyage
│   ├── diagnostics.py      mesure des fuites
│   ├── evaluate.py         métriques globales et par type
│   ├── train.py            détecteur : grille, modèle final, test unique
│   ├── analysis.py         erreurs, benchmarks B et C, robustesse, découpages
│   ├── stage2.py           étape 2 : nommer l'attaque
│   ├── examples.py         sélection des exemples d'inférence
│   ├── predict.py          inférence (classe Predictor) et ligne de commande
│   └── api.py              API REST (FastAPI)
├── notebooks/            01 à 10
├── results/              résultats intermédiaires (régénérables)
├── models/               modèles finaux, features, fiches, verrous du test
├── examples/             16 flux du test pour la démonstration
├── tests/                tests unitaires et d'intégration
├── docs/                 ce rapport et la présentation
└── Dockerfile            image de l'API
```

Pour reproduire les résultats :

```
pip install -r requirements.txt
python data/download.py                  # ou copier les 8 parquet dans data/raw/
python -m nids.train grid --size small   # détecteur : grille évaluée sur la validation
python -m nids.train final               # meilleure configuration, train + validation
python -m nids.train test                # évaluation unique du test, puis verrou
python -m nids.analysis errors           # analyse des erreurs
python -m nids.analysis episodes         # benchmark B
python -m nids.analysis unseen           # benchmark C
python -m nids.analysis ablation         # robustesse
python -m nids.analysis splits           # comparaison avec trois découpages courants
python -m nids.stage2 select             # étape 2 : choix sur la validation
python -m nids.stage2 final              # modèle final de l'étape 2
python -m nids.stage2 test               # test unique de l'étape 2, puis verrou
python -m nids.stage2 unseen             # étape 2 face au DDoS jamais vu
python -m nids.examples                  # exemples d'inférence
```

Les tests sont verrouillés : `python -m nids.train test` refuse de s'exécuter dès que `models/test_evaluation.json` existe, et `python -m nids.stage2 test` n'écrit ses verrous que s'ils n'existent pas ; sinon, il recalcule les prédictions et vérifie qu'elles redonnent exactement les résultats verrouillés, sans rien choisir. Définir `CICIDS_DATA_DIR` (variable d'environnement ou fichier `.env`) si les données ne sont pas dans `data/raw/`.

Traçabilité :

| Résultat | Code | Fichier de résultat | Notebook |
|---|---|---|---|
| Données, exploration | `nids/data.py` | - | 01 |
| Découpage, fuites, comparaison des découpages | `nids/data.py`, `nids/diagnostics.py`, `nids/analysis.py splits` | `results/comparaison_decoupages.json` | 02 |
| Grille sur la validation, test officiel (benchmark A) | `nids/train.py` | `results/grid_small.csv`, `models/test_evaluation.json` | 03 |
| Analyse des erreurs | `nids/analysis.py errors` | `results/analyse_erreurs.json` | 04 |
| Benchmark B | `nids/analysis.py episodes` | `results/benchmark_B_episodes.json` | 05 |
| Robustesse | `nids/analysis.py ablation` | `results/ablation_features.json` | 06 |
| Inférence | `nids/predict.py`, `nids/examples.py`, `nids/api.py` | `examples/exemples_inference.json` | 07 |
| Benchmark C | `nids/analysis.py unseen` | `results/benchmark_C_types_inconnus.json` | 08 |
| Étape 2, multi-classe | `nids/stage2.py` | `results/stage2_*.json`, `models/test_evaluation_etape2.json` | 09 |
| Étape 2, un-contre-tous | `nids/stage2.py` | `results/stage2_*.json`, `models/test_evaluation_etape2_un_contre_tous.json` | 10 |

### B. Références

- Sharafaldin, I., Habibi Lashkari, A., Ghorbani, A. A. (2018). *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.* ICISSP. Page officielle : CIC-IDS2017. Mirror utilisé : CIC-IDS2017 sur Kaggle (`dhoogla`).
- Chen, T., Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* KDD.
- Grinsztajn, L., Oyallon, E., Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?* NeurIPS, Datasets and Benchmarks.
- Arp, D. et al. (2022). *Dos and Don'ts of Machine Learning in Computer Security.* USENIX Security.
- Engelen, G., Rimmer, V., Joosen, W. (2021). *Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study.* IEEE Security and Privacy Workshops.
- Rosay, A., Cheval, E., Carlier, F., Leroux, P. (2022). *Network Intrusion Detection: A Comprehensive Analysis of CIC-IDS2017.* ICISSP.
- Sommer, R., Paxson, V. (2010). *Outside the Closed World: On Using Machine Learning for Network Intrusion Detection.* IEEE Symposium on Security and Privacy.
