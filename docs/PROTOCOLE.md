# Protocole (version 0.2, 21 décembre 2026)

À relire avec les co-auteurs, puis à figer **avant** le premier entraînement.

## Données

**Choix du projet :** aucune donnée du Beth Israel (hôpital A du Challenge, MIMIC). *(Modifié par l'amendement 1, en fin de document.)*

**Étape 1, développement : Emory** (Atlanta, États-Unis), mesuré sur les données :

| | Patients | Avec sepsis |
|---|---|---|
| Entraînement | 11 000 | 628 |
| Validation | 2 000 | 114 |
| Calibration | 3 000 | 172 |
| Test interne | 4 000 | 228 |
| **Total** | **20 000** | **1 142 (5,7 %)** |

761 995 heures-patient, dont 1,41 % positives. Valeurs manquantes : 31,1 % pour les signes vitaux, 96,2 % pour les analyses. 223 patients sont positifs dès la première heure.

**Étape 2, test externe : HiRID** (Berne, Suisse) : environ 34 000 admissions, 2008 à 2016, une valeur toutes les 2 minutes.

## Hypothèses

- **H1.** À charge d'alarmes égale, une règle qui utilise σ détecte plus de sepsis à temps que la même règle fondée sur p seul.
- **H2.** σ détecte mieux les erreurs que la distance au seuil, −abs(p − seuil). L'article 1 suggère que non.
- **H3.** L'avantage éventuel de σ diminue d'Emory à HiRID.

Un résultat négatif est publiable s'il est précis : on rapporte l'écart et son intervalle de confiance, pas seulement une p-value.

## Critère principal

Différence de **sensibilité par patient** (au moins une alarme entre 12 h avant et 3 h après le début du sepsis) entre la règle avec σ et la règle avec p seul, à **1 fausse alarme par 24 heures-patient au plus**, mesurée d'abord sur le test d'Emory, puis sur HiRID. Le seuil est choisi sur la calibration d'Emory. La charge réellement obtenue sur HiRID est toujours rapportée.

*À valider avec un clinicien : le niveau de charge acceptable.*

Critères secondaires : score d'utilité officiel du Challenge, AUROC, AUPRC, calibration, délai d'avance, détection des erreurs, courbe risque-couverture.

## Méthodes comparées

1. Scores cliniques partiels (qSOFA et SOFA ne sont pas calculables en entier : pas de GCS ni de vasopresseurs)
2. Gradient boosting (référence forte sur données tabulaires)
3. GRU ou LSTM causal, puis CNN causal + LSTM
4. Incertitudes : MC Dropout (BatchNorm en inférence), ensemble profond de 5 modèles, prédiction conforme, distance au seuil

Politiques d'alarme : seuil simple, hystérésis (k heures consécutives), mise en silence après alarme, avec ou sans σ.

## Règle d'analyse de l'étape 2 (écrite avant de voir les résultats)

- Le réglage du LSTM (taille, dropout) est choisi avec la graine 0, sur l'AUROC de validation. Les résultats utilisent les graines 1 à 10.
- Règle sans incertitude : alarme si p ≥ seuil. Règle avec incertitude : alarme si p + α·σ ≥ seuil, α entre −2 et 2.
- α et les seuils viennent de la calibration, à 1 fausse alarme par 24 heures-patient. En cas d'égalité, on garde α = 0.
- Résultat principal : écart de sensibilité par patient, moyenne des modèles, IC 95 % par bootstrap des patients.
- La prédiction conforme fondée sur p seul revient à changer le seuil : elle ne constitue pas une règle d'alarme différente. Il faudrait un score fondé sur autre chose que p.
- La limite de 1 fausse alarme par 24 h reste provisoire, en attente d'un avis clinique.

## Règles contre les fuites

- Découpage par patient, jamais par heure.
- À l'heure t, seules les mesures jusqu'à t sont utilisées : report de la dernière valeur, jamais d'interpolation. Le BiLSTM de l'article 1 n'est permis que sur une fenêtre qui s'arrête à t.
- Médianes, normalisation, hyperparamètres et seuils viennent d'Emory seulement.
- L'étiquette est **déjà avancée de 6 h** : début du sepsis = première heure positive + 6. Ne pas décaler une deuxième fois.
- Les patients positifs dès la première heure ont un début mal connu : analyse principale avec eux, analyse de sensibilité sans eux.
- L'absence d'une mesure est informative et dépend de l'hôpital : tester avec et sans indicateurs de données manquantes.
- Le test d'Emory (4 000 patients), puis HiRID, ne sont ouverts qu'une fois, quand modèles et seuils sont figés.
- Seules les variables présentes dans les deux bases sont utilisées dans le modèle principal.

## Statistiques

Bootstrap **par patient** (2 000 tirages), 10 graines d'entraînement, comparaisons appariées, correction de Holm sur H1 à H3. Rédaction selon TRIPOD+AI.

## Étapes

1. Relire l'état de l'art et figer ce protocole
2. Gradient boosting sur Emory : vérifier que les scores sont plausibles
3. Modèles séquentiels causaux
4. Incertitudes et politiques d'alarme, réglées sur Emory
5. Ouverture unique du test d'Emory
6. Test externe sur HiRID
7. Manuscrit

**Point de décision après l'étape 4 :** si σ n'apporte rien même sur Emory, l'article devient une mise en garde méthodologique, plus la comparaison des politiques d'alarme.

## Rendre HiRID comparable à Emory

1. Ramener HiRID d'une valeur toutes les 2 minutes à une valeur par heure.
2. Faire correspondre les variables et les unités.
3. **Construire l'étiquette sepsis** : ce n'est pas une colonne prête comme dans le Challenge. Il faut la calculer selon Sepsis-3 (suspicion d'infection + hausse du SOFA de 2 points).
4. Vérifier si les cultures microbiologiques existent dans HiRID. Sinon, la suspicion d'infection reposera sur les antibiotiques, et la définition différera de celle d'Emory. Voir la méthode de Moor et al. 2023, qui ont utilisé une base suisse.

## Risques

- **Un seul hôpital d'entraînement** : 628 patients avec sepsis, c'est peu pour un réseau profond.
- **228 patients avec sepsis dans le test** : une petite différence entre méthodes pourrait rester invisible. Compléter par une validation croisée par patient.
- **Pas de HiRID, pas de test externe.** Emory seul suffit pour développer, pas pour viser un Q1. Bases de secours : AmsterdamUMCdb, SICdb.
- **Changement de pays et de définition à la fois** : il faudra séparer l'effet de la population de celui de l'étiquette.

## Règle d'analyse de l'étape 4 : HiRID (fixée le 22/12/2026, avant tout accès aux données)
- Modèles, normalisation, seuils et α : **ceux d'Emory, figés** (gradient boosting de l'étape 1, LSTM 128/0,3 graines 1–10, 2 ensembles). Rien n'est réentraîné ni recalibré sur HiRID.
- Harmonisation : corrigée uniquement d'après le tableau de `step4_hirid_check.py` (unités, présence), jamais d'après les performances.
- Critère principal : même comparaison qu'à l'étape 2 (sensibilité patient, p seul contre p + α·σ, cible 1 FA / 24 h fixée sur la calibration Emory), avec la charge réellement observée à Berne.
- Secondaire : la même comparaison avec des seuils ajustés à charge égale sur HiRID (« sens_diff_matched »), pour séparer l'effet du changement de charge de celui de l'incertitude ; détection d'erreurs par type de décision ; AUROC/AUPRC.
- Analyse de sensibilité prévue : sans les patients positifs dès la première heure.
- Seuls des résultats agrégés sortent de l'ordinateur local.

## Amendement 1 : hôpital A du Challenge comme test externe (28/12/2026)

**Statut de l'amendement 1 : APPROUVÉ** (accord de C. Daoui rapporté par I. Dahamou le 28/12/2026, avant toute prédiction sur l'hôpital A).

**Changement.** Le choix initial « aucune donnée du Beth Israel » est levé. L'hôpital A du Challenge 2019 (Beth Israel Deaconess Medical Center, Boston ; 20 336 patients) devient le premier test externe. HiRID reste prévu comme second test externe si l'accès est accordé avant la soumission.

**Raison.** L'accès à HiRID est retardé par la procédure d'accréditation. L'hôpital A est en accès libre, avec les mêmes variables et la même définition du sepsis.

**Ce qui était connu au moment de la décision.** Les résultats du test interne d'Emory étaient connus. Aucune donnée de l'hôpital A n'avait été téléchargée ni analysée dans ce projet. Des performances publiées par d'autres équipes sur cet hôpital étaient connues (Aaron et al. 2026). À déclarer dans l'article.

**Règle d'analyse, fixée avant toute prédiction sur l'hôpital A :**
- Modèles, normalisation, seuils et α : **ceux d'Emory, figés**. Rien n'est réentraîné ni recalibré. Tous les patients de l'hôpital A sont inclus.
- Avant l'évaluation, seule une description est permise (effectifs, valeurs manquantes, distributions : `step5_bidmc_check.py`). Elle ne sert pas à modifier les modèles.
- Critère principal : écart de sensibilité par patient entre p + α·σ et p seul, règle simple, cible de 1 fausse alarme par 24 heures-patient fixée sur la calibration d'Emory. La charge réellement observée est toujours rapportée.
- Si les deux règles n'ont pas la même charge à l'hôpital A, l'écart de sensibilité seul ne permet pas de conclure : il est lu avec la comparaison à charge égale (« sens_diff_matched »).
- Secondaire : détection d'erreurs par type de décision, autres règles d'alarme, AUROC, AUPRC.
- Analyse de sensibilité : sans les patients positifs dès la première heure.
- H3 est évaluée d'abord d'Emory vers l'hôpital A, puis vers HiRID si disponible.
- L'évaluation est lancée une seule fois. Toute analyse ajoutée ensuite est signalée comme post hoc.

**Limites.** Les deux hôpitaux sont américains : ce test ne répond pas à la question du changement de pays. Le transfert entre ces deux hôpitaux a déjà été étudié ; l'apport porte sur l'incertitude à charge d'alarmes égale.
