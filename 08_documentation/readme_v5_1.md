# HOLO-RÉSOLUTION — V5.1

## Objet

V5.1 prolonge V5 sans la remplacer. Le fichier autonome `holo_resolution_v5_1.py` audite la signature spectrale normalisée du contraste

\[
Q=\rho-\tau,\qquad \widehat Q=\frac{Q}{\|Q\|_1}.
\]

Il sépare :

1. l'invariance sous conjugaison unitaire commune, plongement isométrique commun et contraction radiale pour `lambda > 0` ;
2. la contractivité de la distance de trace sous un même canal CPTP appliqué aux deux états ;
3. l'effacement du contraste par un canal remplaçant.

## Renforcements V5.1

- Construction des neuf opérateurs de Kraus du canal remplaçant associé à `tau = I/3`.
- Vérification numérique de `sum(K†K) = I`.
- Comparaison de la représentation de Kraus à la formule directe `R_tau(X) = Tr(X) tau`.
- Test dédié à `lambda = 0` pour les cinq valeurs de `alpha`.
- Graphique spectral qui identifie explicitement les deux cas où la signature n'est pas définie : `lambda = 0` et canal remplaçant.

## Résultats exécutés

| Mesure | Résultat |
|---|---:|
| Norme de trace initiale | 1.33333333 |
| Distance de trace initiale | 0.66666667 |
| Signature initiale | `[0.5, -0.25, -0.25]` |
| Écart spectral — déphasage | 0.09642365 |
| Écart spectral — amortissement d'amplitude | 0.04713828 |
| Résidu Kraus `sum(K†K)-I` | 0.000e+00 |
| Erreur Kraus/formule directe pour `rho` | 0.000e+00 |
| Erreur Kraus/formule directe pour `tau` | 9.615e-17 |
| Erreur maximale de persistance | 2.220e-16 |
| Distance de trace après remplacement | 0.00000000 |

Les tests automatiques sont tous réussis. Pour les cinq exposants `alpha`, à `lambda = 0`, `rho_lambda = tau`, le contraste est nul et la signature normalisée est indéfinie.

## Portée mathématique

Le canal remplaçant général

\[
R_\omega(X)=\operatorname{Tr}(X)\,\omega
\]

est CPTP. Pour toute paire d'états normalisés, il donne

\[
R_\omega(\rho)=R_\omega(\tau)=\omega.
\]

Une quantité de la paire d'états qui serait exactement invariante sous tous les canaux CPTP communs ne pourrait donc préserver aucune distinction non triviale entre `rho` et `tau`.

La conclusion V5.1 est plus circonscrite : la signature est relative à une classe de transformations admissibles ; la distance de trace est une mesure contractante de distinguabilité.

Ces résultats sont mathématiques et numériques. Ils ne constituent pas une validation physiologique ni une mesure de la conscience.

## Exécution Windows PowerShell

Depuis le répertoire du projet :

```powershell
python -m pip install numpy matplotlib
python .\holo_resolution_v5_1.py
```

Le script crée `results_holo_v5_1` à côté de lui-même. Il ne modifie ni V4 ni V5.

## Contenu de l'archive

- `holo_resolution_v5_1.py` — script complet ;
- `results_holo_v5_1/v5_1_signature_channels_and_singular_cases.png` — spectres et cas singuliers ;
- `results_holo_v5_1/v5_1_trace_distance_contractivity.png` — distances de trace avant/après ;
- `results_holo_v5_1/v5_1_multiscale_persistence.png` — persistance multi-échelle ;
- `results_holo_v5_1/v5_1_audit_results.json` — données structurées de l'audit ;
- `run_v5_1.log` — sortie complète de l'exécution validée.
