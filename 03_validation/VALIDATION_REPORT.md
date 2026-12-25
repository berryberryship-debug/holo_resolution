# QΨ bridge — rapport de validation

Date d'exécution : 2026-12-16 (UTC de l'environnement d'exécution).

## Modifications

- `qpsi_bridge.py` : correction du calcul de la métrique de Fubini–Study. Les générateurs à droite agissent maintenant sur l'état initial `psi0`; les tangentes sont transportées par `U(q)`. Ajout de la formulation équivalente par générateurs à gauche.
- Ajout des modes de normalisation `raw`, `global` et `individual`. Les générateurs nuls sont conservés comme zéros et signalés par `generator_diagnostics`.
- Ajout de validations de dimension, valeurs finies, hermiticité, coordonnées et dérive de norme; contrôle du résidu d'unitarité.
- Ajout d'un audit numérique de fermeture de l'algèbre de Lie, sans présumer que les six opérateurs sont fermés.
- `tests/test_qpsi_bridge.py` : ajout des tests de différences finies de `U` et de l'état, conjugaison gauche/droite et équivalence des métriques.
- `qpsi_audit.py` : conservé sans modification; vérifié par compilation et par un test d'intégration Monte-Carlo court.

## Résultats exécutés

- Suite `unittest` : **20 tests réussis, 0 échec**.
- Compilation Python (`py_compile`) : réussie pour les trois modules.
- Test de fumée de `audit_point` : réussi.
- Test de fumée de `integrate_geometric_volume` : réussi sur 32 échantillons synthétiques; ce résultat ne constitue pas une estimation scientifique convergée.
- Diagnostic de fermeture : calculé numériquement et conservé dans `validation_smoke.json`; aucune fermeture n'est présumée.

## Portée et limites

Les validations utilisent des matrices symétriques synthétiques de dimension 8. Elles vérifient les identités algébriques et le comportement numérique du code; elles ne valident pas encore les matrices R, G, H issues de V7.4, ni une interprétation physiologique ou énergétique du volume. Aucun facteur de conversion vers les joules ou les watts n'est inféré.

Le script maître `holo_resolution_v7.py` et ses résultats ne sont ni importés, ni exécutés, ni modifiés par cette opération.
