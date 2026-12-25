BIOFIELD MODEL

Mémoire non markovienne et géométrie de l’enfouissement informationnel spatio-temporel

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs
Statut : Note théorique formelle — axe de recherche prospectif
Version : Révision mathématique et protocole de falsification

---

1. Position du problème

Le BIOFIELD MODEL définit un volume informationnel effectif à partir d’une distribution normalisée de contributions informationnelles sur une partition spatiale.

Soit un domaine spatial discrétisé en (N) cellules de volumes strictement positifs (\Delta V_k). À chaque cellule est associé un poids (p_k(t)), soumis aux contraintes :

[
p_k(t)\geq 0,
\qquad
\sum_{k=1}^{N}p_k(t)=1.
]

Le volume informationnel effectif est défini par :

[
V_P(t)=
\left(
\sum_{k=1}^{N}
\frac{p_k(t)^2}{\Delta V_k}
\right)^{-1}.
]

On introduit également l’indice de concentration :

[
I(t)=V_P(t)^{-1}

\sum_{k=1}^{N}
\frac{p_k(t)^2}{\Delta V_k}.
]

Lorsque (p_k) est sans dimension et (\Delta V_k) est exprimé en unités de volume, (I(t)) possède la dimension (L^{-3}) et (V_P(t)) celle d’un volume.

L’objectif de cette note est d’étudier une extension temporelle de cette définition : l’évolution de (p_k(t)) pourrait dépendre non seulement de l’état instantané du système, mais aussi de son histoire dynamique.

Cette hypothèse est explorée au moyen du formalisme de Mori–Zwanzig, qui permet de représenter la mémoire produite par l’élimination de degrés de liberté non observés.

Il faut distinguer trois objets :

- les probabilités ou poids d’occupation associés à des cellules spatiales ;
- les contributions informationnelles calculées à partir de variables ou de capteurs ;
- les poids de Shapley, qui attribuent une contribution à des variables dans un modèle donné.

Ces objets ne sont pas identiques. Une conversion entre eux exige une règle explicite et, dans le cas d’une interprétation spatiale, une correspondance empirique entre les variables et les cellules.

2. Cadre mathématique : projection de Mori–Zwanzig

2.1 État global et générateur dynamique

Soit (X(t)) l’état microscopique ou mésoscopique du système. Il peut être décrit, selon le cadre retenu, par un état dans un espace des phases ou par un état quantique.

Dans une description classique, on peut écrire formellement :

[
\frac{\mathrm d X(t)}{\mathrm dt}

\mathcal L X(t),
]

où (\mathcal L) désigne le générateur de l’évolution, avec une interprétation adaptée à la représentation choisie.

Dans une description quantique, l’évolution de la matrice de densité peut être décrite par un générateur de Lindblad :

[
\frac{\mathrm d\rho(t)}{\mathrm dt}

\mathcal L[\rho(t)].
]

La forme de (\mathcal L) dépend donc du modèle physique adopté. La présente note ne suppose pas que le système étudié soit quantique : le formalisme de projection peut également être appliqué à une dynamique classique.

2.2 Définition des observables spatiales

Pour construire des poids probabilistes à partir d’un état quantique, on peut introduire des opérateurs (O_k) vérifiant :

[
O_k\succeq 0,
\qquad
\sum_{k=1}^{N}O_k=\mathbb I.
]

Ils constituent alors les éléments d’une mesure positive à valeurs opératorielles (POVM).

Les poids associés sont :

[
p_k(t)=\operatorname{Tr}\big(\rho(t)O_k\big).
]

Cette construction garantit :

[
p_k(t)\geq 0,
\qquad
\sum_{k=1}^{N}p_k(t)=1,
]

si (\rho(t)) est une matrice de densité valide.

Dans une description classique, une construction analogue peut être obtenue à partir d’observables (A_k(X)), sous réserve qu’elles soient non négatives et que leur somme soit égale à l’unité :

[
p_k(t)=\mathbb E[A_k(X(t))].
]

Ces définitions donnent une interprétation probabiliste aux (p_k). Elles ne démontrent pas que les contributions de Shapley calculées dans les modules BIOFIELD sont directement des probabilités spatiales.

2.3 Projection et variables résolues

On définit le vecteur des variables résolues :

[
\mathbf p(t)=
\begin{pmatrix}
p_1(t)\
\vdots\
p_N(t)
\end{pmatrix}.
]

Un projecteur (\mathcal P) sélectionne l’information représentée par les variables résolues. Son complément est :

[
\mathcal Q=\mathbb I-\mathcal P.
]

La décomposition distingue ainsi :

- la composante représentée par les observables retenues ;
- la composante non résolue, éliminée lors de la réduction du modèle.

Le formalisme de Mori–Zwanzig permet de réécrire la dynamique projetée sous une forme comportant un terme instantané, un terme de mémoire et un terme fluctuant.

Dans une représentation linéaire réduite, une forme générale est :

[
\frac{\mathrm d\mathbf p(t)}{\mathrm dt}

\boldsymbol\Omega\mathbf p(t)
+
\int_0^t
\mathbf K(t-\tau)\mathbf p(\tau),
\mathrm d\tau
+
\mathbf f(t).
]

Le signe du terme mémoire peut être inversé en redéfinissant le noyau. Dans la suite, on adopte la convention :

[
\boxed{
\frac{\mathrm d p_k(t)}{\mathrm dt}

\sum_{j=1}^{N}\Omega_{kj}p_j(t)

\int_0^t
\sum_{j=1}^{N}
\mathcal K_{kj}(t-\tau)p_j(\tau),
\mathrm d\tau
+
f_k(t)
}
]

Cette équation doit être comprise comme une forme réduite de travail. Pour la dériver exactement d’un système donné, il faut spécifier le générateur, le projecteur et la condition initiale de la composante non résolue. Le terme fluctuant ne peut pas être supprimé dans tous les cas par simple définition.

L’approximation moyenne :

[
\langle f_k(t)\rangle=0
]

est admissible lorsque les conditions de moyenne et de projection retenues la justifient. Elle ne signifie pas nécessairement que la fluctuation est nulle pour chaque trajectoire.

2.4 Dimensions des opérateurs

Dans l’équation précédente :

[
[\Omega_{kj}]=T^{-1},
\qquad
[\mathcal K_{kj}]=T^{-2}.
]

En effet, le terme intégral contient une intégration temporelle et doit avoir la dimension d’une dérivée de (p_k), soit (T^{-1}).

Cette convention dimensionnelle sera conservée dans les noyaux proposés ci-dessous.

3. Conservation et positivité

3.1 Conservation de la somme

On impose :

[
\sum_{k=1}^{N}p_k(t)=1.
]

En sommant l’équation dynamique sur (k), la conservation est assurée si :

[
\sum_{k=1}^{N}\Omega_{kj}=0
\qquad
\forall j
]

et :

[
\sum_{k=1}^{N}\mathcal K_{kj}(s)=0
\qquad
\forall j,\ s\geq 0.
]

Il faut également imposer :

[
\sum_{k=1}^{N}f_k(t)=0
]

ou, dans une formulation moyenne, la condition correspondante sur la moyenne du terme fluctuant.

Ces conditions sont des contraintes de conservation sur les colonnes des matrices, dans la convention où les poids sont des vecteurs colonnes.

Elles ne suffisent toutefois pas à garantir la positivité de toutes les composantes de (\mathbf p(t)).

3.2 Positivité

La condition physique ou probabiliste recherchée est :

[
p_k(t)\geq 0
\qquad
\forall k,\ t.
]

Une dynamique peut conserver la somme des composantes tout en produisant des valeurs négatives. Il faut donc vérifier séparément la positivité.

Dans un modèle markovien classique, un générateur de transition peut assurer la positivité lorsque ses coefficients hors diagonale sont non négatifs et que ses colonnes somment à zéro, selon la convention utilisée.

Pour une équation à mémoire, les conditions garantissant la positivité sont plus délicates. Elles dépendent de la structure du noyau et de la représentation dynamique complète.

La positivité sera donc traitée comme une propriété à démontrer ou à vérifier numériquement, et non comme une conséquence automatique de la conservation.

4. Dynamique temporelle du volume informationnel

On rappelle :

[
I(t)=
\sum_{k=1}^{N}
\frac{p_k(t)^2}{\Delta V_k}.
]

Sa dérivée est :

[
\frac{\mathrm d I(t)}{\mathrm dt}

2\sum_{k=1}^{N}
\frac{p_k(t)}{\Delta V_k}
\frac{\mathrm dp_k(t)}{\mathrm dt}.
]

Puisque :

[
V_P(t)=\frac{1}{I(t)},
]

on obtient :

[
\frac{\mathrm dV_P(t)}{\mathrm dt}

-V_P(t)^2
\frac{\mathrm dI(t)}{\mathrm dt}.
]

En injectant la dynamique réduite :

[
\boxed{
\begin{aligned}
\frac{\mathrm dV_P(t)}{\mathrm dt}
={}&-2V_P(t)^2
\sum_{k=1}^{N}
\frac{p_k(t)}{\Delta V_k}
\
&\times
\left[
\sum_{j=1}^{N}\Omega_{kj}p_j(t)

\int_0^t
\sum_{j=1}^{N}
\mathcal K_{kj}(t-\tau)p_j(\tau),
\mathrm d\tau
+
f_k(t)
\right].
\end{aligned}
}
]

Cette expression fournit une relation directe entre la dynamique des poids et la variation du volume informationnel effectif.

4.1 Interprétation du signe

- Si (\mathrm dV_P/\mathrm dt>0), le volume effectif augmente.
- Si (\mathrm dV_P/\mathrm dt<0), le volume effectif diminue.
- Si (\mathrm dV_P/\mathrm dt=0), le volume effectif est instantanément stationnaire.

Une augmentation de (V_P) correspond à une distribution plus étendue au regard de la partition et des volumes cellulaires considérés. Une diminution correspond à une concentration plus forte.

Le terme mémoire peut contribuer à une expansion ou à une contraction selon son signe et son couplage avec l’état passé. Il peut donc produire des inversions locales de la dérivée temporelle.

Il ne faut cependant pas conclure que toute mémoire entraîne une focalisation ou un rebond. Ces comportements doivent apparaître dans les simulations ou dans les données.

4.2 Cas de la distribution uniforme

Pour des cellules de même volume (\Delta V), la distribution uniforme est :

[
p_k=\frac{1}{N}.
]

On obtient alors :

[
V_P

\left(
N\frac{1}{N^2\Delta V}
\right)^{-1}

N\Delta V.
]

Le volume effectif atteint donc le volume total de la partition.

Cette propriété fournit une référence numérique utile pour les tests de diffusion et de relaxation.

5. Noyaux de mémoire proposés

Les noyaux ci-dessous sont des ansatz phénoménologiques destinés à construire des simulations contrôlées. Ils ne sont pas présentés comme des noyaux déjà mesurés dans un système biologique.

5.1 Noyau exponentiel

On définit :

[
\boxed{
\mathcal K_{kj}(s)

\frac{\Gamma_{kj}}{\tau_c}
\exp\left(-\frac{s}{\tau_c}\right),
\qquad s\geq 0.
}
]

Les dimensions sont :

[
[\tau_c]=T,
\qquad
[\Gamma_{kj}]=T^{-1},
\qquad
[\mathcal K_{kj}]=T^{-2}.
]

Le paramètre (\tau_c) définit l’échelle temporelle de décroissance du noyau.

La matrice (\boldsymbol\Gamma) doit satisfaire :

[
\sum_{k=1}^{N}\Gamma_{kj}=0
\qquad
\forall j
]

si l’on souhaite satisfaire la contrainte de conservation associée au noyau.

Lorsque (\tau_c) devient très petit, le noyau se concentre autour de (s=0). Sa limite markovienne doit être traitée avec la convention de normalisation de la distribution de Dirac sur un domaine temporel semi-infini. Le coefficient effectif obtenu dépend de cette convention.

Cette limite ne garantit pas, à elle seule, une relaxation monotone : celle-ci dépend aussi du générateur instantané et de la structure complète de l’équation.

5.2 Noyau oscillatoire régularisé

Un second modèle peut être défini par :

[
\boxed{
\mathcal K_{kj}(s)

M_{kj}
\cos(\omega_0s)
\exp\left(
-\frac{s^2}{2\sigma_t^2}
\right).
}
]

Les dimensions sont :

[
[M_{kj}]=T^{-2},
\qquad
[\omega_0]=T^{-1},
\qquad
[\sigma_t]=T.
]

Le paramètre (\omega_0) définit une pulsation caractéristique et (\sigma_t) l’échelle temporelle de décroissance de l’enveloppe.

Pour respecter la conservation :

[
\sum_{k=1}^{N}M_{kj}=0
\qquad
\forall j.
]

Ce noyau permet de tester si une mémoire oscillatoire produit des variations temporelles du volume effectif différentes de celles obtenues avec un noyau exponentiel.

L’association de ce noyau à des outils temps-fréquence constitue une piste de modélisation. Elle ne signifie pas que le noyau est dérivé directement d’une distribution de Gabor ou de Wigner–Ville.

6. Ancrage théorique : Pribram, Bohm et géométrie de l’information

6.1 Pribram et les représentations temps-fréquence

Les travaux de Karl Pribram sur les modèles holonomiques du traitement de l’information ont mobilisé des analogies et des outils liés aux représentations distribuées et aux transformations de Fourier.

Les fonctions de Gabor permettent de représenter un signal dans un espace temps-fréquence. Elles mettent en jeu une localisation conjointe dans le temps et la fréquence, avec un compromis d’incertitude.

La distribution de Wigner–Ville fournit une représentation temps-fréquence, mais elle peut présenter des termes d’interférence et prendre des valeurs négatives. Elle ne peut donc pas être assimilée directement à une distribution de probabilité.

Dans BIOFIELD MODEL, ces outils pourraient servir à construire des caractéristiques spatio-temporelles à partir des signaux, puis à définir des poids (p_k(t)) à l’aide d’une procédure de normalisation explicitement documentée.

Le lien avec le modèle reste donc méthodologique : les représentations temps-fréquence pourraient contribuer à la construction des variables résolues, mais elles ne déterminent pas à elles seules la dynamique de Mori–Zwanzig.

6.2 Bohm et l’analogie informationnelle

Dans la mécanique bohmienne, le potentiel quantique s’écrit :

[
Q(\mathbf x,t)

-\frac{\hbar^2}{2m}
\frac{\nabla^2\sqrt{P(\mathbf x,t)}}
{\sqrt{P(\mathbf x,t)}}.
]

Cette expression dépend de la courbure spatiale de l’amplitude (\sqrt P).

Elle peut être réécrite en fonction de (\ln P) :

[
\frac{\nabla^2\sqrt P}{\sqrt P}

\frac{1}{2}\nabla^2\ln P
+
\frac{1}{4}
\left|\nabla\ln P\right|^2.
]

Le potentiel de Bohm fait ainsi intervenir des gradients et des dérivées spatiales de la densité.

L’information de Fisher associée à une densité (P) fait notamment intervenir :

[
\mathcal I_F[P]

\int
P(\mathbf x)
\left|\nabla\ln P(\mathbf x)\right|^2
,\mathrm d\mathbf x.
]

Ces expressions présentent une parenté mathématique autour des gradients de densité. Elles ne sont cependant pas identiques : le potentiel de Bohm est une quantité locale, tandis que l’information de Fisher écrite ci-dessus est une fonctionnelle intégrée.

Dans BIOFIELD MODEL, cette parenté peut motiver l’étude de termes de régularisation spatiale construits à partir des gradients de densité informationnelle. Elle ne justifie pas l’introduction directe du potentiel quantique comme force physique dans le modèle, en l’absence d’un cadre quantique approprié.

6.3 Mori–Zwanzig comme cadre de réduction dynamique

Mori–Zwanzig constitue ici le lien mathématique le plus directement exploitable.

Il fournit une manière de représenter l’influence des degrés de liberté non résolus sur les variables retenues. Le noyau de mémoire encode cette influence dans une équation réduite.

L’hypothèse BIOFIELD à tester est donc la suivante :

«Une distribution spatiale de contributions informationnelles peut présenter une dynamique effective dont l’évolution dépend de l’histoire du système, et cette dépendance peut être étudiée au moyen d’un noyau de mémoire dans une équation réduite pour les poids (p_k(t)).»

Cette hypothèse ne présuppose ni une propagation physique de l’information au-delà d’une frontière instrumentale, ni une interprétation quantique du percepton.

7. Protocole de simulation et de falsification

7.1 Modèle spatial initial

Construire une partition unidimensionnelle ou bidimensionnelle comprenant (N) cellules.

Pour le premier test, choisir des cellules de volume identique :

[
\Delta V_k=\Delta V.
]

Définir une distribution initiale localisée :

[
p_k(0)=
\begin{cases}
1,&k=k_0,\
0,&k\neq k_0.
\end{cases}
]

Cette condition initiale permet de mesurer l’évolution d’une distribution initialement concentrée.

7.2 Trois modèles à comparer

Implémenter trois dynamiques :

1. Modèle markovien de référence : dynamique locale sans terme mémoire.
2. Modèle à mémoire exponentielle : noyau défini par (\boldsymbol\Gamma) et (\tau_c).
3. Modèle à mémoire oscillatoire : noyau défini par (\mathbf M), (\omega_0) et (\sigma_t).

Les trois modèles doivent utiliser la même partition, le même état initial et les mêmes conditions numériques.

7.3 Construction d’un générateur conservatif

Pour le modèle markovien, construire un générateur de transition spatial dont les coefficients hors diagonale sont non négatifs et dont les colonnes somment à zéro.

Cette structure permet de tester une dynamique de diffusion conservative et positive dans le cas markovien.

Les matrices des noyaux doivent être construites de manière à satisfaire les contraintes de somme de colonnes. Leur positivité dynamique doit néanmoins être évaluée séparément.

7.4 Intégration numérique

Pour les noyaux à mémoire, calculer le terme intégral par quadrature temporelle :

[
\int_0^t
\mathcal K(t-\tau)\mathbf p(\tau),
\mathrm d\tau.
]

Une première implémentation peut utiliser une quadrature trapézoïdale et un historique tampon contenant les états précédents.

Pour le noyau exponentiel, une formulation auxiliaire peut également être étudiée afin de réduire le coût de calcul de la convolution.

L’intégrateur temporel doit être testé pour plusieurs pas (\Delta t). Une méthode RK4 appliquée à une équation avec mémoire nécessite une approximation cohérente du terme intégral à chacun des sous-pas ; une simple application de RK4 à la partie instantanée ne suffit pas.

7.5 Mesures à enregistrer

À chaque pas de temps, enregistrer :

[
S(t)=\sum_{k=1}^{N}p_k(t),
]

[
p_{\min}(t)=\min_k p_k(t),
]

[
I(t)=\sum_{k=1}^{N}\frac{p_k(t)^2}{\Delta V_k},
]

[
V_P(t)=\frac{1}{I(t)}.
]

Mesurer également :

- l’erreur de conservation (|S(t)-1|) ;
- la valeur minimale des poids ;
- la variation temporelle de (V_P(t)) ;
- la sensibilité aux paramètres du noyau ;
- la convergence lorsque le pas temporel diminue.

7.6 Critères de falsification

L’hypothèse d’une dynamique à mémoire utile au modèle sera mise en difficulté si les simulations montrent que :

1. les effets du noyau disparaissent dans toutes les plages de paramètres pertinentes ;
2. les différences entre les modèles markovien et non markovien diminuent systématiquement vers zéro lors de la convergence numérique ;
3. les variations de (V_P(t)) attribuées à la mémoire sont entièrement expliquées par les conditions initiales ou les paramètres du générateur instantané ;
4. les noyaux testés ne permettent pas de préserver simultanément la conservation et la positivité dans le domaine de paramètres étudié ;
5. les effets simulés ne sont pas robustes aux changements raisonnables de résolution spatiale et temporelle.

À l’inverse, une différence stable entre les modèles, reproductible sous raffinement numérique et compatible avec les contraintes de conservation et de positivité, constituerait un résultat numérique favorable à l’intérêt de la formulation non markovienne.

Elle ne démontrerait pas encore l’existence d’une mémoire biologique : cette étape nécessiterait des données empiriques et une comparaison avec des modèles concurrents.

8. Portée et limites

Cette note établit un cadre mathématique prospectif pour étudier l’évolution temporelle du volume informationnel effectif.

Les éléments suivants sont définis mathématiquement :

- le volume effectif (V_P(t)) ;
- l’indice de concentration (I(t)) ;
- la dérivée temporelle de (V_P(t)) ;
- les contraintes de conservation sur les matrices de la dynamique réduite ;
- deux familles de noyaux de mémoire dimensionnellement cohérentes.

Les éléments suivants restent à construire ou à vérifier :

- la dérivation d’un projecteur concret à partir d’un système BIOFIELD identifié ;
- la correspondance empirique entre observables, contributions informationnelles et cellules spatiales ;
- les conditions garantissant la positivité de la dynamique à mémoire ;
- la calibration des noyaux à partir de données ;
- la comparaison expérimentale entre modèles markoviens et non markoviens.

Aucune conclusion physiologique ou phénoménologique ne découle directement de la seule formulation mathématique. Le volume (V_P(t)) reste une mesure géométrique de concentration des poids définis dans le modèle. Son interprétation comme volume perceptif ou unité de conscience volumique constitue une hypothèse distincte, qui demande une validation spécifique.

9. Conclusion

L’introduction du formalisme de Mori–Zwanzig ouvre une voie pour étudier la dépendance temporelle des distributions informationnelles du BIOFIELD MODEL.

Le point central est la construction d’une dynamique réduite dans laquelle les poids (p_k(t)) sont reliés à des observables définies, tandis que le noyau de mémoire représente l’influence des degrés de liberté non résolus.

Cette construction permet de dériver l’évolution de (V_P(t)) et de tester si la mémoire produit des régimes d’expansion, de contraction ou de réorganisation temporelle du volume informationnel effectif.

La prochaine étape consiste à implémenter les trois modèles comparatifs, à vérifier les contraintes numériques et à déterminer si les effets non markoviens résistent aux tests de convergence et de falsification.

Xioranne Lessard
Axiomes Base Labs
