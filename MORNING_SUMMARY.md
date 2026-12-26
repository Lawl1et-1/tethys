# Résumé du matin, 26 décembre 2026

## 1. Le nouveau modèle a-t-il gagné ?

**Non. L'objectif (10 % d'erreur en moins) est manqué.** Sur les données de travail, aucun des cinq nouveaux modèles n'a fait mieux que l'ancien. La règle écrite à l'avance a donc gardé l'ancien.

| Test | Ancien modèle | Comparé à | Écart (intervalle à 95 %) | Espèces |
| --- | --- | --- | --- | --- |
| Choix du modèle | 0,601 | meilleur nouveau modèle : 0,601 | 0,00 (−0,07 à +0,07) | 19 |
| Test final, une seule fois | 0,677 | moyenne du groupe : 0,882 | −0,20 (−0,35 à −0,05) | 9 |

- **Bonne nouvelle :** sur des bandes jamais utilisées, l'ancien modèle bat nettement la simple moyenne. L'arbre de l'évolution apporte une vraie information, surtout pour les sifflements.
- **Les nouvelles données semblent aider un peu :** l'erreur de l'ancien modèle passe de 0,625 à 0,601, mais ce gain n'est pas certain (−0,02, intervalle −0,07 à +0,02).
- Au test final, quatre des cinq nouveaux modèles ont une erreur un peu plus basse que l'ancien (0,61 à 0,66 contre 0,68). Aucun écart n'est certain : le plus grand est de −0,07 (intervalle −0,22 à +0,09). Je ne les utilise pas, car ce serait choisir après avoir vu les réponses.

## 2. Quel modèle est dans l'application ?

L'ancien modèle, avec les nouvelles données, pour 23 ancêtres de dauphins. Les ancêtres des baleines à fanons sont retirés, et l'application explique pourquoi. Le nouveau générateur de sons est en place : il est plus précis pour les sifflements. Pour les cris pulsés, l'écart n'est pas certain.

Pour revenir à la version 1 : écrire `version: 1` dans `configs/default.yaml`, puis relancer l'application.

## 3. Océan et vitesse

L'océan a été refait : eau bleu profond, surface qui bouge, rayons de lumière, baleine détaillée qui revient toujours, et un banc de petits poissons argentés qui s'ouvre quand elle passe. J'ai gardé la version calculée en direct. Le film Blender n'était pas plus réaliste, se répétait, et demandait environ une demi-journée de calcul.

Images : `docs/media/home.jpg`, `listen.jpg`, `validation.jpg`. Les deux essais sont dans `docs/media/ocean`.

| | Avant | Maintenant |
| --- | --- | --- |
| Créer un sifflement | 13,9 s | 1,4 s |
| Créer un cri pulsé | 13,9 s | 1,9 s |
| Accueil, fenêtre de 1009 × 768 | image floue (605 × 460) | nette, 60 images par seconde |
| Accueil, plein écran 1920 × 1080 | non mesuré | 60 images par seconde avec la carte NVIDIA, 36 à 60 avec la puce Intel |
| Pages de données | 30 images par seconde | 30 images par seconde |

Chrome utilise par défaut la puce Intel de cet ordinateur. Elle tient 55 à 60 images par seconde dans la petite fenêtre, mais pas toujours en plein écran.

L'océan s'arrête pendant la création d'un son et dans un onglet caché. La baleine revient après 10 à 17 secondes. Aucun poisson ne passe sur le texte ou le menu (948 images vérifiées).

## 4. Échecs, doutes, et ce qu'il me faut

**Échecs**
- L'objectif de 10 % est manqué. Le grand modèle bayésien est même un peu moins bon (0,648).
- Le détecteur trouve 66 % des sifflements marqués à la main. Le but était 80 %.

**Doutes**
- Seulement 9 espèces au test final, et les cris pulsés ne sont pas mieux prédits que par la moyenne (1,04 contre 1,17, écart non certain).
- L'ancien modèle ne bat pas clairement un calcul basé seulement sur l'enregistreur (−0,14, intervalle −0,30 à +0,01).
- Les bandes verrouillées ont servi. Un futur modèle aura besoin de nouveaux enregistrements.
- Personne n'a encore écouté les sons. Ils suivent les chiffres, mais sont-ils crédibles ?

**Ce qu'il me faut de toi**
1. Écoute trois ou quatre sons dans la page Listening et dis-moi s'ils te semblent crédibles.
2. Regarde l'accueil : l'eau, la baleine et les poissons te plaisent-ils ?
3. Dis-moi si tu veux publier le projet. Rien n'a été envoyé en ligne.

Pour lancer l'application : `python -m uvicorn backend.main:app --port 8017`, puis http://localhost:8017.
