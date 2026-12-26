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

Images et vidéo dans `docs/media` : `home.jpg`, `listen.jpg`, `validation.jpg`, `tour.webm`.

| | Avant | Maintenant |
| --- | --- | --- |
| Créer un sifflement | 13,9 s | 1,4 s |
| Créer un cri pulsé | 13,9 s | 1,9 s |
| Accueil | pas d'océan | 60 images par seconde |
| Pages de données | pas d'océan | 30 images par seconde |

L'océan s'arrête pendant la création d'un son. Il ne la ralentit pas : 1,34 s avec, 1,37 s sans.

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
2. Regarde l'accueil : la baleine te plaît-elle ?
3. Dis-moi si tu veux publier le projet. Rien n'a été envoyé en ligne.

Pour lancer l'application : `python -m uvicorn backend.main:app --port 8017`, puis http://localhost:8017.
