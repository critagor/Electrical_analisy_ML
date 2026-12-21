El fitxer `data.py` s'encarrega de preparar i transformar les dades necessàries per als models de regressió. Primer, carrega les dades de consum elèctric, meteorològiques i socioeconòmiques prèviament processades pel company. Després, processa les dades cadastrals mitjançant una unió espacial (*Spatial Join*) per assignar cada edifici al seu codi postal i calcular característiques com la superfície total, el nombre d'habitatges i l'any mitjà de construcció. Posteriorment, integra totes les fonts en un únic dataset i aplica tècniques de *Feature Engineering*, generant variables temporals, consums històrics i mitjanes mòbils. Finalment, prepara les dades per predir el consum elèctric de les pròximes 96 hores, evitant utilitzar informació futura. Aquest fitxer prepara les dades que posteriorment utilitzaran els algoritmes de Machine Learning de `regression.py`.

Als diferents algoritmes que tenim a regression.py, tenim:
 - Random Forest: Crea multiples arbres de decisió que treballen de manera independent, introduint aleatorietat a traves de bootstrap i seleccio de variables
 - Gradient Boosting: Utilitza diferents arbres pero els construeix consecutivament, cada nou arbre intenta corretgir els errors del conjunt anterior
La principal diferencia es:
Random Forest utilitza la tècnica de bagging, entrenant múltiples arbres de decisió de manera independent amb mostres aleatòries de les dades i combinant les prediccions mitjançant una mitjana per reduir la variància. En canvi, Gradient Boosting entrena els arbres seqüencialment, de manera que cada nou arbre intenta corregir els errors acumulats pels anteriors.

Al fitxer `comparator.py` ens encarreguem de comparar els diferents models de regressió per determinar quin prediu millor el consum elèctric de Lleida. Primer, calculem el MAE i l’RMSE per saber quant s’equivoca cada model i penalitzar especialment els errors més grans. Després, dividim les dades cronològicament mitjançant *Time Series Cross Validation* per comprovar com funcionen els models en diferents períodes de temps i evitar que utilitzin informació futura durant l’entrenament. També sumem els consums reals i predits dels diferents codis postals, ja que ens interessa conèixer el consum total del municipi. A continuació, provem diferents configuracions dels hiperparàmetres per veure com afecten els resultats i seleccionem el model supervisat amb menor error mitjà de validació. Finalment, l’avaluem amb dades que encara no ha vist i guardem els resultats en fitxers CSV per poder analitzar-los i generar gràfics posteriorment.

Al fitxer `visualization.py` ens encarreguem de representar gràficament els resultats obtinguts al `comparator.py`. Primer, carreguem els fitxers CSV que contenen els resultats dels experiments i les prediccions. Després, generem diferents gràfics per comparar els errors de cada model, observar com es comporten durant les diferents particions temporals i comparar el consum real amb el consum predit durant les 96 hores. També analitzem com evoluciona l'error a mesura que augmenta l'horitzó de predicció. Finalment, guardem els gràfics en format PNG per facilitar la interpretació dels resultats i poder incorporar-los a l'informe i a la presentació oral.

## Integració amb el preprocessament compartit

La tasca 3 reutilitza els fitxers generats per `preparaci_i_neteja_de_dades.py`:

- `data/processed/consumption_clean.parquet`
- `data/processed/weather.parquet`
- `data/processed/socioeconomic.parquet`
- `data/processed/cadaster_agg.parquet`

Si algun d'aquests fitxers falta, `task3.py` (o `main.py`) executat el preprocessament automàticament. El cadastre agregat s'afegeix per codi postal sense repetir la unió espacial. L'objectiu de la tasca 3 és `consumption`, el consum horari mesurat; `consumption_filtered` és la sèrie amb anomalies marcades que fan servir les tasques 1 i 2. Les estadístiques mòbils del preprocessament s'exclouen dels predictors per evitar filtratge d'informació futura. Les dades socioeconòmiques s'uneixen per `year` numèric, sense inventar dates de publicació.

## Execució

Projecte complet:

```bash
python main.py --task all --final
```

Només la tasca 3:

```bash
python source/task3/task3.py --final
```

Les dades processades es reutilitzen si ja existeixen. Per mantenir el temps d'execució raonable, `comparator.py` fita a 100 els orígens emprats per entrenar cada model (`MAX_TRAIN_ORIGINS`). Cada origè conserva els 21 codis postals i les 96 hores, i les particions de validació i el test final s'avaluen completes. Els resultats es desan a `results/task3/` i les gràfiques a `plots/task3/`. També es pot executar `python main.py --task 3 --final` des de l'arrel del projecte.