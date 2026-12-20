# Informe per a mi: què hem fet i per què

Document de treball per entendre el fil conductor de la pràctica. No és la memòria que s'entrega (`Informe exhaustiu de la Tasca 1.pdf` i `Informe exhaustiu de la Tasca 2.pdf`); aquí explico les decisions amb paraules normals, inclosos els errors que hem anat corregint.

---

## Resum petit: propòsit general i solucions generals

**Propòsit general.** Tenim consum elèctric horàric de 21 codis postals de Lleida. Primer volem **descobrir** quines formes de corba diària existeixen (Tasca 1) i després volem **predir, per a l'endemà, la probabilitat** de cada forma en cada barri (Tasca 2). El resultat no és només una etiqueta: és una probabilitat calibrada que permet a un operador de xarxa decidir amb quin marge de seguretat treballa.

**Solucions generals, en cinc línies:**

1. **Entorn:** tot s'executa dins de WSL amb el `.venv` (Python 3.14), mai amb el Python de Windows. PyCharm també apunta a aquest intèrpret.
2. **Tasca 1:** netegem 594.571 registres, agrupem els dies en 3 clústers amb K-means i els visualitzem amb PCA. Sortida: `clustering_results.parquet`.
3. **Tasca 2, dades:** construïm 21.891 files amb 43 features, sense mirar mai el futur, amb partició cronològica d'un any complet de test.
4. **Tasca 2, model:** comparem 4 models contra 3 baselines amb validació per dates senceres; guanya HistGradientBoosting amb Log-Loss 0,2440 i 90,46% d'encert.
5. **Tasca 2, explicació:** separem l'execució en `models`, `compare`, `analyze` i `interpret` per no repetir entrenaments, i diagnosticarem què, quan i on fallen les prediccions.

---

## 1. Per què WSL i no el Python de Windows

El primer problema no era d'IA, sinó d'entorn. El projecte fallava perquè s'estava executant amb el Python del sistema. En mirar `.venv/pyvenv.cfg` es va veure que el venv és **de Linux** (`/usr/bin/python3.14`), amb `bin/` i `lib/`, i sense `Scripts/python.exe` de Windows.

**Decisió:** no recrear l'entorn per a Windows, perquè això canviaria les versions i els resultats. En canvi:

- Verificar el venv amb `.venv/bin/python -m pip --version` i `pip check` (sense conflictes).
- Comprovar que polars, pandas, scikit-learn, matplotlib, geopandas, etc. s'hi importaven bé.
- Escriure `requirements_wsl.txt` amb el `pip freeze` real, perquè el `requirements.txt` original fixa `contourpy==1.3.0`, que no funciona amb Python 3.14.
- Ajustar `.idea/misc.xml` i `.idea/Practica2.iml` perquè PyCharm obri amb `WSL (Ubuntu): Practica2 .venv`.

**Lliçó:** si canvies d'intèrpret, canvies de llibreries i de resultats. Per això totes les comandes són `.venv/bin/python` des de WSL.

---

## 2. Tasca 1: primer entendre què hi ha, després predir

No podem predir el tipus de corba si primer no definim quins tipus existeixen. Per això la Tasca 1 ve abans.

**Neteja.** El fitxer `preparaci_i_neteja_de_dades.py` parteix de **594.571 registres**. Fa la unió espacial del cadastre amb els límits postals, converteix el fus horari a `Europe/Madrid`, detecta anomalies amb mitjanes i desviacions mòbils de 48 h i 168 h, i marca com a `NaN` els valors fora de `(-2, 4)` o per sota del 70% del quantil 10. Resultat: **4.665 outliers (0,78%)** eliminats i **21 codis postals**.

**Un error petit que bloquejava tot:** l'script de clustering importava `from data_prep import ...`, però el fitxer es diu `preparaci_i_neteja_de_dades.py`. Corregit a `from preparaci_i_neteja_de_dades import ...`. Sense això res arrencava.

**Per què una mostra per a la graella i no per al model final.** La primera execució es va quedar penjada: amb 22.114 dies, el clustering jeràrquic reconstrueix una matriu de distàncies a cada ajust i la graella tenia més de 150 models. Hem posat `EXPERIMENT_SAMPLE_SIZE = 2500` **només per comparar configuracions**; el model final, el PCA i la interpretació fan servir els **22.114 dies** sencers. És un compromís: la comparativa és ràpida, el resultat final no perd informació.

**Per què K-means, MinMax i k=3.** La graella provava 3 representacions, 3 escalats, 4 algorismes i k de 2 a 8, amb Silhouette, Davies-Bouldin, Calinski-Harabasz i mida del clúster més petit. La combinació guanyadora va ser `KMeans + MinMax + k=3` (Silhouette 0,3486; Davies-Bouldin 1,0785; Calinski-Harabasz 1130,26; clúster mínim 6,12%). El PCA conserva el **72,72%** de la variància amb dues components, i serveix per veure els grups: **1.389 / 12.182 / 8.543 dies**.

**Com es connecta amb la Tasca 2:** aquests tres números (0, 1 i 2) són l'objectiu que predirem. El fitxer `clustering_results.parquet` és l'entrada directa de `classification.py`.

---

## 3. Tasca 2, pas 1: muntar el dataset sense «fugar-nos» del futur

Aquí hi havia el perill més gran: el *data leakage*. Si un dia apareix a train i a test, el model ja coneix la resposta i les mètriques enganyen.

- **Dataset final:** 21.891 files × 46 columnes, una per `(postalcode, date)`. Treiem `date`, `cluster` (objectiu) i `year` de les features → **43 variables** en 4 blocs: clima, calendari, historial/lags i estructura territorial.
- **Per què excloure `year`:** el train és 2021–2023 i el test 2024. Si `year` és una feature, el model aprèn «si és 2024, passa això», que és un tall artificial sense generalització.
- **Per què `gap_days` i `gap_days_lag7`:** `shift(7)` assumeix que el dia anterior existeix. Però hi ha **885 salts superiors a un dia** i en un buit d'un mes el lag setmanal mirava mesos enrere sense avisar. Afegim `gap_days` i `gap_days_lag7`, que detecten **4.615 files** afectades. Aquest és el detall que després explica l'error d'agost i del codi 25197.
- **Per què imputar dins del Pipeline:** hi havia **41 files de test (0,6%)** amb les 9 variables meteorològiques a nul. Si imputem amb la mediana de tot el dataset, estem fent servir informació del test. La imputació es calcula només amb train, dins del Pipeline.
- **Per què `cluster_lag_1` i `cluster_lag_7` com a text:** són etiquetes nominals (0, 1, 2), no quantitats. Si entren com a enters, el model pot interpretar que 2 és «més gran» que 0. Seguint l'opció B de l'enunciat, `month` i `weekday` també entren a l'OneHotEncoder amb `postalcode`.
- **Partició:** train 15.467 files (2021-07-09 → 2023-09-17), test 6.424 (2023-09-18 → 2024-09-17). Cap data compartida i el test cobreix un any complet amb les quatre estacions.

---

## 4. Tasca 2, pas 2: validar per dates, no a l'atzar

Un `TimeSeriesSplit` estàndard barreja files d'un mateix dia, i els 21 codis postals d'aquell dia acaben uns a train i uns a validació. Com que tots comparteixen el clima i el calendari del dia, això és leakage disfressat.

**Solució:** `DateBlockTimeSeriesSplit`, que talla per **dates senceres**: un dia sencer o entrena o valida. A més, comprovem que els 5 folds tenen les 3 classes presents, perquè si un fold només té la classe 1 el Log-Loss no és comparable.

**Per què `GridSearchCV(scoring="neg_log_loss")`:** ens interessen les probabilitats, no només encertar l'etiqueta. Un model pot tenir bona accuracy i dir «99% segur» en un dia que és incorrecte; això és molt dolent per a Log-Loss. Per això tampoc activem `class_weight="balanced"`: re equilibrar classes canvia les probabilitats i trenca el calibratge.

Resultat: 4 models, guanyador **HistGradientBoosting** (Log-Loss 0,2440, Brier 0,1383, ROC-AUC 0,9774, F1-macro 0,9012, Accuracy 90,46%).

---

## 5. Tasca 2, pas 3: baselines per saber si el model aporta alguna cosa

Un 90% d'encert sona bé, però cal preguntar: **ho podria fer algú més simple?** Per això hem calculat tres baselines, tots estimats **només amb train**:

| Baseline | Què fa | Resultat |
|---|---|---|
| Majoritari | Prediu sempre la classe més freqüent | 51,90% |
| Estacionalitat | Feia servir el mes | 52,05% |
| Persistència | Copiava el clúster del dia anterior | 82,29% (Log-Loss 0,5195) |

**Per què la persistència amb matriu de transició i no amb 0/1.** Si diem «C2 amb probabilitat 1,000» i aquell dia es trenca, el Log-Loss és infinit. Hemisphere estimat `P(C_t | C_{t-1})` amb els dies de train, sense zeros (el mínim és 33), així que la comparació és justa i no cal suavitzat de Laplace.

**Lectura:** el mes no aporta gairebé res sobre el prior (52,05% vs 51,90%) i la persistència ja fa un salt gran perquè `cluster_lag_1` arrossega la identitat del barri. HistGradientBoosting afegeix **+8,17 punts** i baixa el Log-Loss **un 53%** respecte a la persistència: això és l'aportació real.

**Un detall que ens va fer pensar:** DecisionTree guanya LogisticRegression en accuracy (89,40% vs 88,96%) però perd en Log-Loss (0,3599 vs 0,3046). Per què? Perquè les fulles diuen «segur al 99%» massa sovint. Quan encerten, molt bé; quan fallen, paguen moltíssim. Els ensembles (RandomForest, HistGB) suavitzen això.

---

## 6. Tasca 2, pas 4: `analyze` per respondre quan i on fallen

Aquest subcomandament **no entrena res**: llegeix `task2_dataset.parquet` i `test_probabilities.parquet`. Això ens permet provar idees sense esperar la graella.

**Evolució mensual.** El model guanya la persistència tots els mesos. Abril és el millor (0,146) i juny (0,383) i agost (0,336) els pitjors. En detectar un problema, hem afegit `expected_rows`, `coverage` i `is_partial` al CSV: **juliol 2024 té només 16 registres (2% de cobertura)** per un buit real de captura, i setembre només 1 fila. Marcar-ho evita llegir aquells valors com a fallada del model. Aquest és un exemple de com una mètrica pot enganyar si no mires les dades.

**Per codi postal.** El pitjor és **25197** (0,5817) amb un 57,2% de talls llargs: li falten dades. El segon és **25192** (0,5592) amb un 39% de transicions: barreja perfils diferents, té dades però és difícil. Per al gràfic de probabilitats hem triat la **mateixa finestra de 30 dies** per al pitjor i el millor codi (2023-12-17 → 2024-01-16) perquè la comparació sigui justa.

**El diagnòstic dels errors 2 → 1 i la trampa que vam evitar.** Hi ha 273 errors d'aquest tipus. Al principi havíem escrit «el 100% tenia P(C1) ≥ P(C2)». És una **tautologia**: si l'error és 2→1, la classe predita és la 1, per definició P(C1) és la màxima. No demostra res. El que demostra incertesa és mirar **quant val la probabilitat guanyadora**:

- P(C2) cau de **0,9069** (dies C2 encertats) a **0,2897** (errors).
- P(C1) en aquells errors és només **0,6985** de mitjana, i el **74,7%** està per sota de 0,80.

Frase correcta per a la memòria: *són errors d'incertesa, no d'excés de confiança*.

Desembre concentra 46 d'aquests errors. Hem estat cauts: és **compatible** amb l'absència d'un calendari de festius (dies laborables que es comporten com a cap de setmana), però no ho podem demostrar perquè no tenim aquesta variable. Agost, en canvi, sí que té una causa documentada: l'arrossegament del buit de juliol.

---

## 7. Tasca 2, pas 5: `interpret` per saber què mana i si les probabilitats són de fiar

**Refit net.** Carreguem els millors hiperparàmetres de `model_selection.csv` (`clf__learning_rate=0.05`, `clf__max_iter=100`, `clf__max_leaf_nodes=15`) i entrenem el pipeline directament. El Log-Loss torna a sortir **0,243964**: això confirma que el que analitzem és exactament el model guanyador.

**Calibratge.** Un model pot ordenar bé les classes i, tanmateix, dir probabilitats equivocades. Mirem el diagrama de fiabilitat (OvR, 10 bins quantílics) i l'ECE. Dos detalls tècnics importants:

- Els bins quantílics no tenen tots la mateixa mida perquè la classe 0 (6,7%) té molts empats propers a zero. Per això l'ECE pondera cada bin amb la seva fracció real de mostres (`n_b/N`), no amb una mitjana simple.
- No calibrem sobre el test. Provem `CalibratedClassifierCV` amb `cv=splits` de dates (i `ensemble=True`) i un holdout temporal amb `FrozenEstimator`. En scikit-learn 1.10 ja no existeix `cv="prefit"`: amb `FrozenEstimator` cal passar un splitter sobre les dades de calibratge.

Resultat: ECE base **0,0140** (~1,4 punts percentuals). Sigmoid sobre el model reduït sí que millora el seu propi base (0,2537 vs 0,2603; ECE 0,0110), però perdre 6 mesos d'entrenament costa més del que guanya; isotonic sobreajusta (0,3443) i les variants `cv_*` empitjoren perquè mitjanes models entrenats amb menys històric. **Ens quedem amb el model base**, i això és un resultat positiu, no una renúncia.

**Importància per permutació.** Permutem sobre el **Pipeline sencer** perquè scikit trenca la columna original abans de l'OneHotEncoder; així `postalcode` o `month` surten com a variables úniques i interpretables. Com que hi ha variables bessones (`month` vs sin/cos, `airtemperature` vs `temp_min`/`temp_max`), permutar-ne una sola dilueix la seva importància. Per això fem també permutació **per blocs**, amb la mateixa permutació de files dins de cada bloc (per no trencar relacions com `temp_min ≤ airtemperature ≤ temp_max` o `sin² + cos² = 1`), `random_state=42` i un `assert` que comprova que els 4 blocs cobreixen exactament les 43 columnes. Amb `neg_log_loss`, la importància és positiva i significa **augment de Log-Loss** en trencar la variable.

| Bloc | ΔLog-Loss | Lectura |
|---|---:|---|
| Estructura / Codi postal | **0,9323** | El barri ho determina gairebé tot |
| Calendari | 0,2095 | Liderat per `is_weekend` |
| Historial / Lags | 0,1419 | El dia anterior importa |
| Clima | 0,0616 | Senyal repartit amb el calendari |

Individualment destaquen `households` (0,2742) i `percentagepopulationover65` (0,1484). **No són causes:** en un arbre, un tall sobre una variable contínua separa diversos codis postals de cop, mentre que l'OneHotEncoder de `postalcode` n'aïlla un per node. Són proxies del territori. Això també explica per què el baseline de mes fracassa: el patró depèn més del barri (25001–25008 són gairebé sempre clúster 1) que de l'estació. Dins del clima, `temp_max` (0,0202) gairebé triplica `airtemperature` (0,0075): incorporar extremes tèrmics tenia sentit.

---

## 8. Taula de trampes que hem anat resolent

| Què passava | Per què passava | Com ho hem resolt |
|---|---|---|
| El projecte no arrencava | S'usava el Python de Windows | Tot amb `.venv/bin/python` des de WSL |
| `pip install -r requirements.txt` fallava | `contourpy==1.3.0` incompatible amb Python 3.14 | `requirements_wsl.txt` amb versions reals |
| `ModuleNotFoundError: data_prep` | Nom de fitxer equivocat | Import des de `preparaci_i_neteja_de_dades` |
| El clustering no acabava | Matriu de distàncies completa × >150 ajustos | Mostra de 2.500 només per a la graella |
| Mètriques massa bones | `train_test_split` aleatori barrejava dates | Partició cronològica + `DateBlockTimeSeriesSplit` |
| El lag 7 mirava un mes enrere | Forats al calendari | `gap_days` i `gap_days_lag7` |
| 41 files amb clima nul | Mediana calculada sobre test possible | Imputació dins del Pipeline, ajustada a train |
| Errors 2→1 «explicats» amb una tautologia | P(C1) ≥ P(C2) és cert per definició | Comparar P(C1)=0,70 i 74,7% < 0,80 |
| Juliol i setembre semblaven fallades del model | Cobertura real del 2% i d'1 fila | Columnes `coverage` / `is_partial` i avís al gràfic |
| `CalibratedClassifierCV` fallava a sklearn 1.10 | `cv="prefit"` ja no existeix | `FrozenEstimator` + splitter sobre calibratge |
| La importància individual es diluïa | Variables bessones correlacionades | Permutació per blocs amb `assert` de 43 columnes |

Aquestes correccions s'han fet revisant codi i dades amb ajuda d'eines d'IA, i s'han deixat registrades: res s'ha esborrat per amagar el procés. El registre detallat és a `informe_de_accions.md`.

---

## 9. Com executar-ho i on estan els resultats

Des de WSL, a la carpeta del projecte:

```
cd /mnt/c/Users/hp/Documents/IA/Practica2
.venv/bin/python preparaci_i_neteja_de_dades.py
.venv/bin/python tasca_1_clustering_de_corbes_di_ries.py
.venv/bin/python classification.py models
.venv/bin/python classification.py compare
.venv/bin/python classification.py analyze
.venv/bin/python classification.py interpret
```

- `models` construeix el dataset, entrena i desa probabilitats.
- `compare` calcula baselines i matriu de confusió.
- `analyze` i `interpret` **només llegeixen** els parquets desats: són ràpids i no reentrenen.

Sortides principals: `results/task1_clustering_metrics.csv`, `data/processed/clustering_results.parquet`, `results/task2/*.csv` i `plots/task2/*.pdf`.

---

## 10. Si t'ho demanen a classe, això és el que has de saber dir

1. **Per què clustering abans de classificar:** perquè les etiquetes no existeixen; primer hem de definir els patrons.
2. **Per què no Accuracy sinó Log-Loss:** perquè necessitem probabilitats fiables per decidir el marge de seguretat, no només encertar.
3. **Per què la partició per dates:** perquè 21 barris comparteixen el mateix dia i separar-los seria leakage.
4. **Per què la persistència és el baseline dur:** perquè el barri ja explica molta inèrcia; superar-la de veritat és l'aportació del model.
5. **Per què el model base no necessita calibratge:** ja optimitza `neg_log_loss` i té ECE 0,0140.
6. **Per què els errors són d'incertesa:** la classe guanyadora només arriba a 0,70, no a 0,99.
7. **Què cal millorar:** continuïtat de la captura horària i un calendari oficial de festius.
