# Informe d'accions realitzades

Document de registre de les accions dutes a terme en el projecte. No és la memòria de la pràctica, sinó un resum del treball fet sobre l'entorn, el codi i l'execució de la Tasca 1.

Data: 20 de desembre de 2026.

---

## 1. Diagnòstic i configuració de l'entorn (WSL + PyCharm)

**Situació inicial.** El projecte donava errors perquè s'estava executant amb el Python del sistema en lloc del `.venv`. En analitzar `.venv/pyvenv.cfg` es va comprovar que l'entorn virtual era de WSL/Linux (`home = /usr/bin`, `executable = /usr/bin/python3.14`, creat des de `/mnt/c/Users/hp/Documents/IA/Practica2/.venv`), amb estructura `bin/`, `lib/` i `lib64/`, i sense `Scripts/python.exe` de Windows.

**Decisió.** Com que la intenció era treballar amb WSL, no es va recrear l'entorn per a Windows. En canvi:

- Es va verificar que el `.venv` de WSL funcionava: `.venv/bin/python -m pip --version` i `pip check` (`No broken requirements found`).
- Es va comprovar que les llibreries del projecte s'hi podien importar (`IMPORTS_OK`: polars, geopandas, pandas, numpy, scikit-learn, graphviz, plotly, matplotlib, scipy, pyarrow).
- Es va generar `requirements_wsl.txt` amb `pip freeze` del propi entorn WSL, com a referència de les versions realment instal·lades i compatibles.
- Es va actualitzar la configuració de PyCharm perquè apuntés a l'intérprete del venv en WSL:
  - `.idea/misc.xml`: `project-jdk-name="WSL (Ubuntu): Practica2 .venv"`.
  - `.idea/Practica2.iml`: `jdkName="WSL (Ubuntu): Practica2 .venv"`.
  - Abans ambdós apuntaven a `WSL (Ubuntu): (/usr/bin/python3)`, és a dir, al Python del sistema dins de WSL.

**Nota sobre `requirements.txt`.** `pip install -r requirements.txt` falla en aquest entorn perquè el fitxer fixa versions antigues (per exemple `contourpy==1.3.0`) que no compilen amb Python 3.14. El venv ja conté versions més noves i compatibles, i els imports del projecte passen correctament.

---

## 2. Actualització des del dipòsit remot

Es va executar `git pull --ff-only --autostash` des de `origin/main` (`https://github.com/critagor/Electrical_analisy_ML.git`).

**Commits incorporats:**

- `71800c2` *Add project with Python 3.13 compatibility fixes* — canvis a `main.py` i `utils.py`.
- `7bd5941` *Merge remote base from critagor/Electrical_analisy_ML*.

**Fitxers afectats:** `.gitignore`, `ML_T1_Entorns_virtuals_PyCharm.pptx` (nou), `main.py` i `utils.py`.

**Resolució de conflictes.** El pull va generar un autostash perquè hi havia canvis locals sense commitejar. En aplicar-lo va sorgir un conflicte a `.gitignore` (versió remota contra versió local). Es va resoldre combinant les dues versions: es van conservar les regles del company (`data/`, `plots/`, `.venv/`, `__pycache__/`, `*.pyc`, `.DS_Store`, `venv/`) i les pròpies (`main_output.log`, `.idea/`). Després es va marcar com a resolt amb `git add .gitignore` i es va descartar l'autostash ja aplicat (`git stash drop`).

**Estat après del pull:** `main` al dia amb `origin/main`; canvis de PyCharm i `requirements_wsl.txt` encara sense commitejar.

---

## 3. Revisió dels requisits de la Tasca 1

Es va llegir `Practica_IA_2026.pdf` (8 pàgines) i extreure'n els requisits rellevants:

- **Objectiu (section 4.1, pàgina 6):** detectar els patrons de càrrega elèctrica diaris més habituals per codi postal, agrupant comportaments similars.
- **Metodologia:** aplicar tècniques de clustering (K-means o clustering jeràrquic) i fer servir reducció de dimensionalitat (PCA) per a una millor visualització i interpretació.
- **Impacte:** comprendre els patrons típics ajuda a planificar recursos energètics, identificar demandes especials i gestionar els pics de càrrega.
- **Documentació (pàgina 8):** incloure el wrangling, alineació i agregació de dades; comparar els algorismes implementats i assenyalar el millor; analitzar el model amb mètriques i visualitzacions, amb interpretació textual. Referenciar línies dels fitxers en lloc d'enganxar codi. Màxim ~8 pàgines A4.

Es va llegir també l'informe existent `informe_exhaustiu_de_la_tasca_1.md` i la seva versió PDF, així com els dos scripts de la tasca.

---

## 4. Correcció i execució dels scripts de la Tasca 1

**Correcció necessària.** `tasca_1_clustering_de_corbes_di_ries.py` contenia:

```python
from data_prep import load_processed_data, PROCESSED_DIR
```

però el fitxer del projecte es diu `preparaci_i_neteja_de_dades.py`, no `data_prep.py`. Sense aquest canvi el script no arrencava. Es va corregir la línia a:

```python
from preparaci_i_neteja_de_dades import load_processed_data, PROCESSED_DIR
```

**Execució 1 — preparació i neteja de dades:**

```
.venv/bin/python preparaci_i_neteja_de_dades.py
```

Resultat:

- Registres totals de consum: **594.571**.
- Outliers filtrats (NaN): **4.665 (0,78 %)**.
- Codis postals únics: **21**.
- Fitxers generats a `data/processed/`: `consumption_clean.parquet`, `cadaster_agg.parquet`, `weather.parquet`, `socioeconomic.parquet`.

El procés de neteja inclou: integració espacial del cadastre amb els límits postals (`sjoin`), conversió de fus horari a `Europe/Madrid`, detecció d'anomalies amb mitjana/desviació mòbils de 48 h i quantil 10 de 168 h, i marcat com a `NaN` dels valors fora de `(-2, 4)` o per sota del 70 % del quantil 10.

**Execució 2 — clustering de corbes de càrrega diàries:**

```
.venv/bin/python tasca_1_clustering_de_corbes_di_ries.py
```

La primera passada es va aturar perquè, amb 22.114 dies, `AgglomerativeClustering` construeix una matriu de distàncies completa a cada ajust i la graella (més de 150 models) s'allargava indefinidament. Es va afegir una mostra fixa de 2.500 dies (`EXPERIMENT_SAMPLE_SIZE = 2500` / `random_state=42`) només per a la comparativa; el model final, el PCA i la interpretació segueixen fent servir els 22.114 dies. Amb això l'execució va acabar en pocs minuts.

La graella d'experiments compara:

- Representacions: percentual 3 h, percentual 1 h i absolut 3 h.
- Escalats: `NoScaling`, `MinMax` i `Standard`.
- Algorismes: `KMeans`, `Hierarchical_Ward`, `Hierarchical_Complete` i `Hierarchical_Average`.
- Valors de `k` de 2 a 8.
- Mètriques: Silhouette, Davies-Bouldin, Calinski-Harabasz, inèrcia i percentatge del clúster més petit.

**Resultats obtinguts:**

- Configuració seleccionada: `KMeans` + `MinMax` + $k=3$ (Silhouette 0,3486; Davies-Bouldin 1,0785; Calinski-Harabasz 1130,26; clúster mínim 6,12%).
- PCA: PC1 52,45%, PC2 20,27%, total 72,72%.
- Dies per clúster: 0 → 1.389, 1 → 12.182, 2 → 8.543.
- Fitxers produïts: `results/task1_clustering_metrics.csv`, els PDF de `plots/task1/` i `data/processed/clustering_results.parquet`.

---

## 5. Consideracions sobre la redacció

El informe es redactarà amb un to directe i natural, descrivint els passos tal com s'han executat realment (comparació de configuracions, descartes i selecció final). No s'ha fabricat cap relat de treball manual que no s'ha fet, ni s'han eliminat fitxers amb la finalitat d'amagar la intervenció d'eines d'IA.

---

## 6. Estat final

- Resultats numèrics del clustering recollits i incorporats a l'informe de la Tasca 1 (actualment `Informe exhaustiu de la Tasca 1.pdf`): escalat guanyador, taula comparativa, configuració seleccionada, variància explicada del PCA, càrregues dels components i interpretació dels tres clústers amb recompte de dies.
- L'informe cobreix els punts demanats al PDF per a la Tasca 1: preprocessament, comparativa d'algorismes, model seleccionat, mètriques, visualitzacions (PCA) i interpretació textual.
- Queda com a pas opcional generar la versió PDF de l'informe un cop estigui tancat.
