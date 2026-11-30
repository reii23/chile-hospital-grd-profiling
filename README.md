# Caracterización funcional de hospitales públicos chilenos mediante aprendizaje no supervisado de datos GRD

**Trabajo de título — Ingeniería de Ejecución en Computación e Informática, Universidad de Santiago de Chile**
**Autor:** Reinaldo Alexis Pacheco Parra · **Profesor guía:** Manuel Villalobos-Cid

## Propósito

Repositorio reproducible del perfilamiento funcional de hospitales públicos chilenos a partir de egresos codificados por Grupos Relacionados por el Diagnóstico (GRD), correspondientes al período 2019–2024. El análisis caracteriza perfiles institucionales desde su actividad, complejidad, diversidad de casuística, modalidad de atención y componentes reducidos de mezcla clínica; no pretende reemplazar la clasificación administrativa de complejidad.

La matriz final considera **65 hospitales y 35 variables de agrupamiento**: 27 indicadores clínico-operativos directos y 8 componentes principales de casuística. `peso_medio_cma` se mantiene para análisis descriptivo, pero se excluye del agrupamiento y de LASSO porque no es comparable estructuralmente en todos los establecimientos.

## Resultados principales

- Método principal: agrupamiento jerárquico de Ward sobre la matriz preprocesada (`log1p` en variables asimétricas y escalado robusto).
- Solución reportada de Nivel 1: **K = 4**, con tamaños **[3, 54, 5, 3]**: hospitales pediátricos, núcleo generalista, carga clínica heterogénea y especialización clínica heterogénea.
- Métricas de la solución K = 4: Silhouette **0,398**, Calinski–Harabasz **22,1** y Davies–Bouldin **0,994**.
- K = 2 obtiene mejores métricas internas (Silhouette 0,600), por lo que K = 4 es una decisión descriptiva, no un óptimo estadístico.
- Estabilidad bajo 100 submuestras del 80 %: ARI mediano **0,917**; Jaccard por grupo de 0,750 a 1,000.
- Concordancia con la clasificación MINSAL: ARI **0,112** y NMI **0,107**.
- Nivel 2: la subdivisión exploratoria del núcleo generalista (`K_sub = 9`, etiquetas `S0`–`S8`) no muestra una estructura interna reproducible, por lo que se conserva solo como material suplementario.

Las fuentes de Nivel 2 son `reports/tables/asignacion_jerarquica_final.csv` (asignaciones), `perfiles_subclustering.csv` (perfiles), `busqueda_subclustering.csv` (barrido), `estabilidad_nivel2_resumen.csv` (estabilidad) y `pruebas_kruskal_nivel2_mainstream.csv` (caracterización post-hoc). Las métricas del barrido de K de Nivel 1 están en `reports/tables/clustering_ward_metricas.csv`, y el resto de los resultados tabulares está en `reports/tables/`.

## Estructura

```text
.
├── data/
│   ├── raw/                    # Fuentes GRD anuales originales
│   └── processed/              # Parquet intermedios y matrices locales
├── src/
│   ├── etl/                    # Lectura GRD, mapeadores CIE y construcción de variables
│   ├── modeling/               # Matriz, reducción y métodos de agrupamiento
│   └── utils/                  # I/O y validación
├── scripts/
│   ├── build_extended_grd.py               # data/raw/*.txt -> grd_filtrado.parquet
│   ├── build_dataset.py                    # Matriz institucional y métricas Ward K=2..10
│   ├── build_hierarchical_clustering.py    # Partición reportada (Nivel 1 y Nivel 2)
│   ├── generate_descriptive_statistics.py  # Estadística descriptiva de la matriz
│   ├── analyze_group_differences.py        # Kruskal–Wallis y chi-cuadrado
│   ├── analyze_clustering_circularity.py   # Prueba de permutación de circularidad
│   ├── analyze_circularity_covariance_null.py
│   ├── compare_minsal.py                   # Comparación descriptiva con MINSAL
│   ├── compare_internal_homogeneity.py     # Homogeneidad interna Ward vs MINSAL
│   ├── evaluate_cross_block_homogeneity.py # Validación cruzada por bloques
│   ├── analyze_minsal_lasso.py             # LASSO sobre la etiqueta MINSAL
│   ├── analyze_resampling_stability.py     # Estabilidad por submuestreo (Nivel 1)
│   ├── analyze_k_selection_stability.py    # Estabilidad de K = 2..5
│   ├── analyze_level2_resampling_stability.py
│   ├── analyze_*_sensitivity.py            # Sensibilidad algorítmica, MST-kNN, composicional,
│   │                                       # componentes PCA, bloques, atípicos, temporal y elegibilidad
│   ├── analyze_pca_variance_weighting.py
│   ├── analyze_preclustering_outlier_impact.py
│   ├── analyze_day_hospitalization_impact.py
│   ├── analyze_neonatal_indicator{,_ablation}.py
│   └── regenerar_figuras_{nivel1,nivel2,outliers}.py  # Figuras incluidas en la tesis
├── notebooks/                  # Registro exploratorio (ETL, EDA, agrupamiento, XAI)
├── reports/
│   ├── tables/                 # Resultados tabulares canónicos
│   └── figures/                # Figuras exploratorias (las de la tesis van en TT_Reinaldo_Pacheco/img/)
├── TT_Reinaldo_Pacheco/        # Fuente LaTeX y figuras de la tesis
├── tests/
├── requirements.txt
└── pyproject.toml
```

## Datos y reproducibilidad

Los insumos que el pipeline necesita están versionados en este repositorio,
con dos excepciones que exceden el límite de tamaño de GitHub.

Insumos incluidos:

- `insumos/maestras/CIE-10.xlsx`, `insumos/maestras/CIE-9 .xlsx` y
  `insumos/maestras/Tablas maestras bases GRD.xlsx`: clasificaciones clínicas y
  maestra de establecimientos de las bases GRD.
- `info-hospitales/Base de Establecimientos 2023.xlsx`: clasificación MINSAL de
  Nivel de Complejidad, usada en las comparaciones externas.
- `data/processed/*.parquet`: matriz institucional (65 × 38), matriz escalada,
  vectores de casuística y variables intermedias.

No incluidos por tamaño:

| Artefacto | Tamaño | Cómo obtenerlo |
|---|---|---|
| `data/raw/GRD_PUBLICO_*.txt` | 3,8 GB (hasta 1 GB por archivo) | Descargar del [Tablero GRD del MINSAL](https://public.tableau.com/views/PropuestaTableroGRD/PropuestaTableroGRD) y colocar en `data/raw/` |
| `data/processed/grd_filtrado.parquet` | 198 MB | Generar con `scripts/build_extended_grd.py` a partir de `data/raw/` |

Los archivos usados en la tesis se descargaron el 3 de abril de 2026. Como cada
archivo es una extracción con fecha, una descarga posterior puede traer otros
registros; las sumas SHA-256 permiten comprobar si un archivo es idéntico:

| Archivo | Registros | SHA-256 |
|---|---:|---|
| `GRD_PUBLICO_2019.txt` | 1.151.475 | `0737c1e13f7efee55e7db87a396f2635fe0ba1724976e3fe1be4404b8f117c99` |
| `GRD_PUBLICO_2020.txt` | 781.912 | `890c2e2e02c48888ec948adf817942d04f561ba342fba2058f18840195979fea` |
| `GRD_PUBLICO_2021.txt` | 816.909 | `254c5a76fd6fb6f9363aaebedf9390b54e4413b97a71b997ae04eabd19fc9216` |
| `GRD_PUBLICO_EXTERNO_2022.txt` | 932.840 | `1289c5458aa66725571f8d11fb87fc36d3d137ac41b6b54323433a27b2418618` |
| `GRD_PUBLICO_2023.txt` | 1.039.587 | `b1485e2e046608cbdc679eef082277c597263e3ee4dcfb0cf0fa0b53283b178e` |
| `GRD_PUBLICO_2024.txt` | 1.085.813 | `0c8b7949bd793c2dde092c1d8c1222f88cc178e38a10b40a5dc7193c77155a6f` |
| `grd_filtrado.parquet` (consolidado) | 5.808.515 | `2af1fe9d1cec22b07586f3549b3a5a6ebcf4873f2ad1d734916f6524dcd5dd09` |

Para verificar una descarga: `sha256sum data/raw/*.txt`.

**24 de los 31 scripts se ejecutan directamente sobre un clon del
repositorio**, sin descargar nada. Los 7 que requieren los archivos GRD son
`build_extended_grd.py`, `build_dataset.py`, `analyze_group_differences.py`,
`analyze_day_hospitalization_impact.py`, `analyze_temporal_sensitivity.py`,
`analyze_eligibility_sensitivity.py` y `analyze_eligibility_threshold.py`,
porque recorren los egresos individuales.

Las tablas de `reports/tables/` se generan con semillas fijas en el código
(`RANDOM_STATE = 42`). La versión del código que generó las tablas reportadas
en la tesis corresponde a la etiqueta
[`resultados-memoria`](../../tree/resultados-memoria) del repositorio.

## Instalación

Requiere Python 3.11 o 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

## Pruebas

```bash
.venv/bin/python -m pytest -q
```

62 pruebas automatizadas: 11 unitarias, 46 basadas en propiedades (Hypothesis) y
5 de regresión que fallan si el código deja de reproducir las cifras centrales
de la tesis (matriz 65 × 35, partición [54, 5, 3, 3] y Silhouette 0,398). La
cobertura de sentencias es de 29,8 %. Las pruebas verifican la corrección
computacional, no la validez metodológica de los resultados.

## Ejecución

El orden importa: los análisis leen la partición reportada
(`reports/tables/asignacion_jerarquica_final.csv`), que produce
`build_hierarchical_clustering.py`.

```bash
# 1. Construcción de datos y de la partición reportada
.venv/bin/python scripts/build_extended_grd.py
.venv/bin/python scripts/build_dataset.py
.venv/bin/python scripts/build_hierarchical_clustering.py

# 2. Descripción y contrastes entre grupos
.venv/bin/python scripts/generate_descriptive_statistics.py
.venv/bin/python scripts/analyze_group_differences.py
.venv/bin/python scripts/analyze_clustering_circularity.py
.venv/bin/python scripts/analyze_circularity_covariance_null.py

# 3. Comparación con la clasificación MINSAL
.venv/bin/python scripts/compare_minsal.py
.venv/bin/python scripts/compare_internal_homogeneity.py
.venv/bin/python scripts/evaluate_cross_block_homogeneity.py
.venv/bin/python scripts/analyze_minsal_lasso.py

# 4. Análisis de sensibilidad
.venv/bin/python scripts/analyze_algorithmic_sensitivity.py
.venv/bin/python scripts/analyze_mstknn_sensitivity.py
.venv/bin/python scripts/analyze_compositional_sensitivity.py
.venv/bin/python scripts/analyze_pca_component_sensitivity.py
.venv/bin/python scripts/analyze_resampling_stability.py
.venv/bin/python scripts/analyze_k_selection_stability.py
.venv/bin/python scripts/analyze_level2_resampling_stability.py
.venv/bin/python scripts/analyze_block_sensitivity.py
.venv/bin/python scripts/analyze_pca_variance_weighting.py
.venv/bin/python scripts/analyze_preclustering_outlier_impact.py
.venv/bin/python scripts/analyze_outlier_sensitivity.py
.venv/bin/python scripts/analyze_temporal_sensitivity.py
.venv/bin/python scripts/analyze_eligibility_sensitivity.py
.venv/bin/python scripts/analyze_eligibility_threshold.py
.venv/bin/python scripts/analyze_day_hospitalization_impact.py
.venv/bin/python scripts/analyze_neonatal_indicator.py
.venv/bin/python scripts/analyze_neonatal_indicator_ablation.py

# 5. Figuras incluidas en la tesis
.venv/bin/python scripts/regenerar_figuras_nivel1.py
.venv/bin/python scripts/regenerar_figuras_nivel2.py
.venv/bin/python scripts/regenerar_figuras_outliers.py
```

Los análisis de sensibilidad describen la estabilidad o la concordancia interna de las particiones; no son una validación externa ni permiten establecer causalidad.

## Tecnologías

Python · pandas · NumPy · SciPy · scikit-learn · matplotlib · pyarrow · pytest · Hypothesis

## Licencia

El código de este repositorio (`src/`, `scripts/`, `notebooks/`, `tests/`) se
publica bajo licencia MIT. Ver [`LICENSE`](LICENSE).

La licencia no cubre los datos ni las fuentes de referencia, que se rigen por las
condiciones de sus titulares originales: los egresos GRD 2019–2024 del MINSAL,
las clasificaciones CIE-10 y CIE-9-MC, y la Base de Establecimientos del DEIS.
Los egresos GRD no se distribuyen aquí; las tablas maestras y la Base de
Establecimientos se incluyen solo para reproducir el análisis.

El documento de la tesis se publica por separado bajo
[Creative Commons Atribución-Chile 3.0](https://creativecommons.org/licenses/by/3.0/cl/).
