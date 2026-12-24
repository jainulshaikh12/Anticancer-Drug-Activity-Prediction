# Predicting EGFR binding activity from molecular descriptors

**Jainul Shaikh · BS Biotechnology · University at Buffalo**

Can seven molecular properties predict a compound's reported EGFR binding activity when its core structure is absent from the training data?

In this sample, a random forest reduced mean absolute error by **19.1%** compared with a training-mean baseline. Its pooled R² was **0.175** and two of five test folds had negative R². The model captures a limited signal and generalizes unevenly to new scaffolds.

![Observed and predicted pIC50 values for three models](assets/benchmark.png)

[Explore the evaluation notebook](notebooks/05_Model_Evaluation.ipynb) · [View all predictions](results/predictions.csv) · [Review the exclusions](results/decisions.csv)

## Explore without installing anything

Download the repository ZIP and extract it. Open **index.html** in your browser. Switch between models and folds, look up a ChEMBL compound, or export the selected predictions as CSV. The dashboard works offline and displays held-out predictions for the archived sample.

## What the model measures

The target is the median pIC50 of a structure in selected human EGFR binding assays. The formula is `9 − log10(IC50 in nM)`. A one-unit difference corresponds to a tenfold change in IC50. This project does not measure tumor response, patient outcomes, toxicity or clinical effectiveness.

| Step | Records remaining |
|---|---:|
| First 500 human EGFR IC50 records in nM | 500 |
| Binding assays | 396 |
| Exact, finite, positive measurements | 303 |
| Potential duplicate flag absent (0) | 286 |
| No data validity comment | 245 |
| Parent identifier present | 245 |
| Distinct structures after aggregation | 190 |

The initial 500 observations cover 383 compound IDs. The 245 retained observations cover 19 assays from 14 source documents. Exclusion counts depend on filter order. A greater-than value supplies a lower bound and cannot be treated as an exact target. Flagged rows remain available for review in the source and [decision log](results/decisions.csv).

For modeling, the pipeline keeps the largest molecular fragment by heavy atom count, checks for conflicting parental structures, canonicalizes each structure and computes the median across reported log values. This simple fragment rule does not harmonize tautomers or protonation states. Descriptors are recalculated on the retained fragments.

## Analysis notebooks

| Notebook | Focus |
|---|---|
| [01 · Exploration](notebooks/01_Data_Exploration.ipynb) | ChEMBL query, missing values and assay composition |
| [02 · Cleaning](notebooks/02_Data_Cleaning.ipynb) | Repeated measurements and duplicate flags |
| [03 · Molecular descriptors](notebooks/03_Molecular_Descriptors.ipynb) | Structures, distributions and correlations |
| [04 · Machine learning](notebooks/04_Machine_Learning.ipynb) | Measurement selection, scaffold groups and model fitting |
| [05 · Evaluation](notebooks/05_Model_Evaluation.ipynb) | Out-of-fold predictions, diagnostics and large errors |

The first three notebooks preserve the original Colab work. In 01, run the installation cell before imports. For 02 upload [the raw CSV](data/egfr_raw_data.csv), then for 03 upload [the quality-checked CSV](results/egfr_quality_checked.csv). The live API may change. Notebooks 04 and 05 use the archived files locally or fetch missing CSVs from this repository on Colab after upload.

![Seven descriptor distributions across 383 compounds](assets/molecular_property_dashboard.png)

## Evaluation design

The seven inputs are molecular weight, calculated LogP, hydrogen bond donor and acceptor counts, topological polar surface area, rotatable bonds and aromatic rings. Identifiers and activity measurements never enter the feature matrix. LogP and aromatic ring count correlate strongly (r = 0.89), so feature contributions may overlap.

Five-fold GroupKFold keeps all examples sharing a Bemis–Murcko scaffold in the same fold. The 53 groups produced five folds of 38 structures each. Ridge standardization uses training data only. Hyperparameters were fixed. Each structure receives one prediction from a model trained on the other four folds.

| Model | MAE ↓ | RMSE ↓ | Pooled R² ↑ |
|---|---:|---:|---:|
| Training mean | 1.201 | 1.424 | −0.143 |
| Standardized ridge, α = 1 | 1.279 | 1.639 | −0.514 |
| Random forest, 200 trees, minimum leaf size 3 | **0.971** | **1.210** | **0.175** |

MAE and RMSE are in pIC50 units. Pooled R² uses all held-out predictions together. [Fold-level results](results/fold_metrics.csv) show forest R² ranging from −1.069 to 0.277. In fold 3, even the training mean achieved a smaller MAE than the forest.

### Limits and next experiment

The first 500 records are a convenience sample. Excluding censored and flagged observations may narrow the response range. Different assays and publications can appear on both sides of a split. Grouping by scaffold reduces structural overlap but does not eliminate similarity or assay effects. Model selection used these same cross-validation results. A larger, independent dataset from later publications would provide a stronger test.

## Reproduce locally

Use Python 3.12. From the extracted folder on macOS or Linux run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python pipeline.py
python -m unittest discover -s tests
```

The pipeline runs offline after installation. It regenerates feature tables, decisions, metrics, predictions, the comparison figure and dashboard. The original notebook graphics and quality summary are archived separately. Tests check endpoint selection, grouping, metric calculations and single-structure scoring.

For an exploratory estimate run `python predict.py 'CCO'` as a syntax example. The script refits the forest on all retained structures and flags unseen scaffolds and descriptor range violations. An estimate for a training compound is in-sample. Use the dashboard for held-out performance. The range checks cannot establish reliability.

## Data and attribution

[ChEMBL, EMBL-EBI](https://www.ebi.ac.uk/chembl/) · [Exact query](https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id=CHEMBL203&standard_type=IC50&standard_units=nM&limit=500) · Retrieved December 24, 2026.

The archived CSV is a fresh export of the query used in the original notebooks. Its 47 missing-value counts match the prior quality report. The original raw file was unavailable for row-by-row comparison. ChEMBL data and adapted datasets are shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Adaptations include CSV conversion, filtering, fragment selection, aggregation and calculated features.

Tools include [RDKit](https://www.rdkit.org/), pandas, NumPy, Matplotlib and [scikit-learn](https://scikit-learn.org/). The project extension and documentation were developed with AI coding assistance.
