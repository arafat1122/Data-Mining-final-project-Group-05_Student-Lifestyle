# Data Mining Final Project

This repository is organized to keep the analysis reproducible. Store source
data in `data/original/`, processed data in `data/cleaned/`, analysis code in
`src/`, and generated outputs in `results/`.

```text
data-mining-final-project/
├── data/
│   ├── original/
│   └── cleaned/
├── notebooks/
│   └── project_analysis.ipynb
├── src/
│   └── analysis.py
├── results/
│   ├── figures/
│   └── tables/
├── report/
│   └── project_report.pdf
└── README.md
```

The `.gitkeep` files preserve empty folders in Git. Replace the report PDF
placeholder with the final exported report when it is ready.

## Getting started

1. Add the provided source dataset to `data/original/`.
2. Clean and prepare data, saving it under `data/cleaned/`.
3. Run `python src/analysis.py` or continue the analysis in
   `notebooks/project_analysis.ipynb`.
4. Save generated figures and tables in their corresponding `results/`
   folders.
