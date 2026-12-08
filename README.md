# Do customer reviews drive sales? An analysis of Brazilian e-commerce (Olist)

**Author:** Ligia Marcia ([@ligia-nascimento](https://github.com/ligia-nascimento))

A Python portfolio project covering the full data analysis cycle (**data collection, quality assessment, cleaning,
exploratory analysis, statistical testing and business recommendations**) using about 100,000 real orders from
Olist, a Brazilian marketplace (2017-2018).

## Business questions
1. What makes a customer leave a low rating?
2. Do products and sellers with better ratings sell more afterwards?
3. Does the rating affect repeat purchases?
4. What do unhappy customers say in their comments?

## Key findings

| Finding | Evidence |
|---|---|
| **Late delivery is the main driver of bad ratings** | Average rating of 4.29 when on time vs 2.27 when late. Late orders are 6.8% of all orders but 33% of 1-2 star ratings |
| **Ratings do not predict future sales** (for products or sellers) | Regression controlling for sales history, price and category (p = 0.29), and a seller × month panel with fixed effects (p = 0.93) |
| **Sales history does** | Coefficient of 0.84 (product) and 0.40 (seller), both p < 0.001 |
| High ratings may slightly increase repeat purchases | 2.0% (5 stars) vs 1.6% (1 star) within 180 days, p ≈ 0.05 |
| Review volume ≈ sales volume | r = 0.996, because almost every order gets reviewed. Using one to explain the other is circular |

![Rating by delivery delay](figures/05_delay_vs_rating.png)

### Recommendations
1. **Prioritize meeting the promised delivery date.** Setting realistic delivery estimates alone reduces bad ratings, since delay is measured against the promise.
2. **Proactively notify customers** when a delay is likely.
3. Use ratings as an **indicator of operational quality and retention**, not as a sales predictor.

## Assumptions
- "Sale" = order with status `delivered`. Period from Jan 2017 to Aug 2018 (complete months only).
- Orders with more than one review: the most recent one is kept.
- ⚠️ The ratings come from Olist's own satisfaction survey. **It is unknown whether they were shown to shoppers** on
  the marketplaces, which may explain why they do not move sales.
- Predictive tests use a cutoff on 2018-01-01: reviews before the cutoff vs sales after it, to avoid reverse causality.

## Techniques
- **Collection:** automated, cached download from Olist's public repository.
- **Data quality:** missing-value profiling, duplicates, inconsistent dates, IQR outliers, and a log of rows removed at each step.
- **Processing:** joins across 7 relational tables, feature creation (delivery delay, delivery time, comment flag), category standardization.
- **Statistics:** Spearman, Mann-Whitney, chi-square, OLS regression with robust errors, panel model with fixed effects and seller-clustered errors.
- **Text:** word frequency in negative and positive comments, with English glosses for the Portuguese words (voice of the customer).
- **Visualization:** matplotlib with a colorblind-safe palette.

## Project structure
```
├── reviews_vs_sales.ipynb             # main notebook (executed, with charts)
├── reviews_vs_sales.html              # HTML version, readable without installing anything
├── src/olist.py                      # collection, cleaning and preparation functions
├── figures/                          # exported charts
├── requirements.txt
└── data/raw/                         # CSVs downloaded automatically (git-ignored)
```

## How to run
```bash
pip install -r requirements.txt
jupyter notebook reviews_vs_sales.ipynb
```
On the first run, the notebook downloads the data (about 80 MB) into `data/raw/`.

## Data source
[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), licensed CC BY-NC-SA 4.0.
Anonymized data released by Olist.

## Limitations and next steps
- Correlation is not causation. The models control for several factors, but this is not an experiment.
- Individual products sell few units, which limits statistical power at the product level.
- Next steps: repeat the test on a dataset where ratings are public (e.g. Amazon Reviews), classify comments by topic
  with NLP, and build a model that predicts a low rating before the review is written.
