# Rent Radar NL

**Is this room overpriced?** Rent Radar NL estimates the fair monthly rent of a room, studio or apartment in the Netherlands, and tells you whether a listing is a good deal, fair, or overpriced.

**[Try the live app →](https://rent-radar-nl.streamlit.app)**

![App screenshot](images/app_screenshot.png)

---

## Why I built this

Finding a room as a student in the Netherlands is hard, and it is almost impossible to tell whether an asking price is reasonable. In 2026 the investigative programme Argos [reported](https://www.dutchnews.nl/?p=271953) that most student rooms on Kamernet were advertised above the legal limit.

I wanted a quick way to answer one question: *compared to similar listings, is this rent fair?*

## Key results

- The model predicts rent with an average error of **€180**, about half the error of a simple median baseline (€367).
- **Size** is by far the strongest price driver, followed by city, property type and furnishing.
- Rent per m² in **Amsterdam (€47)** is roughly **double** that in **Enschede (€23)**.
- About **29% of listings** are priced more than 15% above what similar listings cost.

![What drives rent prices](images/feature_importance.png)

![Rent per m² by city](images/price_per_m2.png)

## Data

- **1,723 listings** scraped from [Kamernet](https://kamernet.nl), the largest student rental platform in the Netherlands, in July 2025
- Rooms (1,346), apartments (274) and studios (92) across 15+ cities
- After cleaning: about **1,700 listings**

Features used: size, city, property type, furnishing, shared or private kitchen/bathroom/toilet/living room, number of roommates, energy label, utilities and internet included, plus keywords extracted from the listing description (balcony, garden, washing machine, parking, short stay, renovated).

## Approach

1. **Cleaning:** removed unrealistic prices (< €150 or > €4,000) and sizes, extracted the city from messy location strings, dropped columns that were empty or constant
2. **Baseline:** predict the median price for every listing, the score every model has to beat
3. **Models:** Linear Regression, Ridge, Random Forest and Gradient Boosting
4. **Log target:** predicting log(price) reduces the influence of a few very expensive listings
5. **Text features:** keyword flags from the free-text description, in English and Dutch
6. **Validation:** 5-fold cross-validation instead of a single train/test split
7. **Verdict:** each listing is labelled *good deal*, *fair* or *overpriced* (±15% from its predicted fair price)

## Model comparison

| Model | MAE (€) |
|---|---|
| Baseline (median price) | 367 |
| Linear Regression | 212 |
| Gradient Boosting | 204 |
| Gradient Boosting + log price | 198 |
| Gradient Boosting + log price + text features | 184 |

5-fold cross-validation on the final feature set:

| Model | MAE (€) |
|---|---|
| Ridge | 191 ± 9 |
| Random Forest | 180 ± 12 |
| **Gradient Boosting** (chosen) | **180 ± 9** |

Gradient Boosting and Random Forest perform equally well; I chose Gradient Boosting because it is more stable across folds and much faster, which matters for the app.

## Design decisions

- **Avoiding data leakage:** deposit and price per m² are *not* used as features, because both are derived from the rent the model is trying to predict.
- **Tuning did not help:** a randomized hyperparameter search gave no meaningful improvement over the default settings, so I kept the simpler model.
- **Out-of-sample verdicts:** every listing's fair price comes from a model that never saw that listing during training (cross-validated predictions). Otherwise the model would simply remember the real prices.

## Limitations

- **"Overpriced" is relative**, meaning more expensive than similar listings in the same city. It is *not* a check against the legal maximum rent; for that, use the [Huurcommissie](https://www.huurcommissie.nl).
- The data is a **single snapshot** from July 2025 and covers only Kamernet.
- With an average error of about €180, results are an **estimate**, not a valuation.

## Project structure

```
rent-radar-nl/
├── app.py                    # Streamlit app
├── models/                   # trained model + feature column list
├── notebooks/
│   └── 02_model.ipynb        # cleaning, modelling and analysis
├── images/                   # charts and screenshot for this README
└── requirements.txt
```

## Run it locally

```bash
git clone https://github.com/Madhav707/rent-radar-nl.git
cd rent-radar-nl
pip install -r requirements.txt
streamlit run app.py
```

## Next steps

- Use an LLM to extract richer features from listing descriptions instead of keyword matching
- Add the second data snapshot (11 July 2025) for more training data
- Show the most similar listings next to each prediction

## Tech stack

Python · pandas · scikit-learn · matplotlib · Streamlit

---

Built by [Madhav](https://github.com/Madhav707), MSc Data Science & AI at TU Eindhoven.
