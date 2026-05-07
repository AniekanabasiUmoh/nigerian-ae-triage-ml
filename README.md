# Nigerian A&E Triage — Machine Learning for Emergency Medicine

A machine learning project predicting patient deterioration in a Nigerian Accident & Emergency department, built by a clinician learning ML.

## The Problem

In a busy Nigerian tertiary hospital A&E, a single registrar may be covering 40+ patients at 2am. Triage decisions are made quickly, often with limited monitoring equipment. Missing a deteriorating patient can be fatal.

This project asks: **given basic vitals measurable in any Nigerian A&E, can we predict which patients will deteriorate within 4 hours — and what intervention they need?**

## The Outcome

Each patient is classified into one of three outcomes:

| Label | Meaning |
|---|---|
| Monitor (0) | Stable — routine observations and reassessment |
| Intervene (1) | Needs active treatment — IV fluids, oxygen, IM medication, blood transfusion |
| Escalate (2) | Critical — ICU/HDU admission, emergency surgery, or intubation |

## The Data

Synthetic dataset of 800 A&E patients generated using clinically realistic severity scoring based on known danger thresholds. Features include:

- **Vitals** — HR, SBP, DBP, RR, SpO2, Temperature, GCS
- **Point of care labs** — Blood glucose, Malaria RDT
- **Demographics** — Age, Sex, Weight
- **Context** — Triage category (SOTC, MTOC, OBS/GYN Emergency, Paediatric Emergency), arrival mode, time of presentation

Missing data was introduced realistically — pulse oximeters malfunction, glucometers run out of strips, weights are not always recorded in critically ill patients.

## Models Compared

| Model | Accuracy |
|---|---|
| Logistic Regression | 54% |
| Decision Tree | **64%** |
| Support Vector Machine | 54% |
| Multi-class (One vs Rest) | 54% |

## Key Finding

The Decision Tree outperformed all other models. More strikingly — **it independently learned the ABCDE approach** used in emergency medicine, splitting first on GCS (Disability), then SpO2 (Breathing), then SBP (Circulation) — without being given any clinical rules.

This builds confidence that the model is learning something clinically meaningful, not just memorising noise.

## Clinical Limitation

No model reliably detected Escalate patients. At best, 19 of 32 critically ill patients were correctly identified. A 64% accurate model is not ready for clinical deployment — but it is a strong foundation and a proof of concept.

## About the Author

Built by a medical doctor learning machine learning, with a focus on healthcare applications in low-resource African settings. This is part of an ongoing portfolio of healthcare ML projects.

## How to Run

```bash
git clone https://github.com/AniekanabasiUmoh/nigerian-ae-triage-ml
cd nigerian-ae-triage-ml
pip install -r requirements.txt
jupyter notebook nigerian_ae_deterioration.ipynb
```

## Project Structure

```
nigerian-ae-triage-ml/
├── nigerian_ae_deterioration.ipynb   # Main notebook
├── data/
│   └── nigerian_ae_patients.csv      # Synthetic patient dataset
├── requirements.txt
└── README.md
```
