# 🧠 EFNN-NullUni

### An evolving fuzzy neural network based on null-uninorm

**Weighted SODA · Incremental LOFO · Null-unineurons · Recursive learning**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![Version](https://img.shields.io/badge/version-0.1.0-16877b)](#scientific-scope)
[![Paper](https://img.shields.io/badge/Fuzzy%20Sets%20and%20Systems-2022-00629B)](https://doi.org/10.1016/j.fss.2022.01.010)
[![Playground](https://img.shields.io/badge/Streamlit-playground-FF4B4B)](#interactive-playground)

Welcome! This repository presents an **educational Python reconstruction** of EFNN-NullUni, an evolving neuro-fuzzy architecture for binary and multiclass classification in nonstationary data streams. It is based on the published mathematical formulation and informed by historical MATLAB research code. It emphasizes how weighted fuzzification, fuzzy logical neurons and recursively learned consequents can make an evolving rule base inspectable.

## 📄 Published paper

Paulo Vitor de Campos Souza and Edwin Lughofer. **EFNN-NullUni: An evolving fuzzy neural network based on null-uninorm.** *Fuzzy Sets and Systems*, 449, 1–31, 2022.

**[Read the open-access paper](https://doi.org/10.1016/j.fss.2022.01.010)**

> This is a new educational implementation, not the original experimental code, a line-by-line MATLAB port, or a replication of the publication's results. See [method mapping and reconstruction decisions](docs/METHOD.md).

---

## 🚀 Quick Start

```bash
git clone https://github.com/pdecampossouza/EFNN-NullUni.git
cd EFNN-NullUni
python -m pip install -r requirements.txt
python demo.py --gamma 6
python demo_multiclass.py
```

No external datasets are required. The scripts generate synthetic streams, evaluate predictions **before** learning the corresponding labels, and save plots, rules and CSV logs.

## 📂 Repository Structure

```text
EFNN-NullUni/
├── efnn_nulluni.py             # Three-layer evolving classifier
├── weighted_soda.py            # Direction-aware weighted data partitioning
├── feature_relevance.py       # Incremental LOFO class separability
├── operators.py               # Null-uninorm and null-unineuron
├── learning.py                # Recursive weighted least squares
├── interpretability.py        # Gaussian overlap, rule change and IF–THEN text
├── plots.py                   # Scientific visualizations
├── demo.py                    # Binary synthetic stream and CLI
├── demo_multiclass.py          # Online emergence of a third class
├── app.py                     # Optional interactive Streamlit playground
├── docs/
│   └── METHOD.md              # Equation-to-code mapping and limitations
├── tests/
│   └── test_core.py           # Mathematical and behavioral tests
├── example_output/
│   ├── binary/                # Binary example, γ=6
│   ├── multiclass/            # New-class example, γ=6
│   └── granularity_3/         # Retained lower-granularity summaries
├── requirements.txt
├── requirements-playground.txt
├── CITATION.cff
└── README.md
```

Each primary output folder includes:

```text
├── accuracy.png               # Evolving vs frozen classifier
├── feature_relevance.png      # Incremental feature impact
├── soda_partition.png         # Weighted vs unweighted clouds
├── operator_surfaces.png      # Null-uninorm behavior
├── memberships.png             # Gaussian membership snapshots
├── rule_evolution.png          # Rules, DA planes and known classes
├── rule_change.png             # Antecedent change diagnostic
├── persistent_rule.png         # Consequent trajectories by focal ID
├── local_explanation.png       # Signed rule contributions and bias
├── confusion.png               # Classification confusion matrix
├── rules_full.txt              # Complete fuzzy rule text
├── rules_compact.txt           # Relevance-filtered display
├── history.csv                 # Prequential trace
├── events.csv                  # Rule and class events
└── summary.json                # Run configuration and results
```

## 🧩 Model Architecture

```mermaid
flowchart TD
    X[Data stream] --> S[Weighted SODA]
    W[Incremental LOFO relevance] --> S
    S --> G[Layer 1: Gaussian membership functions]
    G --> N[Layer 2: Null-unineurons]
    W --> N
    N --> R[Layer 3: Recursive weighted least squares]
    R --> P[Class scores and prediction]
    N --> E[Readable fuzzy rules]
    R --> E
    Y[Observed label after prediction] --> W
    Y --> R
```

The central mechanisms correspond to Sections 2–4 of the paper:

| Mechanism | Role |
|---|---|
| Weighted SODA | Discovers data clouds using weighted magnitude and angular distances. |
| LOFO relevance | Estimates feature importance through class separability and incremental covariance. |
| Gaussian fuzzification | Represents each cloud through feature-wise centers and widths. |
| Null-unineuron | Aggregates transformed memberships with fuzzy logical connectives. |
| RWLS | Updates class-wise linear consequent coefficients after label revelation. |
| Degree of rule change | Monitors Gaussian antecedent overlap before and after updates. |

## 🔍 Weighted fuzzification and interpretability

### 1. Soft dimension reduction through weighted SODA

![Weighted and unweighted SODA](example_output/binary/soda_partition.png)

The same 180 bootstrap observations and γ=6 produce **12 unweighted clouds versus 3 weighted clouds** in this example. The plot is a two-dimensional projection of the three-feature partition. The third input is noise. At initialization, the first sensor is the most discriminative feature. Weighting compresses distances along less relevant directions. This is illustrative evidence for this synthetic sample, not a general guarantee of fewer clouds.

### 2. Logical operators

![Null-uninorm surfaces](example_output/binary/operator_surfaces.png)

The surfaces illustrate the crisp AND and OR cases (Table 2) and the interior piecewise operator (Eq. 8). The relevance transformation follows Eq. 17 with a complemented public relevance input, so an importance of one retains the membership value. The default illustrative classifier assigns alternating AND/OR connectives by focal ID; it does not claim learned connective selection.

### 3. Feature relevance over time

![Incremental LOFO](example_output/binary/feature_relevance.png)

The LOFO method uses cumulative within-class covariance and between-class scatter. Sensor B becomes increasingly useful after the change in target generation, but the accumulated statistics retain the influence of sensor A. Relevance is not causal importance, and the tracker does not include an explicit forgetting factor.

### 4. Evolution of Gaussian memberships

![Membership functions](example_output/binary/memberships.png)

Each curve corresponds to a focal rule at a recorded post-update snapshot. IDs trace focal planes, not immutable semantic entities. When a focal mode disappears and reappears its consequent state is reset.

### 5. Rule structure and degree of change

![Rules over time](example_output/binary/rule_evolution.png)

![Degree of antecedent change](example_output/binary/rule_change.png)

Inspired by Eqs. 65–68, the change diagnostic is one minus the minimum dimension-wise Gaussian intersection similarity for surviving focal IDs. Rule births and retirements are logged separately. A zero value is not proof of structural invariance (for example, equal-center spread changes are invisible to this metric).

### 6. Semantic trajectories and readable rules

![Persistent rule trajectory](example_output/binary/persistent_rule.png)

Use `model.show_rules(min_relevance=0.8)` to simplify the textual display, or `model.show_rules(min_relevance=0.0)` to list every feature. The threshold does not alter model inference. See the [complete rule base](example_output/binary/rules_full.txt) and [compact display](example_output/binary/rules_compact.txt).

### 7. Local explanation

![Local additive explanation](example_output/binary/local_explanation.png)

The contribution of a rule to class k is its raw activation multiplied by its consequent coefficient. All rule contributions plus the bias sum to the class score. Unlike probability estimates, these unconstrained linear scores may be negative or greater than one.

## 📊 Educational experiments

Two fixed-seed synthetic examples (seed 42, 900 observations, 180 bootstrap, γ=6, RWLS forgetting factor 0.99):

| Metric | Binary gradual drift | Multiclass + new class |
|---|---:|---:|
| Evolving cumulative accuracy | 80.42% | 84.31% |
| Frozen initial classifier | 72.78% | 66.11% |
| Final rolling accuracy (75) | 93.33% | 93.33% |
| Initial → final rule count | 3 → 10 | 3 → 10 |
| Known classes, initial → final | 2 → 2 | 2 → 3 |

![Binary stream](example_output/binary/accuracy.png)

![Multiclass stream](example_output/multiclass/accuracy.png)

![Multiclass confusion matrix](example_output/multiclass/confusion.png)

Class 2 does not appear in the bootstrap. The evolving classifier adds its output only when the label is first revealed; the frozen comparator cannot predict the new class. This is a demonstration of class expansion, not a test of zero-shot classification.

**Granularity sensitivity:** γ=6 was selected for illustration after exploratory runs on this same synthetic seed. At γ=3, binary accuracy was 72.78% (frozen: 75.56%), with only two final rules and 52% final rolling accuracy. Multiclass accuracy was 77.78%. These adverse results remain in [granularity_3](example_output/granularity_3/). No independent performance advantage or paper replication is claimed.

## 🖥️ Interactive Playground

Install optional dependencies and launch:

```bash
python -m pip install -r requirements-playground.txt
python -m streamlit run app.py
```

The seven tabs cover performance, weighted SODA, feature relevance, rule evolution, memberships, local explanations and operator contours. Change γ, forgetting factor, drift regime, feature weighting and connective mode from the sidebar. The interface was syntax-checked but not runtime-tested because Streamlit was unavailable in the build environment.

## ▶️ How to Run

```bash
# Static stream
python demo.py --drift static --gamma 6 --out runs/static

# Abrupt change
python demo.py --drift abrupt --gamma 6 --out runs/abrupt

# Recurring concept
python demo.py --drift recurring --gamma 6 --out runs/recurring

# Disable weighting in SODA geometry (LOFO still weights neurons)
python demo.py --unweighted --gamma 6 --out runs/unweighted

# Paper default RWLS forgetting factor
python demo.py --forgetting 1 --gamma 3 --out runs/no_forgetting

# New-class example with custom seed
python demo.py --multiclass --seed 7 --gamma 6 --out runs/new_class
```

### Use the model in your own Python code

```python
from efnn_nulluni import EFNNNullUni
from demo import make_stream

X, y, warmup, _ = make_stream(n=900, seed=42, multiclass=True)
model = EFNNNullUni(gamma=6, forgetting=0.99)
model.fit(X[:warmup], y[:warmup])

for x_t, y_t in zip(X[warmup:], y[warmup:]):
    prediction = model.predict_one(x_t)
    explanation = model.explain_one(x_t)
    model.learn_one(x_t, y_t)

print(model.show_rules(min_relevance=0.8))
```

The model defaults are γ=3 and ψ=1. Fit preprocessing on the initial batch only, and use comparable feature scales. Class labels should be scalar and consistent. Prediction must precede learning.

## ⚙️ Requirements and validation

- Python 3.10 or later; NumPy and Matplotlib for the core/demo.
- Optional Streamlit and pandas for the playground.

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

All 11 supplied tests passed in the build environment (Python 3.13, NumPy 2.3.5, Matplotlib 3.10.8). Tests cover operator limits, relevance convention, class covariance, weighted distances, support conservation, RWLS resizing, Gaussian overlap, pre-update explanation, class expansion, determinism and snapshot independence.

## 📝 Scientific scope

The mathematical paper takes precedence where historical MATLAB routines differ. The current implementation approximates weighted angular statistics and cloud-width reconstruction online, uses a specific deterministic connective and rule-state mapping policy, and does not reproduce the original datasets or results. No validated human-comprehension, causal-importance, or universal robustness claim is made. Read [METHOD.md](docs/METHOD.md) for all key choices and references.

## 📚 Citation

```bibtex
@article{SouzaLughofer2022EFNNNullUni,
  title   = {EFNN-NullUni: An evolving fuzzy neural network based on null-uninorm},
  author  = {de Campos Souza, Paulo Vitor and Lughofer, Edwin},
  journal = {Fuzzy Sets and Systems},
  volume  = {449},
  pages   = {1--31},
  year    = {2022},
  doi     = {10.1016/j.fss.2022.01.010}
}
```

## 👨‍🔬 Authors of the paper

**Paulo Vitor de Campos Souza** — Johannes Kepler University Linz (affiliation at publication); currently NOVA Information Management School, Universidade Nova de Lisboa.

**Edwin Lughofer** — Johannes Kepler University Linz.

The original research acknowledges the Austrian Science Fund (FWF), P32272-N38, IL-EFS. The SODA method is credited to X. Gu, P. Angelov, D. Kangin and J. C. Principe (*Information Sciences*, 423, 80–95, 2018). No third-party MATLAB source is redistributed.

## 📜 License

The software license is to be selected by the repository owner. The article's CC BY license does not automatically apply to software.

**Making evolving fuzzy knowledge inspectable — from data clouds to interpretable logical rules.**
