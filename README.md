<p align="center">
  <img src="assets/mission_header.svg" alt="Adult Income Classification with ANNs" width="100%" />
</p>

<h1 align="center">🛰️ OPERATION INCOME-50K</h1>
<p align="center"><i>Six launches. One rocket. One variable at a time.</i></p>

<p align="center">
  <a href="https://drive.google.com/file/d/1GKuCdJ1lyx-Z-PKlwPXFPha1Jwydqzpb/view?usp=drive_link"><b>🎥 &nbsp;MISSION VIDEO</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="DL_PR2.html"><b>📄 &nbsp;FLIGHT LOG (HTML)</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="DL_PR2.ipynb"><b>📓 &nbsp;NOTEBOOK</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python_3-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/STATUS-MISSION%20COMPLETE-2ea44f?style=flat-square" />
  <img src="https://img.shields.io/badge/LAUNCHES-6-blue?style=flat-square" />
  <img src="https://img.shields.io/badge/PAYLOAD-48%2C842%20records-orange?style=flat-square" />
  <img src="https://img.shields.io/badge/FEATURES-80-purple?style=flat-square" />
  <img src="https://img.shields.io/badge/SEED-42-lightgrey?style=flat-square" />
</p>

---

## ⏱️ T-MINUS 00:00 · THE ONE-MINUTE BRIEFING

> **The question:** If you change *only one thing* about a neural network, which change actually matters?
>
> **The method:** One reusable function (`build_ann()`), one parameter changed per launch, everything else frozen.
>
> **The twist:** The data is **75 / 25 imbalanced**, so a model that always says "≤50K" already scores ~75% accuracy. Accuracy lies. This mission hunts for the truth with **F1 (class 1)** and **ROC-AUC**.

```text
┌──────────────────────────────────────────────────────────────┐
│  MISSION     Predict whether income is > 50K per year        │
│  PAYLOAD     Adult Income (Census), 48,842 records           │
│  FEATURES    80 (after one-hot encoding)                     │
│  TARGET      ~75% <=50K  /  ~25% >50K  (imbalanced)          │
│  VEHICLE     ANN: [128, 64] hidden + 1 sigmoid output        │
│  SYSTEMS     TensorFlow / Keras                              │
│  PROCEDURE   One build_ann(), one variable per launch        │
│  GUARDRAIL   Majority-class baseline ≈ 75%  (the "do-nothing"│
│              score every model must beat honestly)           │
└──────────────────────────────────────────────────────────────┘
```

---

## 🗺️ MISSION MAP (Pipeline at a glance)

```mermaid
flowchart LR
    A[(adult.csv<br/>48,842 rows)] --> B[Clean<br/>'?' → NaN → drop ~7%]
    B --> C[Drop fnlwgt<br/>+ education]
    C --> D[One-hot<br/>→ 80 features]
    D --> E[Split 80/20<br/>stratified, seed 42]
    E --> F[Scale 5 numeric cols<br/>fit on TRAIN only]
    F --> G{{build_ann}}
    G --> S1[S1 Activation]
    G --> S2[S2 Init]
    G --> S3[S3 Loss]
    G --> S4[S4 BatchNorm]
    G --> S5[S5 Optimiser]
    S1 & S2 & S3 & S4 & S5 --> S6[S6 Metrics<br/>P · R · F1 · AUC]
    S6 --> R[📋 Mission Report]
```

---

## 🚀 FLIGHT PLAN (6 Stages)

Each stage has a **hypothesis**, a **suspect**, and an **abort condition** (what failure looks like).

| Stage | Topic | Mission notes | ☠️ Abort signal |
|:-:|---|---|---|
| **S1** | 🔥 **Activation functions** | ReLU, tanh, sigmoid and ELU compared. ReLU can suffer dead neurons (gradient 0 for x<0), while sigmoid has σ'(x) ≤ 0.25, causing vanishing gradients. | Sigmoid learns slowly / plateaus early |
| **S2** | 🎲 **Weight initialisation** | Glorot, He and zeros compared. Zeros cause the symmetry problem; He uses Var = 2/fan_in for ReLU, Glorot uses 2/(fan_in+fan_out). | Zeros: accuracy frozen at the majority-class rate |
| **S3** | 📉 **Loss functions** | BCE vs MSE, weighted BCE and Focal Loss. BCE has gradient (p − y) with no saturation term; weighting and focal loss raise minority-class recall. | High accuracy but **low class-1 recall** |
| **S4** | 📏 **Batch Normalisation** | Normalises pre-activations per batch with learnable γ and β, using running statistics at inference. Tested before vs after activation. | Train/val curves diverge or turn noisy |
| **S5** | 🚀 **Optimisers** | SGD, SGD+momentum, RMSprop and Adam, plus a learning-rate sensitivity study. Adam adapts step size per parameter. | Loss oscillates or crawls (bad learning rate) |
| **S6** | 🎯 **Imbalanced classification metrics** | Accuracy is misleading with 75/25 classes, so Precision, Recall, F1 (class 1) and ROC-AUC are reported. | Accuracy ↑ while F1 ↓ |

<details>
<summary><b>🧮 Click for the physics (math behind each stage)</b></summary>

<br>

**S1 · Sigmoid gradient ceiling**

$$\sigma'(x)=\sigma(x)\,(1-\sigma(x))\le 0.25$$

Stack a few layers and the gradient shrinks by ≤ 0.25 each time. That is the vanishing-gradient engine.

**S2 · Initialisers**

$$\text{He normal: } \mathrm{Var}(w)=\frac{2}{\text{fan}_{in}} \qquad \text{Glorot: } \mathrm{Var}(w)=\frac{2}{\text{fan}_{in}+\text{fan}_{out}}$$

With **zeros**, every neuron in a layer computes and learns the *same* thing, so the layer behaves like a single neuron (symmetry problem).

**S3 · Losses**

$$\text{BCE}=-\big[y\log p+(1-y)\log(1-p)\big] \;\Rightarrow\; \frac{\partial \mathcal L}{\partial z}=p-y$$

$$\text{Focal}=-\alpha_t\,(1-p_t)^{\gamma}\log p_t$$

Focal loss down-weights easy examples, so the rare >50K class gets more of the gradient.

**S4 · BatchNorm**

$$\hat z=\frac{z-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\qquad y=\gamma\hat z+\beta$$

Training uses batch statistics; inference uses running averages.

**S5 · Adam**

$$\theta_{t+1}=\theta_t-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$

A separate effective step size for every parameter.

**S6 · Metrics**

$$F_1=\frac{2PR}{P+R}\quad(\text{class }1)$$

</details>

---

## 🧑‍🚀 PAYLOAD DETAILS (Dataset)

- **Adult Income (Census Income)**, 48,842 records, 15 columns
- Kaggle (cleaned version used here): [wenruliu/adult-income-dataset](https://www.kaggle.com/datasets/wenruliu/adult-income-dataset)
- Original source (UCI): [archive.ics.uci.edu/dataset/2/adult](https://archive.ics.uci.edu/dataset/2/adult)
- Download `adult.csv` and place it in the project root before running the notebook.
- **Target:** `income` (1 = >50K, 0 = ≤50K), about 25% positive, so the classes are imbalanced.

```text
CLASS BALANCE (approx.)
≤50K  ██████████████████████████████████████░░░░░░░░░░░░  75%
>50K  ████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  25%
```

---

## ✅ PRE-FLIGHT CHECKLIST (Preprocessing)

- [x] **Missing values:** `'?'` replaced with `NaN` (in `workclass`, `occupation`, `native-country`), then rows dropped (about 7%). Imputing would push all missing rows into the most common category.
- [x] **Dropped columns:** `fnlwgt` (census sampling weight) and `education` (kept the numeric `educational-num`).
- [x] **One-hot encoding:** `pd.get_dummies(drop_first=True)` on categorical columns, giving **80 features**.
- [x] **Scaling:** `StandardScaler` on the 5 numeric columns only (not the binary OHE columns), fitted on the training set only to avoid leakage.
- [x] **Split:** 80/20 with `random_state=42` and `stratify=y`.

---

## 🖥️ ONBOARD COMPUTER: `build_ann()`

| Parameter | Default | Description |
|---|---|---|
| `input_dim` | *(required)* | Number of input features (80 after encoding) |
| `hidden_units` | `[128, 64]` | Units in each hidden layer |
| `activation` | `'relu'` | Hidden activation (`relu`, `tanh`, `sigmoid`, `elu`) |
| `initializer` | `'glorot_uniform'` | Weight initialiser (`he_normal`, `zeros`, ...) |
| `use_batch_norm` | `False` | If True: Dense → BatchNorm → Activation |
| `optimizer` | `'adam'` | Optimiser name or Keras optimiser object |
| `loss` | `'binary_crossentropy'` | Loss name or custom function (e.g. focal loss) |

> The output layer is always a **single sigmoid neuron**.

```mermaid
flowchart LR
    I[Input<br/>80] --> D1[Dense 128]
    D1 -. use_batch_norm .-> B1[BatchNorm]
    B1 --> A1[Activation]
    D1 --> A1
    A1 --> D2[Dense 64]
    D2 -. use_batch_norm .-> B2[BatchNorm]
    B2 --> A2[Activation]
    D2 --> A2
    A2 --> O[Dense 1<br/>sigmoid]
```

<details>
<summary><b>🔧 Click to see a reference sketch of the function</b></summary>

```python
import tensorflow as tf
from tensorflow.keras import layers, models

def build_ann(input_dim,
              hidden_units=(128, 64),
              activation="relu",
              initializer="glorot_uniform",
              use_batch_norm=False,
              optimizer="adam",
              loss="binary_crossentropy"):
    model = models.Sequential([layers.Input(shape=(input_dim,))])
    for units in hidden_units:
        model.add(layers.Dense(units, kernel_initializer=initializer))
        if use_batch_norm:
            model.add(layers.BatchNormalization())   # Dense -> BN -> Activation
        model.add(layers.Activation(activation))
    model.add(layers.Dense(1, activation="sigmoid"))  # always one sigmoid neuron
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
    return model

def focal_loss(gamma=2.0, alpha=0.25):
    def loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        a_t = y_true * alpha + (1 - y_true) * (1 - alpha)
        return -tf.reduce_mean(a_t * tf.pow(1 - p_t, gamma) * tf.math.log(p_t))
    return loss_fn
```

*Sketch for illustration; the notebook holds the exact version used in the experiments.*

</details>

---

## 📡 TELEMETRY (Results Plots)

<table>
<tr>
<td width="50%" align="center">
  <img src="assets/plots/eda_class_balance.png" alt="class balance" /><br>
  <sub><b>Class balance</b> · about 75% ≤50K vs 25% >50K</sub>
</td>
<td width="50%" align="center">
  <img src="assets/plots/activation_comparison.png" alt="activations" /><br>
  <sub><b>S1 · Activations</b> · training vs validation accuracy for ReLU, tanh, sigmoid, ELU</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
  <img src="assets/plots/initialiser_convergence.png" alt="initialisers" /><br>
  <sub><b>S2 · Initialiser convergence</b> · zeros stays at the majority-class rate</sub>
</td>
<td width="50%" align="center">
  <img src="assets/plots/weight_distributions.png" alt="weights" /><br>
  <sub><b>S2 · Weight distributions</b> · He normal and Glorot uniform, before vs after training</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
  <img src="assets/plots/loss_f1_comparison.png" alt="loss" /><br>
  <sub><b>S3 · Loss comparison</b> · validation F1 for BCE vs MSE (class 1)</sub>
</td>
<td width="50%" align="center">
  <img src="assets/plots/batchnorm_dynamics.png" alt="batchnorm" /><br>
  <sub><b>S4 · BatchNorm dynamics</b> · loss and accuracy with and without BatchNorm</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
  <img src="assets/plots/optimiser_convergence.png" alt="optimisers" /><br>
  <sub><b>S5 · Optimiser convergence</b> · validation accuracy for 5 optimisers</sub>
</td>
<td width="50%" align="center">
  <img src="assets/plots/roc_curves.png" alt="roc" /><br>
  <sub><b>S6 · ROC curves</b> · baseline vs weighted BCE vs final model</sub>
</td>
</tr>
</table>

---

## 🚨 ANOMALY REPORT (Things that went "wrong" on purpose)

Some launches are *meant* to fail, because the failure teaches the lesson.

| 🔴 Anomaly | What you will see | Why it happens |
|---|---|---|
| **Zeros initialisation** | Accuracy stuck at the majority-class rate (~75%) | Identical neurons receive identical gradients, so symmetry is never broken |
| **Sigmoid hidden layers** | Slow, flat learning | σ'(x) ≤ 0.25 shrinks gradients layer by layer |
| **MSE on a probability output** | Weaker minority-class F1 than BCE | Gradient is scaled by the sigmoid slope, so confident wrong predictions learn slowly |
| **High accuracy, low recall** | Looks great, misses most >50K people | The model leans on the 75% majority class |

---

## 🧭 MISSION CONTROL: Which choice should I use?

```mermaid
flowchart TD
    Q{What is your problem?}
    Q -->|Hidden layers train slowly| A[Try ReLU / ELU<br/>avoid deep sigmoid]
    Q -->|Accuracy flat at majority rate| B[Check initialiser<br/>never zeros]
    Q -->|Rare class is missed| C[Weighted BCE<br/>or Focal Loss]
    Q -->|Training is unstable| D[Add BatchNorm<br/>tune learning rate]
    Q -->|Not sure which optimiser| E[Start with Adam,<br/>then sweep the LR]
    Q -->|Is the model really good?| F[Report F1 class 1<br/>+ ROC-AUC, not accuracy]
```

---

## 📋 MISSION REPORT (Full Results, test set)

<!-- Paste the output of df_results.round(4).to_markdown(index=False) here -->

<p align="center">
  <img src="assets/plots/results_table.png" alt="results table" width="100%" />
</p>

> [!NOTE]
> **Key findings:** *add 2–3 lines here, e.g. which technique raised minority-class F1 most, and which settings made little difference.*

### 🏅 Mission Awards *(fill in from your results)*

| Award | Winner |
|---|---|
| 🥇 Best minority-class F1 | `________` |
| 🎯 Best ROC-AUC | `________` |
| ⚡ Fastest to converge | `________` |
| 🪤 Most misleading accuracy | `________` |
| 😴 Made almost no difference | `________` |

---

## 🎓 LESSONS LEARNED (Captain's Log)

1. **Accuracy is a trap** when one class is 75% of the data.
2. **Initialisation matters at T=0**: a bad start (zeros) can never be fixed by training longer.
3. **The loss is the steering wheel**: change it, and you change *which mistakes the model cares about*.
4. **One variable at a time** is the only way to know *what* caused a change.
5. **Honest evaluation** means fitting the scaler on train only and reporting class-1 metrics.

---

## 🧰 CREW & EQUIPMENT (Tools)

`Python 3` · `TensorFlow/Keras` · `scikit-learn` · `pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `SciPy` · `Jupyter Notebook`

---

## 📦 BLACK BOX RECORDER (Reproducibility)

| Item | Value |
|---|---|
| Random seed | `42` |
| Split | 80 / 20, stratified |
| Scaler fit on | training set only |
| Architecture | `[128, 64]` + 1 sigmoid |
| Rule | Only **one** parameter changes per experiment |

---

## 🔥 IGNITION SEQUENCE (How to Run)

```bash
pip install -r requirements.txt
# place adult.csv in the project folder
jupyter notebook DL_PR2.ipynb
```

📄 Rendered notebook: [`DL_PR2.html`](DL_PR2.html)

```text
T-10 ... data loaded
T-05 ... features encoded
T-03 ... scaler fitted (train only)
T-01 ... build_ann() armed
T-00 ... 🚀 LIFTOFF
```

---

## 🗂️ SHIP BLUEPRINT (Repo layout)

```text
.
├── adult.csv                 # (you download this)
├── DL_PR2.ipynb              # the notebook
├── DL_PR2.html               # rendered flight log
├── requirements.txt
├── README.md
└── assets/
    ├── mission_header.svg
    └── plots/                # all telemetry images
```

---

<p align="center">
  <b>👨‍🚀 Mission Commander: Mayur Makwana</b><br>
  <sub>Deep Learning · Practical 2 · ANN Design Choices</sub><br><br>
  <i>"In imbalanced data, the loudest number is rarely the truest one."</i>
</p>
