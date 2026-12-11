<p align="center">
  <img src="assets/console_header.svg" alt="Adult Income Classification with ANNs" width="100%" />
</p>

<p align="center">
  <a href="https://drive.google.com/file/d/1GKuCdJ1lyx-Z-PKlwPXFPha1Jwydqzpb/view?usp=drive_link"><b>🎥 &nbsp;WATCH VIDEO WALKTHROUGH</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="DL_PR1.html"><b>📄 &nbsp;RENDERED NOTEBOOK (HTML)</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="DL_PR1.ipynb"><b>📓 &nbsp;NOTEBOOK</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python_3-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" />
</p>

---

## 🎛️ CONSOLE SPECS

```text
┌──────────────────────────────────────────────────────────────┐
│  TASK        Predict whether income is > 50K per year        │
│  DATASET     Adult Income (Census), 48,842 records           │
│  FEATURES    80 (after one-hot encoding)                     │
│  CLASSES     ~75% <=50K  /  ~25% >50K  (imbalanced)          │
│  MODEL       ANN: [128, 64] hidden + 1 sigmoid output        │
│  FRAMEWORK   TensorFlow / Keras                              │
│  METHOD      One reusable build_ann(), one knob at a time    │
└──────────────────────────────────────────────────────────────┘
```

A controlled study of how **six design choices** affect an Artificial Neural Network predicting whether a person earns **>50K per year**. Every experiment calls one reusable function, `build_ann()`, and changes **one parameter at a time**.

---

## 🎚️ THE SIX CHANNELS (Topics Covered)

| Channel | Topic | Summary |
|:-:|---|---|
| **CH 1** | 🔥 **Activation functions** | ReLU, tanh, sigmoid and ELU compared. ReLU can suffer dead neurons (gradient 0 for x<0), while sigmoid has σ'(x) ≤ 0.25, causing vanishing gradients. |
| **CH 2** | 🎲 **Weight initialisation** | Glorot, He and zeros compared. Zeros cause the symmetry problem; He uses Var = 2/fan_in for ReLU, Glorot uses 2/(fan_in+fan_out). |
| **CH 3** | 📉 **Loss functions** | BCE vs MSE, weighted BCE and Focal Loss. BCE has gradient (p − y) with no saturation term; weighting and focal loss raise minority-class recall. |
| **CH 4** | 📏 **Batch Normalisation** | Normalises pre-activations per batch with learnable γ and β, using running statistics at inference. Tested before vs after activation. |
| **CH 5** | 🚀 **Optimisers** | SGD, SGD+momentum, RMSprop and Adam, plus a learning-rate sensitivity study. Adam adapts step size per parameter. |
| **CH 6** | 🎯 **Imbalanced classification metrics** | Accuracy is misleading with 75/25 classes, so Precision, Recall, F1 (class 1) and ROC-AUC are reported. |

---

## 🗃️ DATASET

- **Adult Income (Census Income)**, 48,842 records, 15 columns
- Kaggle (cleaned version used here): [wenruliu/adult-income-dataset](https://www.kaggle.com/datasets/wenruliu/adult-income-dataset)
- Original source (UCI): [archive.ics.uci.edu/dataset/2/adult](https://archive.ics.uci.edu/dataset/2/adult)
- Download `adult.csv` and place it in the project root before running the notebook.
- **Target:** `income` (1 = >50K, 0 = ≤50K), about 25% positive, so the classes are imbalanced.

---

## 🔌 SIGNAL FLOW (Preprocessing)

```text
  adult.csv
      ↓
  ① MISSING VALUES
     '?' → NaN in workclass, occupation, native-country,
     then rows dropped (~7%). Imputing would push all missing
     rows into the most common category.
      ↓
  ② DROPPED COLUMNS
     fnlwgt (census sampling weight) and education
     (kept the numeric educational-num)
      ↓
  ③ ONE-HOT ENCODING
     pd.get_dummies(drop_first=True) → 80 features
      ↓
  ④ SCALING
     StandardScaler on the 5 numeric columns only (not the
     binary OHE columns), fitted on the training set only
     to avoid leakage
      ↓
  ⑤ SPLIT
     80/20 · random_state=42 · stratify=y
```

---

## 🧩 THE MASTER CONTROL: `build_ann()`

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

---

## 📊 RESULTS PLOTS

<table>
<tr>
<td width="50%" align="center">
  <img src="assets/plots/eda_class_balance.png" alt="class balance" /><br>
  <sub><b>Class balance</b> · about 75% ≤50K vs 25% >50K</sub>
</td>
<td width="50%" align="center">
  <img src="assets/plots/activation_comparison.png" alt="activations" /><br>
  <sub><b>Activation comparison</b> · training vs validation accuracy for ReLU, tanh, sigmoid, ELU</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
  <img src="assets/plots/initialiser_convergence.png" alt="initialisers" /><br>
  <sub><b>Initialiser convergence</b> · zeros stays at the majority-class rate</sub>
</td>
<td width="50%" align="center">
  <img src="assets/plots/weight_distributions.png" alt="weights" /><br>
  <sub><b>Weight distributions</b> · He normal and Glorot uniform, before vs after training</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
  <img src="assets/plots/loss_f1_comparison.png" alt="loss" /><br>
  <sub><b>Loss comparison</b> · validation F1 for BCE vs MSE (class 1)</sub>
</td>
<td width="50%" align="center">
  <img src="assets/plots/batchnorm_dynamics.png" alt="batchnorm" /><br>
  <sub><b>BatchNorm dynamics</b> · loss and accuracy with and without BatchNorm</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
  <img src="assets/plots/optimiser_convergence.png" alt="optimisers" /><br>
  <sub><b>Optimiser convergence</b> · validation accuracy for 5 optimisers</sub>
</td>
<td width="50%" align="center">
  <img src="assets/plots/roc_curves.png" alt="roc" /><br>
  <sub><b>ROC curves</b> · baseline vs weighted BCE vs final model</sub>
</td>
</tr>
</table>

---

## 🏁 FULL RESULTS (test set)

<!-- Paste the output of df_results.round(4).to_markdown(index=False) here -->

<p align="center">
  <img src="assets/plots/results_table.png" alt="results table" width="100%" />
</p>

> [!NOTE]
> **Key findings**
>
> - **Class weighting had the biggest effect on minority-class performance.** Weighted BCE raised Recall for the >50K class from [0.__] to [0.__] (F1: [0.__] → [0.__]), at the cost of some Precision, because it makes the model pay more for missing high earners.
> - **Activation, initialiser, BatchNorm and optimiser made little difference to final F1** (all within about [0.0_] of each other). On this small network with standardised inputs they mainly changed convergence speed and stability, not the final result. The one clear failure was **zeros initialisation**, which stayed at the ~75% majority-class rate.
> - **MSE** performed [slightly worse / similar] to BCE, and **Focal Loss** [did / did not] beat weighted BCE here, since the imbalance is only about 3:1. The final combined model reached **F1 = [0.__] and ROC-AUC = [0.__]**.Key findings:** *add 2–3 lines here, e.g. which technique raised minority-class F1 most, and which settings made little difference.*

---

## 🧰 TOOLS & LIBRARIES

`Python 3` · `TensorFlow/Keras` · `scikit-learn` · `pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `SciPy` · `Jupyter Notebook`

---

## ▶️ HOW TO RUN

```bash
pip install -r requirements.txt
# place adult.csv in the project folder
jupyter notebook DL_PR2.ipynb
```

📄 Rendered notebook: [`DL_PR1.html`](DL_PR1.html)

---

<p align="center">
  <b>✍️ Mayur Makwana</b><br>
  <sub>Deep Learning · Practical 2 · ANN Design Choices</sub>
</p>
