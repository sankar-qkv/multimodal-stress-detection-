# Sensor Failure in Wearable Stress Detection: Evaluating Missing-Modality Robustness

[![Paper](https://img.shields.io/badge/Paper-Sensing%20and%20Bio--Sensing%20Research-blue)](https://doi.org/10.1016/j.sbsr.2026.101102)
[![Results data](https://img.shields.io/badge/Results-10.5281%2Fzenodo.23225849-blue)](https://doi.org/10.5281/zenodo.23225849)
![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C)

Code and results for the paper published in *Sensing and Bio-Sensing Research* 54 (2026) 101102.

Wearable stress detectors are usually tested with every sensor working. This project asks what happens when sensors fail. We train models on four chest-worn signals from WESAD (ECG, EDA, respiration, skin temperature), then remove or corrupt signals at inference time, without retraining, and measure how much performance is lost.

## Key findings

- **ECG matters most.** Removing it lowers Macro-F1 by 10.51% (p = 0.0136). It is the only single-sensor loss with a statistically significant effect.
- **Respiration matters least.** Removing it costs 1.07% (not significant).
- **A badly corrupted ECG is worse than a missing one.** The Robustness Score is 0.803 with 0 dB noise on ECG and 0.895 with ECG removed, which suggests detecting and masking poor-quality ECG.
- **Neither mitigation we tried removes the dependence on ECG.** Modality-dropout training gives a small, non-significant gain (0.879 to 0.897, p = 0.27), and a Transformer shows no consistent robustness advantage.

## Contents

[Results](#results) · [Method](#method) · [Repository structure](#repository-structure) · [Setup](#setup) · [Reproducing the results](#reproducing-the-results) · [Limitations](#limitations) · [Citation](#citation)

## Results

All values are mean ± sample standard deviation over 15 Leave-One-Subject-Out (LOSO) folds. Macro-F1 is the primary metric because about 70% of windows are non-stress.

### All sensors available

| Model | Accuracy | Macro-F1 | AUROC |
|---|---:|---:|---:|
| **CNN-LSTM** | 0.897 ± 0.094 | **0.879 ± 0.105** | 0.948 |
| SVM (11 handcrafted features) | 0.895 ± 0.063 | 0.875 ± 0.077 | 0.972 |
| Transformer | 0.896 ± 0.090 | 0.862 ± 0.131 | 0.966 |
| Random Forest | 0.881 ± 0.076 | 0.855 ± 0.098 | 0.957 |
| CNN | 0.893 ± 0.086 | 0.849 ± 0.149 | 0.971 |
| XGBoost | 0.882 ± 0.073 | 0.847 ± 0.109 | 0.972 |

The CNN-LSTM leads the SVM by only 0.004 Macro-F1, and the SVM has the higher AUROC. The robustness experiments use the CNN-LSTM because it has the best full-modality Macro-F1.

### One sensor missing (CNN-LSTM)

The Robustness Score is `RS = Macro-F1 with sensors missing / Macro-F1 with all sensors`, computed per subject and then averaged. A score of 1.0 means no degradation.

| Removed sensor | Macro-F1 | RS | Mean drop (95% CI) | p (paired t-test) |
|---|---:|---:|---:|---:|
| None | 0.879 ± 0.105 | 1.000 | – | – |
| **ECG** | 0.780 ± 0.133 | **0.895 ± 0.161** | 10.51% ± 8.16 | **0.0136** |
| Temperature | 0.841 ± 0.155 | 0.952 ± 0.102 | 4.76% ± 5.15 | 0.1054 |
| EDA | 0.850 ± 0.135 | 0.967 ± 0.092 | 3.34% ± 4.64 | 0.1822 |
| Respiration | 0.870 ± 0.118 | 0.989 ± 0.053 | 1.07% ± 2.70 | 0.4213 |

<p align="center">
  <img src="results/figures/fig2_modality_importance.png" width="560" alt="Bar chart of mean relative Macro-F1 drop in percent: ECG 10.51, EDA 3.34, respiration 1.07, temperature 4.76">
</p>

### Several sensors missing (CNN-LSTM)

| Scenario | Macro-F1 | RS |
|---|---:|---:|
| No respiration, no temperature | 0.828 ± 0.162 | 0.940 ± 0.130 |
| No EDA, no respiration | 0.818 ± 0.169 | 0.928 ± 0.144 |
| No ECG, no respiration | 0.760 ± 0.147 | 0.876 ± 0.193 |
| No EDA, no temperature | 0.772 ± 0.221 | 0.869 ± 0.198 |
| No ECG, no temperature | 0.730 ± 0.174 | 0.843 ± 0.231 |
| No ECG, no EDA | 0.729 ± 0.166 | 0.840 ± 0.212 |
| Only temperature | 0.725 ± 0.195 | 0.837 ± 0.249 |
| Only EDA | 0.725 ± 0.208 | 0.833 ± 0.245 |
| Only ECG | 0.731 ± 0.237 | 0.824 ± 0.222 |
| Only respiration | 0.628 ± 0.154 | 0.721 ± 0.180 |

### Noisy or partly missing signals (CNN-LSTM)

RS when one signal is corrupted, averaged over five random draws per subject:

| Corrupted signal | Noise 20 dB | Noise 10 dB | Noise 0 dB | 25% of window lost | 50% of window lost |
|---|---:|---:|---:|---:|---:|
| **ECG** | 0.998 | 0.955 | **0.803** | 0.935 | 0.910 |
| EDA | 0.999 | 0.993 | 0.984 | 0.997 | 0.993 |
| Respiration | 1.001 | 1.006 | 0.990 | 0.997 | 0.992 |
| Temperature | 1.000 | 0.997 | 1.000 | 0.999 | 0.999 |

### Alternative models under sensor loss

Macro-F1 with one sensor missing:

| Scenario | CNN-LSTM | CNN-LSTM + modality dropout | Transformer |
|---|---:|---:|---:|
| All sensors | 0.879 | 0.897 | 0.862 |
| No ECG | 0.780 | 0.804 | 0.859 |
| No EDA | 0.850 | 0.851 | 0.749 |
| No respiration | 0.870 | 0.889 | 0.847 |
| No temperature | 0.841 | 0.863 | 0.822 |

The Transformer copes better without ECG but worse without EDA. None of the differences between it and the CNN-LSTM across the 14 dropout scenarios survives Bonferroni correction.

## Method

```mermaid
flowchart LR
    A[WESAD chest signals<br/>700 Hz] --> B[Filter and z-score<br/>per subject]
    B --> C[30 s windows<br/>15 s stride]
    C --> D[11 handcrafted features] --> E[SVM / RF / XGBoost]
    C --> F[Downsample to 100 Hz] --> G[CNN / CNN-LSTM / Transformer]
    E --> H[LOSO evaluation]
    G --> H
    H --> I[Remove or corrupt sensors<br/>at inference]
    I --> J[Robustness Score]
```

### Data and preprocessing

[WESAD](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) has 15 subjects (S2 to S17, without S12). The task is binary: stress (label 2) against baseline and amusement (labels 1 and 3). Only the chest-worn RespiBAN signals are used. They share one 700 Hz clock, so a performance change can be attributed to the missing signal and not to mixing devices.

| Signal | Filter |
|---|---|
| ECG | 4th-order Butterworth band-pass, 0.5–40 Hz |
| EDA | 4th-order Butterworth band-pass, 0.05–5 Hz |
| Respiration | 4th-order Butterworth band-pass, 0.05–1 Hz |
| Temperature | Savitzky-Golay, window 701, order 2 |

Windowing gives 2,187 windows, of which 644 (29.4%) are stress. Each is an array of shape `(4, 21000)`, or `(4, 3000)` after downsampling for the deep models.

### Models

| Model | Input | Architecture | Parameters |
|---|---|---|---:|
| SVM, Random Forest, XGBoost | 11 features | ECG (4), EDA (3), respiration (2), temperature (2) | – |
| CNN | `(4, 3000)` | Three Conv1d blocks per signal, 128-d embeddings | 4,411,714 |
| **CNN-LSTM** | `(4, 3000)` | Two Conv1d blocks and an LSTM per signal, 256-d embeddings | 521,666 |
| Transformer | `(4, 3000)` | Patch embedding and two encoder layers per signal, 256-d embeddings | 506,370 |

<p align="center">
  <img src="results/figures/fig_architecture.png" width="800" alt="Architectures of the CNN and CNN-LSTM, each with one encoder per signal, zeroing of missing embeddings, and a shared classifier">
</p>

Every deep model has a separate encoder for each signal. The four embeddings are concatenated and classified by a fully connected head.

### Simulating sensor failure

- **Missing sensor:** its embedding is replaced with zeros before fusion. Nothing is retrained.
- **Corrupted sensor:** Gaussian noise (20, 10 or 0 dB SNR) is added to the input, or a contiguous 25% or 50% of the window is set to zero.

Masks follow the order ECG, EDA, respiration, temperature:

```python
import torch
from models.cnn_lstm_encoder import MultiModalCNNLSTM

model = MultiModalCNNLSTM().eval()
x = torch.randn(8, 4, 3000)  # (batch, signals, samples)

logits_full = model(x)
logits_no_ecg = model(x, missing_mask=[True, False, False, False])
```

### Training

| Setting | Value |
|---|---|
| Optimizer | Adam, learning rate 1e-3, weight decay 1e-4 |
| Schedule | Cosine annealing |
| Loss | Cross-entropy with inverse-frequency class weights |
| Batch size | 32 |
| Epochs (early-stopping patience) | CNN: 50 (10); CNN-LSTM: 30 (8) |
| Validation subject | S17, or S16 when S17 is the test subject |
| Seed | 42, reset for each fold |
| Hardware | CNN and CNN-LSTM: Intel Core i5-13500H CPU; Transformer and modality-dropout training: GPU |

## Repository structure

```text
.
├── experiments/
│   ├── train_cnn_loso.py               # Dataset, LOSO splits and training loop
│   ├── noise_robustness.py             # Noise and partial signal loss
│   ├── kaggle_modality_dropout.py      # CNN-LSTM trained with modality dropout (GPU)
│   ├── kaggle_transformer.py           # Transformer baseline (GPU)
│   ├── robustness_metric_analysis.py   # Robustness Score and related measures
│   ├── make_architecture_figure.py     # Architecture figure
│   └── make_revision_figures.py        # Sensor-dropout figures
├── models/
│   ├── cnn_encoder.py                  # CNN
│   ├── cnn_lstm_encoder.py             # CNN-LSTM used in the paper
│   └── cnn_lstm_encoder_optimized.py   # Smaller variant, not used for reported results
├── notebooks/                          # Preprocessing, training and analysis
├── results/
│   ├── figures/
│   ├── missing_modality/               # Sensor-dropout and noise results, statistics
│   ├── modality_dropout/               # Modality-dropout training results
│   ├── transformer/                    # Transformer results
│   └── *.csv                           # Per-subject and summary metrics
└── requirements.txt
```

Raw data, processed arrays and model checkpoints are not included. The steps below create the last two.

## Setup

Use Python 3.12.

```bash
git clone https://github.com/sankar-qkv/multimodal-stress-detection-.git
cd multimodal-stress-detection-
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch numpy scipy pandas scikit-learn xgboost neurokit2 matplotlib seaborn tqdm openpyxl jupyterlab
```

`requirements.txt` lists the exact versions from the original Windows environment. It does not include PyTorch, and `pywinpty` in it is Windows-only.

Download [WESAD](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) and arrange it like this:

```text
data/raw/
├── S2/S2.pkl
├── S3/S3.pkl
├── ...
└── S17/S17.pkl
```

## Reproducing the results

Start Jupyter from the repository root, with the root on the Python path so the notebooks can import `models` and `experiments`:

```bash
mkdir -p results/models
PYTHONPATH="$PWD" jupyter lab
```

On Windows PowerShell:

```powershell
mkdir results\models
$env:PYTHONPATH = "$PWD"
jupyter lab
```

Run these notebooks in order:

| Step | Notebook | Output |
|---:|---|---|
| 1 | `batch_preprocessing.ipynb` | 700 Hz windows in `data/processed/` |
| 2 | `cnn_architecture.ipynb` | 100 Hz windows in `data/processed_ds/` |
| 3 | `baseline_training.ipynb` | Handcrafted features; SVM, Random Forest and XGBoost results |
| 4 | `cnn_full_loso_training.ipynb` | CNN checkpoints and results |
| 5 | `cnn_lstm_loso.ipynb` | CNN-LSTM checkpoints and results |
| 6 | `missing_modality.ipynb` | Sensor-dropout results and statistical tests |
| 7 | `final_table.ipynb`, `final_results.ipynb` | Summary tables and figures |

Before running steps 5 and 6 in a fresh kernel, add this cell at the top:

```python
import torch
from models.cnn_lstm_encoder import MultiModalCNNLSTM

device = torch.device("cpu")
```

The CNN took about 2 hours and the CNN-LSTM about 75 minutes for all 15 folds on the CPU above.

### Noise, metric analysis and figures

After step 6, run these from the repository root:

```bash
python -m experiments.noise_robustness
python -m experiments.robustness_metric_analysis
python -m experiments.make_architecture_figure
python -m experiments.make_revision_figures
```

### Transformer and modality-dropout training

`kaggle_transformer.py` and `kaggle_modality_dropout.py` are written as Kaggle notebooks, where each `# %%` block is one cell. Upload a Kaggle dataset with this layout, attach it, turn on a GPU and run the cells in order:

```text
├── processed_ds/                          # Output of step 2
└── baseline/
    ├── single_dropout_all_subjects.csv    # From results/missing_modality/
    └── multi_dropout_all_subjects.csv
```

### Other notebooks

The other notebooks (`initial_eda`, `s2_preprocessing`, `handicraft_feature_extraction`, `cnn_training`, `cnn_lstm_architecture`) record exploration and development, and are not needed to reproduce the results.

## Limitations

- WESAD is a single laboratory dataset with 15 subjects, and results vary widely between them. S9 is the hardest (CNN-LSTM Macro-F1 = 0.631).
- Sensor failures are simulated. Real electrode detachment, saturation or motion artifacts may behave differently.
- Wrist-worn signals are not evaluated.
- The handcrafted models and the plain CNN were not tested under sensor loss.
- Each fold uses one random seed and a fixed validation subject, and hyperparameters were not tuned.

## Citation

```bibtex
@article{pillai2026sensorfailure,
  title   = {Sensor failure in wearable stress detection: evaluating missing-modality robustness},
  author  = {Pillai, Sankar S and Wills, Martin and Prem Sankar, N and Johnvictor, Anita Christaline},
  journal = {Sensing and Bio-Sensing Research},
  volume  = {54},
  pages   = {101102},
  year    = {2026},
  doi     = {10.1016/j.sbsr.2026.101102}
}
```

Please also cite the dataset: P. Schmidt, A. Reiss, R. Duerichen, C. Marberger, K. Van Laerhoven, "Introducing WESAD, a multimodal dataset for wearable stress and affect detection," ICMI 2018, pp. 400–408.

## Authors

- **Sankar S Pillai**, SCOPE, VIT Chennai
- **Martin Wills**, SCOPE, VIT Chennai
- **N Prem Sankar** (corresponding author, premsankar.n@vit.ac.in), CHAIR, SCOPE, VIT Chennai
- **Anita Christaline Johnvictor**, CNI, SCOPE, VIT Chennai

SCOPE: School of Computer Science and Engineering. CHAIR: Centre for Healthcare Advancement Innovation and Research. CNI: Centre for Neuro Informatics.

## Acknowledgements

This research was funded by Vellore Institute of Technology, Chennai. It was carried out at CHAIR as part of the SRIP Program, May to July 2026, under the guidance of Dr. N Prem Sankar.

## License

The paper is open access under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/), and the [results data on Zenodo](https://doi.org/10.5281/zenodo.23225849) is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No license has been specified for the code in this repository. WESAD is subject to its own terms.
