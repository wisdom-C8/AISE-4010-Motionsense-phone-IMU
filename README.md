# AISE 4010 — Smartphone Human Activity Recognition

**Group 8 | Deep Learning for Time Series | Fall 2026**

Classifies six human activities from smartphone IMU data (MotionSense) using causal 100-sample windows (~2 s at 50 Hz). Traditional baselines and deep learning models (MLP, 1D CNN, RNN, LSTM, GRU, TCN, Transformer) are compared under one subject-level evaluation protocol, and the selected model is exported for TensorRT edge deployment.

## Results

The final model was selected by **minimum validation cross-entropy loss** and locked before the final test set was evaluated.

| | |
| --- | --- |
| Selected model | **LSTM (tuned)** — 2 layers, hidden 64, dropout 0.2, lr 0.003 |
| Trainable parameters | 53,638 |
| Validation loss / accuracy / macro-F1 | 0.2179 / 94.28% / 92.39% |
| **Final test accuracy** | **90.81%** (95% bootstrap CI 83.79–96.84%) |
| **Final test macro-F1** | **89.28%** (95% bootstrap CI 81.69–95.94%) |
| Best traditional baseline (random forest) | 89.21% accuracy / 88.75% macro-F1 |
| Inference time | 0.0076 ms/window (GPU, batched) |
| Smoke test | Passed |

The untuned LSTM reached a higher final-test macro-F1 (92.28%), but the finalist was kept unchanged so the test set was never used for selection. Full comparison tables, HPO effectiveness, frequency-domain, failure-regime, robustness and subject-wise uncertainty analyses are in the notebook.

## Repository Structure

```text
.
├── AISE4010_Project_Group8.ipynb     # Main notebook: data, all models, HPO, final evaluation, analysis
├── TensorRT_Edge_Deployment.ipynb    # Optional Jetson bonus: exports the locked model and builds edge_deploy/
├── plots.ipynb                       # Supplementary exploratory analysis (see note below)
├── data/README.md                    # Dataset description and download instructions
├── models/stage3/
│   ├── neural_models.pt              # Saved checkpoints of all neural models + locked finalist
│   └── smoke_test.pt                 # Smoke-test fixture (32 windows + reference outputs)
├── edge_deploy/                      # Self-contained bundle for an NVIDIA Jetson / edge GPU
│   ├── model_def.py, model_weights.pt, model.onnx, sample_windows.npz
│   └── setup_env.sh, compile_trt.py, infer.py
└── requirements.txt
```

`AISE4010_Project_Group8.ipynb` is the single authoritative notebook: every graded model, result, table and figure comes from it. `plots.ipynb` is a supplementary exploration notebook used early in the project to inspect the raw signals (ACF/PACF, seasonal differencing, per-activity signatures). It is not part of the run order or the reported results. To use it, change the settings in its **Inputs** cell and run all cells.

## Dataset

The [MotionSense dataset](https://github.com/mmalekzadeh/motion-sense) contains 12 sensor channels (attitude, gravity, rotation rate, user acceleration) sampled at 50 Hz from 24 subjects performing six activities: walking downstairs (`dws`), jogging (`jog`), sitting (`sit`), standing (`std`), walking upstairs (`ups`) and walking (`wlk`). Each subject has 15 recordings (360 total).

Splits are by subject, so no person appears in more than one split:

| Split | Subject IDs | Recordings |
| --- | --- | ---: |
| Training | 1–13 | 195 |
| Validation | 14–17 | 60 |
| Pseudo-test | 18–19 | 30 |
| Final test | 20–24 | 75 |

See [data/README.md](data/README.md) for details.

## Setup

```bash
git clone https://github.com/wisdom-C8/AISE-4010-Motionsense-phone-IMU.git
cd AISE-4010-Motionsense-phone-IMU
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install a PyTorch build that matches your hardware (see [pytorch.org](https://pytorch.org/get-started/locally/)). The notebook automatically uses CUDA, Apple MPS or CPU.

### Data placement

The raw data is not committed. Download [`A_DeviceMotion_data.zip`](https://raw.githubusercontent.com/mmalekzadeh/motion-sense/master/data/A_DeviceMotion_data.zip) from the official MotionSense repository and extract it so that the repository root contains `A_DeviceMotion_data/` directly:

```text
A_DeviceMotion_data/
    dws_1/
        sub_1.csv
        sub_2.csv
        ...
    jog_9/
    ...
```

There should be 15 trial folders and 360 CSV files, with no extra nested `A_DeviceMotion_data/` folder. The notebook generates the subject splits (`A_DeviceMotion_data_split/`) itself; the archive, extracted data and generated splits are all git-ignored.

## Running the Notebook

Open `AISE4010_Project_Group8.ipynb`, select the `.venv` kernel, restart it, and run all cells top to bottom from the repository root. The notebook runs in this order:

1. Imports, helpers, subject-level splitting and data loading
2. Causal windowing, training-set normalization, exploratory and stationarity analysis
3. Traditional baselines (dummy, logistic regression, random forest)
4. MLP and 1D CNN, with grid search
5. RNN, LSTM, GRU and TCN; grid search on the best sequence model
6. Transformer encoder, with grid search
7. Pseudo-test results and computational cost
8. Final model selection (validation loss), checkpointing and reload verification
9. Final test-set evaluation and model comparison
10. Frequency-domain, failure-regime, robustness and subject-wise uncertainty analysis
11. Environment and Git recording, smoke test
12. Conclusions and limitations

All hyperparameter selection uses the validation set only; the final test subjects (20–24) are evaluated once, after the finalist is locked.

**Smoke test (no retraining).** To verify the saved model without retraining, run the imports, model definitions, checkpoint-reload utilities and the cells under *Reproducibility and Smoke Testing*. It reloads the finalist from `models/stage3/neural_models.pt` on the CPU, checks the checkpoint hash, and reproduces the reference logits and predictions stored in `models/stage3/smoke_test.pt`.

## Expected Runtime

Measured on the tested environment below, model training and grid searches take about **80 minutes** in total (Transformer grid search 3,162 s, LSTM 629 s, CNN 329 s, MLP 197 s, plus ~6 minutes of single-model training). With data loading, windowing and the analysis sections, plan for roughly **1.5 hours** for a full top-to-bottom run on a comparable GPU; a CPU-only run is much slower. The smoke test alone takes under a second.

**Tested environment:** Windows 11, Python 3.12.14, PyTorch 2.14.0 (CUDA 13.0), NVIDIA GeForce RTX 4070 Laptop GPU (8 GB), random seed 42 (full list in Table S3-14 of the notebook). Small numerical differences across hardware and library versions are expected.

## Edge Deployment (TensorRT)

`TensorRT_Edge_Deployment.ipynb` reads the locked finalist from `models/stage3/neural_models.pt`, exports it to ONNX, and writes the self-contained `edge_deploy/` folder (and zips it as `edge_deploy.zip` for upload). On the NVIDIA device:

```bash
cd edge_deploy
bash setup_env.sh --trt --torch  # one-time: creates ~/trt-venv with only the chosen backends (--trt / --onnx / --torch)
source ~/trt-venv/bin/activate
python compile_trt.py            # model.onnx -> model.engine (built on the device)
python infer.py --torch --trt    # accuracy, macro-F1, latency and agreement on 2,000 test windows
```

The TensorRT engine is tied to the device's GPU and TensorRT version, so only the ONNX file is shipped and the engine is compiled on the target. See the notebook's last section for upload and troubleshooting notes.

## Final Commit

- Repository: https://github.com/wisdom-C8/AISE-4010-Motionsense-phone-IMU
- Final submission: latest commit on `main` (identical to `stage-3`); the submitted hash is reported with the course submission.
- Notebook results were produced at commit `97191283a57220fbe708758ca645406338a08435` on `stage-3` (recorded in Table S3-15). Later commits did not change any code cell of the main notebook; they updated documentation, markdown text and the edge-deployment files.

## Contributors

Wisdom Chen (wisdom-C8), Andrew Liang (aliang63) and Jamison (jchan963 / Jams4757). Some of Wisdom Chen's commits were made with the claude-flow (ruvnet) AI tool and include a `Co-Authored-By: claude-flow <ruv@ruv.net>` line, so GitHub may show *ruvnet* as a contributor. ruvnet is a tool, not a group member.

## References

- M. Malekzadeh, R. G. Clegg, A. Cavallaro and H. Haddadi, "Mobile Sensor Data Anonymization," in *Proc. International Conference on Internet of Things Design and Implementation (IoTDI)*, 2019. Dataset: https://github.com/mmalekzadeh/motion-sense
- Libraries: NumPy, pandas, SciPy, Matplotlib, scikit-learn, statsmodels, PyTorch, ONNX / ONNX Runtime, NVIDIA TensorRT.

## AI Disclosure

In line with the course policy on generative-AI tools, the group discloses the following use of AI assistance:

- **Claude Code with claude-flow (ruvnet)** helped write and commit some of the notebook code. Those commits carry a `Co-Authored-By: claude-flow <ruv@ruv.net>` line in the Git history.
- **Claude Code** also helped with final repository clean-up: merging branches, removing stale files, and writing this README and `data/README.md`.

All modelling decisions, experiments and results were directed, run and checked by the group. Every member reviewed the AI-assisted work and can explain it.
