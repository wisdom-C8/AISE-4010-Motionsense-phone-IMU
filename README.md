# AISE 4010 — Smartphone Human Activity Recognition

**Group 8 | Deep Learning for Time Series | Fall 2026**

## 1. Problem

The objective is to classify six human activities from smartphone sensor measurements using the MotionSense dataset. Traditional machine learning baselines and deep learning models are compared using the same subject-level evaluation protocol. Each prediction uses a causal window of 100 samples (approximately two seconds).

## 2. Dataset and Source

The [MotionSense dataset](https://github.com/mmalekzadeh/motion-sense) contains 12 sensor channels sampled at 50 Hz from 24 subjects performing six activities: walking downstairs, jogging, sitting, standing, walking upstairs and walking. Each subject has 15 recordings, for an expected total of 360 recordings.

[Download A_DeviceMotion_data.zip](https://raw.githubusercontent.com/mmalekzadeh/motion-sense/master/data/A_DeviceMotion_data.zip).

| Split | Subject IDs | Expected recordings |
| --- | --- | ---: |
| Training | 1–13 | 195 |
| Validation | 14–17 | 60 |
| Pseudo-test | 18–19 | 30 |
| Final test | 20–24 | 75 |

The final test subjects are reserved for evaluation after model selection and checkpointing.

## 3. Setup

Clone the repository and open its root directory in VS Code or a terminal. During Stage 3 development, use the `stage-3` branch; for final reproduction, use the exact submitted commit specified below.

On Windows (PowerShell):

```powershell
git clone <repository-url>
cd <repository-directory>
git switch stage-3
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate` instead.

The notebook uses NumPy, pandas, SciPy, Matplotlib, scikit-learn, statsmodels and PyTorch. Jupyter/IPython kernel support is also required. The final `requirements.txt` should specify tested dependency versions, including a PyTorch build appropriate for the selected hardware. The notebook automatically selects CUDA, Apple MPS or CPU depending on availability.

Open `AISE4010_Project_Group8.ipynb` and select the Python kernel associated with `.venv`. Run the notebook from the repository root so that relative paths resolve correctly.

## 4. Data Placement and Download

1. Download the MotionSense archive using the download link above.
2. Extract the archive so that the repository root contains `A_DeviceMotion_data/` directly.
3. Verify that the trial folders contain the individual subject CSV files, as illustrated below.

```text
A_DeviceMotion_data/
    dws_1/
        sub_1.csv
        sub_2.csv
        ...
    jog_9/
        sub_1.csv
        ...
    ...
```

The expected structure contains 15 trial directories and 360 CSV recordings. Avoid adding an extra nested `A_DeviceMotion_data` directory. The notebook generates the outer and inner subject splits automatically. See `data/README.md` for additional data instructions.

Do not commit the full raw dataset, generated splits or local caches to the repository.

## 5. Exact Run Order

For a full reproduction, restart the notebook kernel and execute cells from top to bottom. Do not skip earlier dependencies or evaluate the final test set before locking the finalist.

1. Import libraries and define splitting and grid-search helpers.
2. Generate dataset splits and load training, validation and pseudo-test recordings.
3. Configure classification, generate causal windows, fit training normalization statistics and perform exploratory/stationarity analysis.
4. Fit traditional baselines.
5. Define neural training utilities; train MLP and CNN models; run MLP/CNN grid searches.
6. Train RNN, LSTM, GRU and TCN models; tune the best sequence model using validation loss.
7. Define and train the Transformer; run its 16-configuration grid search.
8. Review pseudo-test results and computational cost.
9. Select the final neural model using validation loss.
10. Save and reload neural network checkpoints and verify preprocessing consistency.
11. Evaluate the locked finalist and other retained models on the final test subjects; generate the final comparison table.
12. Perform frequency-domain, failure regime, robustness and subject-wise uncertainty analyses.
13. Record environment and Git information; generate the smoke test fixture and execute the smoke test.
14. Review consolidated results, limitations and conclusions.

Save the executed notebook with all relevant figure and table outputs visible.

## 6. Expected Runtime

Full notebook runtime: **Pending measurement after successful execution.**

Hardware (CPU, GPU, RAM) and Python/PyTorch versions: **Pending confirmation on the machine used for the final run.** Runtime depends on hardware, hyperparameter search and early stopping.

## 7. Final Commit

- Repository URL: `<https://github.com/wisdom-C8/AISE-4010-Motionsense-phone-IMU.git>`
- Development branch: `stage-3`
- Evaluated code revision: `<insert verified commit hash>`
- Final submission commit: pending final notebook execution and documentation updates.

