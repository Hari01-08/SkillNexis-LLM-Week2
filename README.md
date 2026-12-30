# Character-level name generator

**Hariharan J R** · Skill Nexis · Generative AI & LLM Development · Week 2

With the starter **Ha** and seed **42**, the untrained model produced `Haqagfsrxb`. After training, the same starter and seed produced **Hara**. The difference comes from a 27 × 27 table that learns which characters tend to follow each other.

[Open in Google Colab](https://colab.research.google.com/github/Hari01-08/SkillNexis-LLM-Week2/blob/main/Character_Level_Name_Generator.ipynb) · [Read Assignment 2](Assignment.md) · [View the executed notebook](Character_Level_Name_Generator.ipynb)

## Mini Project 2

Try a letter such as `Q` or a longer starter such as `Ha`. The generator keeps the starter and chooses each new character from the probabilities for the previous letter.

| Starter | Before training | After training |
| --- | --- | --- |
| Ha | Haqagfsrxb | **Hara** |
| Ma | Makowdf | **Manesa** |
| Q | Qxkpwfmoy | **Quinnalit** |
| Ro | Rojllimjak | **Ronelele** |

[All ten comparisons with seeds](results/samples.csv) · [Saved model](model/bigram.json) · [Python generator](generate.py)

## Training results

The model trained on **4,646** unique names. A separate **517** names were held out to measure how well it predicts unseen spellings. Validation loss fell **29.4%** over 500 updates. Loss is measured in nats per next character, including the end marker.

| Checkpoint | Training loss | Validation loss |
| --- | ---: | ---: |
| Before training | 3.2958 | 3.2958 |
| Epoch 50 | 2.3789 | 2.3614 |
| Epoch 500 | 2.3411 | 2.3277 |

![Training and validation loss both decline quickly and then flatten. The right panel shows epochs 50 to 500 on a finer scale.](results/loss_curve.png)

[Full loss history](results/losses.csv) · [Input data](data/first_names.txt) · [Data source and limitations](Assignment.md#1-dataset)

## Run in Colab

1. Open the [training notebook](https://colab.research.google.com/github/Hari01-08/SkillNexis-LLM-Week2/blob/main/Character_Level_Name_Generator.ipynb) and choose **Runtime → Run all**. A CPU is sufficient.
2. Find **Try your own starter** near the end. Change `starter` and run that cell again.
3. In the Files panel, open `model` for the JSON model or `results` for the loss history, plot and samples.

When run by itself, the notebook fetches a small archive from PyPI and verifies its checksum before reading the two first-name files. With the repository data in place, training works offline. No API key is required.

## Run locally

From the repository folder, try the saved model with Python 3. It needs only the standard library.

```bash
python generate.py Ha --count 3 --seed 42
```

Expected output

```text
Hara
Haciainjel
Hanesa
```

To retrain the model, use a fresh Python environment and run the notebook from the top.

```bash
python -m pip install -r requirements.txt jupyterlab
python -m jupyter lab Character_Level_Name_Generator.ipynb
```

Run `python -m unittest -v` to check the model, split, losses and samples. The saved run used Python 3.12, NumPy 2.3.5 and Matplotlib 3.10.8.
