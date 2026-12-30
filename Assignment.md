# Assignment 2 · Language model training

**Hariharan J R** · Skill Nexis · Generative AI & LLM Development · Week 2

**Question.** Can a model that sees just one letter at a time learn useful spelling patterns? After training, the probability of `u` after `q` rose from **3.70% to 96.00%**. Validation loss also fell on names excluded from training.

[Notebook](Character_Level_Name_Generator.ipynb) · [Saved model](model/bigram.json) · [Loss history](results/losses.csv) · [Ten generated samples](results/samples.csv)

## 1. Dataset

The [1990 U.S. Census name files](https://www.census.gov/topics/population/genealogy/data/1990_census/1990_census_namefiles.html) provide aggregate spelling and frequency data. The [names 0.3.0 distribution](https://pypi.org/project/names/0.3.0/) identifies both first-name tables as public domain. The notebook reads only data from the archive.

| Preparation step | Result |
| --- | ---: |
| Extract the first column from `dist.female.first` | 4,275 rows |
| Extract the first column from `dist.male.first` | 1,219 rows |
| Combine the two lists in [first_names.txt](data/first_names.txt) | 5,494 rows |
| Lowercase, retain letters and remove duplicate spellings | 5,163 unique names |

Each spelling counts once. A common name and a rare name of the same length contribute equally many training pairs. This dataset reflects one historical U.S. sample. Its spelling patterns may transfer poorly to other languages, scripts or time periods.

## 2. Character vocabulary

After splitting whole names, the training set supplied all 26 lowercase English letters. A dot marks the start and end of each name. Sorting the letters and putting the dot first gives these 27 tokens.

```text
.abcdefghijklmnopqrstuvwxyz
```

Token `.` has ID 0, `a` has ID 1 and `z` has ID 26. The same order is stored in the saved model.

## 3. Encoding and decoding

A dictionary maps each character to its integer ID. Decoding reads the character at each ID in the vocabulary. The notebook checks that every cleaned name survives the round trip.

| Stage | Example |
| --- | --- |
| Add boundaries | `.anna.` |
| Encode | `[0, 1, 14, 14, 1, 0]` |
| Next-token pairs | `.→a`, `a→n`, `n→n`, `n→a`, `a→.` |
| Decode | `.anna.` |

The two occurrences of `n` have different successors. This is why each row of the model needs a probability distribution over the next character.

## 4. Training and validation split

The notebook sorts the unique names, shuffles with NumPy seed 42 and uses the first 90% rounded down for training. It checks that the two name sets have no overlap. Each name of length *L* contributes *L + 1* pairs, including its final transition to the stop token.

| Split | Unique names | Character pairs | Use |
| --- | ---: | ---: | --- |
| Training | 4,646 | 32,499 | Build the vocabulary and update scores |
| Validation | 517 | 3,623 | Measure loss on held-out names |

## 5. Bigram training and evaluation

The model has **729 scores**. Row *i* contains the scores for the next character after token *i*. Applying softmax to each row gives a transition matrix *P*. All scores start at zero, so the baseline predicts each token with probability 1/27.

For pair counts $C_{ij}$ and total pairs $N$, mean cross-entropy is

$$L = -\frac{1}{N}\sum_{i,j} C_{ij}\ln P_{ij}.$$

The gradient for score $(i,j)$ equals the expected count of that pair minus its observed count, divided by $N$. Each of 500 full-batch updates subtracts 50 times this gradient. Every update uses only the training table. The loss calculation uses the full probability distribution, including the stop token.

| Epoch | Training loss | Validation loss |
| ---: | ---: | ---: |
| 0 | 3.295837 | 3.295837 |
| 10 | 2.514476 | 2.498477 |
| 50 | 2.378935 | 2.361440 |
| 100 | 2.358055 | 2.342040 |
| 250 | 2.345319 | 2.330951 |
| 500 | **2.341097** | **2.327659** |

![Loss in nats per next token, showing the first 50 updates and a closer view of the remaining 450.](results/loss_curve.png)

**Interpretation.** Most of the improvement came in the first 50 updates. Validation perplexity, calculated as the exponential of the loss, fell from 27.00 to 10.25. Validation loss finished slightly lower than training loss. The particular held-out names may contain easier transitions. A different split could change that small gap.

The [JSON model](model/bigram.json) stores the vocabulary and the final normalized probabilities. Saving and reloading it preserved all 729 values exactly.

## 6. Generated text before and after training

The two columns use the same prompts, seeds and length limits. Each row records one draw from each model. Capitalization is for display. The generator requires at least four letters and at least one new character, then stops on a dot or at ten letters. The ten-letter limit can cut off a longer pattern.

| Starter | Seed | Untrained | Trained |
| --- | ---: | --- | --- |
| Ha | 42 | Haqagfsrxb | Hara |
| An | 43 | Anbsclrulm | Anarainjel |
| Ma | 44 | Makowdf | Manesa |
| K | 45 | Khmcia | Kana |
| Q | 46 | Qxkpwfmoy | Quinnalit |
| Ro | 47 | Rojllimjak | Ronelele |
| Ni | 48 | Niodshyetd | Nimanatara |
| El | 49 | Elbkbtmaas | Elan |
| S | 50 | Smgqflzbhr | Sharely |
| Jo | 51 | Jogndvfnyj | Joliardete |

The training table contains **50 occurrences of `qu` in 51 transitions out of `q`**. The model picked up that pattern in `Quinnalit`. It also produced `Ronelele`, where `le` repeats. A high-probability pair can occur repeatedly even when the whole name sounds unusual. None of these ten trained outputs matched a spelling in this dataset. Some may still be real names elsewhere.

## Mini Project 2 · Character-level text generator

The [generator](generate.py) reads the saved model, keeps the supplied starter, looks up the last character's row and samples the next character. To reproduce the first result, run `python generate.py Ha --seed 42 --count 1`. Change the prefix or seed to explore other completions.

**What would self-attention add?** With seed 42, `Ha` produced `Hara` and `Ma` produced `Mara`. Both prefixes end in `a`, so the bigram model uses exactly the same probability row. With the same length rules and random draws, both get the suffix `ra`. Causal self-attention could also use the earlier `H` or `M` when predicting the next letter. That extra context could distinguish the prefixes. The trained model here uses one character of context.
