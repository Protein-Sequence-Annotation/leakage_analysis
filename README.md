# Leakage ROC

`plot_roc_curve.py` scores one model and draws one plot. The solid line is family* single overlap. The dashed line is family* double overlap. Run the script once per model. Overlay the tables yourself if you want several models on one figure.

This repository holds the ROC script and the auxiliary files. Protein language-model weights, PSALM weights, and tree weights are on Hugging Face.

Family* means the same Pfam, or the same clan. The x-axis is mean false positives per family: predicted domains on `fpr_test.fasta`, divided by 22,401. The y-axis is the fraction of kept ground-truth domains recovered. The default y-axis is 0 to 1.

## Sources

| Source | Contents |
| --- | --- |
| [Protein-Sequence-Annotation/leakage_analysis](https://github.com/Protein-Sequence-Annotation/leakage_analysis) | `plot_roc_curve.py`, label map, clan map, transitions, family lists, and the 200,000-sequence negative FASTA |
| [ProteinSequenceAnnotation/data-leakage](https://huggingface.co/collections/ProteinSequenceAnnotation/data-leakage) | Encoder weights, tree weights, and the CHISEL evaluation split |
| [ProteinSequenceAnnotation/PSALM_weights](https://huggingface.co/ProteinSequenceAnnotation/PSALM_weights/tree/main) | PSALM weights: `clean`, `leaky`, `leaky10`, `ur50`, and `esm2`, each as `model.safetensors` |
| [ProteinSequenceAnnotation/tree_weights](https://huggingface.co/ProteinSequenceAnnotation/tree_weights) | `clean.cbm`, `leaky.cbm`, `leaky10.cbm`, `ur50.cbm`, `esm.cbm` |
| [ProteinSequenceAnnotation/pfamseq-CHISEL-splits](https://huggingface.co/datasets/ProteinSequenceAnnotation/pfamseq-CHISEL-splits) | Evaluation FASTA files and ground-truth dictionaries |
| [Protein-Sequence-Annotation/PSALM](https://github.com/Protein-Sequence-Annotation/PSALM) | PSALM-2 model code used to load a checkpoint and scan sequences |

The recent test and validation ROC uses the redundancy-filtered CHISEL files:

- `pfamseq_test_redundancy_filtered.fa`
- `pfamseq_val_redundancy_filtered.fa`
- `annotations/test_dict_redundancy_filtered.pkl`
- `annotations/val_dict_redundancy_filtered.pkl`

## Repository files

| Path | Role |
| --- | --- |
| `plot_roc_curve.py` | ROC script |
| `pfam_label_mapping.pkl` | Family label map |
| `fam_clan.pkl` | Pfam to clan map |
| `pfs90_clean_train_transitions.pkl` | Decoder transitions |
| `test_train_overlaps.txt` | Test family subset |
| `val_train_overlaps.txt` | Validation family subset |
| `fpr_test.fasta` | 200,000 negative sequences |

## Download

Clone this repository, then download the Hugging Face files into the provisional folders below. Change the local paths later if you store the files somewhere else.

```bash
git clone https://github.com/Protein-Sequence-Annotation/leakage_analysis.git
cd leakage_analysis

hf download ProteinSequenceAnnotation/PSALM_weights --local-dir checkpoints
hf download ProteinSequenceAnnotation/tree_weights --local-dir trees

hf download ProteinSequenceAnnotation/esm2_t33_650M_PFS90_clean --local-dir encoders/clean
hf download ProteinSequenceAnnotation/esm2_t33_650M_PFS90_leaky --local-dir encoders/leaky
hf download ProteinSequenceAnnotation/esm2_t33_650M_PFS90_leaky10x --local-dir encoders/leaky10
hf download ProteinSequenceAnnotation/esm2_t33_650M_UR50_200K_steps --local-dir encoders/ur50
hf download facebook/esm2_t33_650M_UR50D --local-dir encoders/esm

hf download ProteinSequenceAnnotation/pfamseq-CHISEL-splits \
  pfamseq_test_redundancy_filtered.fa \
  pfamseq_val_redundancy_filtered.fa \
  annotations/test_dict_redundancy_filtered.pkl \
  annotations/val_dict_redundancy_filtered.pkl \
  --type dataset \
  --local-dir eval
```

`facebook/esm2_t33_650M_UR50D` is the ESM-2 encoder for the `esm` model. The Hub currently serves that model as `biohub/esm2_t33_650M_UR50D`.

`PSALM_weights` stores each model as `model.safetensors`. The ESM PSALM weights are in `checkpoints/esm2`. The matching tree is `trees/esm.cbm`.

After the downloads, the working directory looks like this:

```text
leakage_analysis/
  plot_roc_curve.py
  pfam_label_mapping.pkl
  fam_clan.pkl
  pfs90_clean_train_transitions.pkl
  test_train_overlaps.txt
  val_train_overlaps.txt
  fpr_test.fasta
  trees/
    clean.cbm
    leaky.cbm
    leaky10.cbm
    ur50.cbm
    esm.cbm
  encoders/
    clean/
    leaky/
    leaky10/
    ur50/
    esm/
  checkpoints/
    clean/model.safetensors
    leaky/model.safetensors
    leaky10/model.safetensors
    ur50/model.safetensors
    esm2/model.safetensors
  eval/
    pfamseq_test_redundancy_filtered.fa
    pfamseq_val_redundancy_filtered.fa
    annotations/test_dict_redundancy_filtered.pkl
    annotations/val_dict_redundancy_filtered.pkl
```

## PSALM-2 setup

The script imports `psalm_model.PSALM`, builds the model from `src/config.yaml`, and then loads `model.safetensors`. Put the PSALM-2 `src` directory on `PYTHONPATH` so that import succeeds:

```bash
export PYTHONPATH=/path/to/PSALM-2/src:${PYTHONPATH}
```

Before each run, edit `PSALM-2/src/config.yaml`. `PSALM()` reads that file when it builds the encoder and tokenizer. The safetensors file then replaces those initialized weights.

Change `model_name` to the encoder for the model being scored:

| Model | `model_name` |
| --- | --- |
| clean | `encoders/clean` or `ProteinSequenceAnnotation/esm2_t33_650M_PFS90_clean` |
| leaky | `encoders/leaky` or `ProteinSequenceAnnotation/esm2_t33_650M_PFS90_leaky` |
| leaky10 | `encoders/leaky10` or `ProteinSequenceAnnotation/esm2_t33_650M_PFS90_leaky10x` |
| ur50 | `encoders/ur50` or `ProteinSequenceAnnotation/esm2_t33_650M_UR50_200K_steps` |
| esm | `encoders/esm` or `facebook/esm2_t33_650M_UR50D`. The PSALM weights for this model are in `checkpoints/esm2`. |

Keep these values for the leakage checkpoints:

| Setting | Value |
| --- | --- |
| `output_size` | `72229` |
| `max_position_embeddings` | `4098` |
| `use_fa` | `true` when FlashAttention is installed and the run uses a CUDA GPU. Set `false` for CPU, or when FlashAttention is unavailable. |
| `freeze_esm` | `true` is fine for inference. The loaded checkpoint supplies the weights. |

`--base-model` is unused on this PSALM-2 path. The encoder comes from `config.yaml`. The script loads `model.safetensors` from the checkpoint directory. A directory that still contains `pytorch_model.bin` is also accepted.

## Sample

Clean model, test split. The tokenizer and encoder config come from `encoders/clean` (`config.json`, `tokenizer_config.json`, `vocab.txt`, and `special_tokens_map.json`). Set `model_name` in `PSALM-2/src/config.yaml` before the command:

```yaml
model:
  model_name: encoders/clean
  output_size: 72229
  max_position_embeddings: 4098
  use_fa: true
  freeze_esm: true
```

```bash
export PYTHONPATH=/path/to/PSALM-2/src:${PYTHONPATH}

python plot_roc_curve.py \
  --checkpoint checkpoints/clean \
  --fasta eval/pfamseq_test_redundancy_filtered.fa \
  --domain-dict eval/annotations/test_dict_redundancy_filtered.pkl \
  --negatives-fasta fpr_test.fasta \
  --tree-score trees/clean.cbm \
  --clan-map fam_clan.pkl \
  --label-map pfam_label_mapping.pkl \
  --transitions pfs90_clean_train_transitions.pkl \
  --fam-subset test_train_overlaps.txt \
  --fam-subset-famstar \
  --output roc_clean_test
```

That writes `roc_clean_test.svg` and `roc_clean_test.tsv`. Change any path that you moved.

For validation, use `eval/pfamseq_val_redundancy_filtered.fa`, `eval/annotations/val_dict_redundancy_filtered.pkl`, and `val_train_overlaps.txt`.

For another model, change `--checkpoint`, `--tree-score`, `--output`, and `model_name` in `config.yaml`. The ESM run uses `--checkpoint checkpoints/esm2` and `--tree-score trees/esm.cbm`.

`--fam-subset-famstar` keeps a ground-truth domain when its Pfam is in the subset or shares a clan with a listed family.

## What to change

These arguments have no default. Pass them on every run:

| Argument | Clean test value in the layout above |
| --- | --- |
| `--checkpoint` | `checkpoints/clean` |
| `--fasta` | `eval/pfamseq_test_redundancy_filtered.fa` |
| `--domain-dict` | `eval/annotations/test_dict_redundancy_filtered.pkl` |
| `--negatives-fasta` | `fpr_test.fasta` |
| `--tree-score` | `trees/clean.cbm` |
| `--clan-map` | `fam_clan.pkl` |
| `--label-map` | `pfam_label_mapping.pkl` |
| `--transitions` | `pfs90_clean_train_transitions.pkl` |

`--label-map` and `--transitions` can be omitted only if those files are already inside the checkpoint directory. The published checkpoint folders contain `model.safetensors` only, so pass both arguments.

These arguments have defaults. Change them only when you want a different run:

| Argument | Default | Leakage ROC setting |
| --- | --- | --- |
| `--fam-subset` | none; every ground-truth domain is kept | `test_train_overlaps.txt` or `val_train_overlaps.txt` |
| `--fam-subset-famstar` | off | on |
| `--output` | `roc_curve` | any prefix, for example `roc_clean_test` |
| `--device` | CUDA if available, otherwise CPU | `cuda` or `cpu` |
| `--beam-size` | `64` | `64` |
| `--fp-denominator` | `22401` | `22401` |
| `--ylim` | `0 1` | `0 1` |
| `--format` | `svg` | `svg`, `png`, or `pdf` |
| `--progress-every` | `1000` | `1000` |
| `--base-model` | `facebook/esm2_t33_650M_UR50D` | unused when PSALM-2 `psalm_model` is imported |
| `--stitch` | off | leave off |
| `--interpro-map` | none | unused for these Pfam dictionaries |

Also change `model_name` in `PSALM-2/src/config.yaml` for each model, as listed above.

## Outputs

- `roc_clean_test.svg`
- `roc_clean_test.tsv` with columns `threshold`, `false_positives`, `mean_fp_per_family`, `single_sensitivity`, `double_sensitivity`

## Thresholds

The script uses 1,000 score thresholds. Those thresholds are chosen to match the paper: quantiles of a reservoir sample of the evaluation-set tree scores, with reservoir size 500,000 and seed 100. The first threshold is the minimum score and the last threshold is the maximum score. A domain counts at a threshold when its tree score is greater than or equal to that threshold.

## Requirements

PSALM-2 source code, PyTorch, safetensors, Biopython, CatBoost, NumPy, Matplotlib, and the Hugging Face `hf` CLI for the downloads. A GPU is optional. FlashAttention is required only when `use_fa` is `true`.
