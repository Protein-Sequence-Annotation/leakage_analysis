# Leakage ROC

`plot_roc_curve.py` scores one model and draws one plot. The solid line is family* single overlap. The dashed line is family* double overlap. Run it once per model. Overlay the tables yourself if you want several models on one figure.

This folder has the files for the new Chisel split: clean, leaky, leaky10, ur50, and ESM-2. Evaluation FASTA and ground-truth dictionaries are not included. Pass those paths when you run the script.

The x-axis is mean false positives per family: predicted domains on `data/fpr_test.fasta`, divided by 22,401. The y-axis is the fraction of kept ground-truth domains recovered. The default y-axis is 0 to 1.

## Layout

| Path | Role |
| --- | --- |
| `plot_roc_curve.py` | ROC script |
| `checkpoints/<model>/pytorch_model.bin` | Model weights |
| `trees/<model>/catboost_final.cbm` | Trained tree for that model |
| `maps/pfam_label_mapping.pkl` | Family label map |
| `maps/fam_clan.pkl` | Pfam to clan map |
| `maps/pfs90_clean_train_transitions.pkl` | Decoder transitions |
| `maps/test_train_overlaps.txt` | Test family subset |
| `maps/val_train_overlaps.txt` | Validation family subset |
| `data/fpr_test.fasta` | 200,000 negative sequences |

`<model>` is `clean`, `leaky`, `leaky10`, `ur50`, or `esm`.

The checkpoint directories contain only `pytorch_model.bin`. Optimizer state is not required to run the script.

## Command

Test split, clean model:

```bash
python plot_roc_curve.py \
  --checkpoint checkpoints/clean \
  --fasta path/to/pfamseq_test.fasta \
  --domain-dict path/to/test_dict_ga.pkl \
  --negatives-fasta data/fpr_test.fasta \
  --tree-score trees/clean/catboost_final.cbm \
  --clan-map maps/fam_clan.pkl \
  --label-map maps/pfam_label_mapping.pkl \
  --transitions maps/pfs90_clean_train_transitions.pkl \
  --fam-subset maps/test_train_overlaps.txt \
  --fam-subset-famstar \
  --output roc_clean_test
```

For validation, use the validation FASTA, `val_dict_ga.pkl`, and `maps/val_train_overlaps.txt`. Change `--checkpoint`, `--tree-score`, and `--output` for the other models.

`--fam-subset-famstar` keeps a ground-truth domain when its Pfam is in the subset or shares a clan with a listed family.

## Outputs

- `roc_clean_test.svg`
- `roc_clean_test.tsv` with columns `threshold`, `false_positives`, `mean_fp_per_family`, `single_sensitivity`, `double_sensitivity`

## Thresholds

The script uses 1,000 score thresholds. Those thresholds are chosen to match the paper: quantiles of a reservoir sample of the evaluation-set tree scores, with reservoir size 500,000 and seed 100. The first threshold is the minimum score and the last threshold is the maximum score. A domain counts at a threshold when its tree score is greater than or equal to that threshold.

## Requirements

The PSALM-2 model code, PyTorch, Biopython, CatBoost, NumPy, and Matplotlib. A GPU is optional.

Each `pytorch_model.bin` is about 3.2 GB. GitHub rejects a normal git push of a file larger than 100 MB. Upload those weight files with Git LFS.
