# Healthy-Metabolism Finetuning

This repository provides a minimal toolkit for **finetuning the Healthy-Metabolism pretrained lipoprotein models** on your own dataset.  
It includes example data, numpy conversion utilities, pretrained FCN/ResNet backbones, and a simple finetuning script.

---

## Repository Structure

```
example_data/
    generate_multivariate_timeseries.py
    train.csv
    val.csv
    test.csv
    x_train.npy
    y_train.npy
    x_val.npy
    y_val.npy
    x_test.npy
    y_test.npy

pretrained_models/
    ApoB_FCN.keras
    ApoB_ResNet.keras
    HbA1c_FCN.keras
    HbA1c_ResNet.keras

fine_tune_healthy_model.py
utils.py
```

---

## 1. Preparing Your Data

To finetune the Healthy-Metabolism models, your CSV files must follow the **same column structure** as the example files in `example_data/`.

The script below converts CSV files into numpy matrices (`x_*.npy`, `y_*.npy`):

First, check the available arguments:

```bash
python example_data/generate_multivariate_timeseries.py --help
```

Then run (example):

```bash
python example_data/generate_multivariate_timeseries.py \
    --data_dir example_data/
```

You may adapt this script if your dataset uses a different layout.

---

## 2. Pretrained Models

The directory `pretrained_models/` contains four Healthy-Metabolism backbones:

- `ApoB_FCN.keras`
  - `ApoB_ResNet.keras`
  - `HbA1c_FCN.keras`
  - `HbA1c_ResNet.keras`

Each can be finetuned on a new clinical or biological endpoint.

---

## 3. Finetuning a Model

First, check the available arguments:
  
```bash
python fine_tune_healthy_model.py --help
```

Then run the finetuning script with your data and chosen pretrained model.

Example:

```bash
python fine_tune_healthy_model.py \
    --data_dir example_data \
    --pre_trained_model_path pretrained_models/HbA1c_FCN.keras \
    --method output_head
```    

The script writes logs to <output_dir>/train.log by default. If --log_path is set, logs are written to <log_path>/train.log.

## License

This project is released under the MIT License.

---

## Citing

If you use these models or this repository in academic work, please cite the Healthy-Metabolism paper (citation coming soon).
