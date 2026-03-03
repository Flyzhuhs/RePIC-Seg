<div align="center">

<p align="center">
  <img src="images/1.png" width="50%">
</p>

# RePIC-Seg

**Reciprocal Prototype-Image Consistency-Driven Semantic Segmentation for Remote Sensing Images**

</div>

---

## 🔧 Install

```bash
conda create -n repic python=3.8
conda activate repic
conda install pytorch==1.10.0 torchvision==0.11.0 torchaudio==0.10.0 cudatoolkit=11.3 -c pytorch -c conda-forge
pip install -r requirements.txt
```

---

## 🗂 Prepare Data

Prepare the following folders to organize this repo (same as [GeoSeg](https://github.com/WangLibo1995/GeoSeg)):

```none
RePIC
├── network
├── config
├── tools
├── model_weights          (save the model weights)
├── fig_results            (save the masks predicted)
├── lightning_logs         (CSV format training logs)
├── data
│   ├── LoveDA
│   ├── potsdam
│   ├── vaihingen
```

---

## 🧭 Data Preprocessing

### 📦 Download Datasets
- [LoveDA](https://codalab.lisn.upsaclay.fr/competitions/421)
- [ISPRS Vaihingen, Potsdam](https://www.isprs.org/education/benchmarks/UrbanSemLab/default.aspx)

### Vaihingen
```bash
python tools/vaihingen_patch_split.py --img-dir "data/vaihingen/train_images" --mask-dir "data/vaihingen/train_masks" --output-img-dir "data/vaihingen/train/images_1024" --output-mask-dir "data/vaihingen/train/masks_1024" --mode "train" --split-size 1024 --stride 512
```

### Potsdam
```bash
python tools/potshingen_patch_split.py --img-dir "data/potsdam/train_images" --mask-dir "data/potsdam/train_masks" --output-img-dir "data/potsdam/train/images_1024" --output-mask-dir "data/potsdam/train/masks_1024" --mode "train" --split-size 1024 --stride 1024 --rgb-image
```

### LoveDA
```bash
python tools/loveda_mask_convert.py --mask-dir data/LoveDA/Train/Rural/masks_png --output-mask-dir data/LoveDA/Train/Rural/masks_png_convert
```

---

## 🧩 Training

`-c` denotes the path of the config file.  
Use different configs to train on different datasets.

```bash
python train.py -c config/loveda/repic.py
```

---

## 🧪 Testing

`-c` = config path  
`-o` = output path  
`-t` = test time augmentation (TTA), can be `[None, 'lr', 'd4']`  
`--rgb` = output RGB masks

### Vaihingen
```bash
python test_vaihingen.py -c config/vaihingen/repic.py -o fig_results/vaihingen/repic --rgb -t 'd4'
```

### Potsdam
```bash
python test_potsdam.py -c config/potsdam/repic.py -o fig_results/potsdam/repic --rgb -t 'lr'
```

### LoveDA ([Online Testing](https://codalab.lisn.upsaclay.fr/competitions/421))
```bash
python test_loveda.py -c config/loveda/repic.py -o fig_results/loveda/repic --rgb -t "d4"
```

---

## 🔥 Key Features

- **Reciprocal Prototype-Image Consistency**: Establishes bidirectional consistency between class prototypes and image features
- **Dynamic Dictionary Learning**: Uses learnable class token embeddings as prototype dictionary
- **Top-r Residual Injection**: Selects top-r ratio prototypes for residual feature enhancement
- **Transformer-based Decoder**: Employs cross-attention mechanism for feature-prototype interaction

---

## 💬 Acknowledgement

This code is built upon [GeoSeg](https://github.com/WangLibo1995/GeoSeg).  
We sincerely thank the open-source community for their contributions.
