# ✨AnoCalib✨

**This is the official PyTorch implementation of "[AnoCalib: Unified Anomaly-aware Feature Calibration for Zero-shot Industrial Anomaly Detection](https://doi.org/10.1016/j.patcog.2026.114810)" published in Pattern Recognition (PR).**

Authors: [Tianyi Ma](https://github.com/ifunless)<sup>1</sup> | [Feng Xue](https://xuefeng-cvr.github.io/)<sup>2</sup> | Dayou Huang<sup>1</sup> | [Xurui Li](https://github.com/xrli-U)<sup>1</sup> | Shilei Zeng<sup>1</sup> | Yuyi Tian<sup>1</sup> | [Yu Zhou](https://github.com/zhouyu-hust)<sup>1</sup>

Institutions: <sup>1</sup>Huazhong University of Science and Technology | <sup>2</sup>University of Trento

### 🧐 Paper: [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0031320326017747) | [arXiv](https://arxiv.org/pdf/2612.23687)

## Updates:

***2026-12-28***

We plan to release the AnoCalib source code under the MIT License.

***2026-12-15***

Our paper is now available on [arXiv](https://arxiv.org/pdf/2612.23687).

***2026-08-24***

Our paper was accepted for publication in **Pattern Recognition (PR)**.

<a id="catalogue" name="catalogue"></a>

## 📇 Catalogue

1. [Abstract](#abstract)
2. [Environment setup](#setup)
3. [Dataset downloads](#datasets)
   - [MVTec AD](#data-mvtec-ad)
   - [VisA](#data-visa)
   - [DTD](#data-dtd)
4. [Run AnoCalib](#run)
   - [MuSc-based pipeline](#run-muscbase)
   - [CLIP-based pipeline](#run-clipbase)
5. [Compatible prompt methods](#prompts)
6. [Results](#results)
   - [Main results on MVTec AD](#results-mvtec-ad)
   - [Main results on VisA](#results-visa)
   - [Verified reproducibility in this repository](#results-reproducibility)
7. [Citation](#citation)
8. [Thanks](#thanks)
9. [License](#license)

<a id="abstract" name="abstract"></a>

## 👇 Abstract: <a href="#catalogue">[Back to Catalogue]</a>

Zero-shot industrial anomaly detection (ZSAD) aims to localize industrial defects without requiring training data from target domains. Its performance hinges on powerful vision foundation models (VFMs), coupled with scoring mechanisms that measure either cross-image region discrepancy (e.g., MuSc) or image-text similarity (e.g., WinCLIP). These scoring strategies ultimately depend on the extent to which VFM features can discriminate anomalies from normal ones. However, VFMs are primarily optimized for semantic recognition of common object categories, and they lack the inherent capability to perceive and represent the wide variety of visual anomalies existing in industrial scenarios.

To address this issue, we propose Anomaly-aware Feature Calibration, short for **AnoCalib**, a plug-and-play and test-time learnable method for boosting ZSAD via enhanced normal-abnormal discrimination. It integrates three key parts: (i) a test-time trainable adapter that injects anomaly awareness into VFMs; (ii) a calibration loss with three objectives, namely, aligning features with prompts, distinguishing different anomalies, and enhancing hard-sample discriminability; (iii) a label-free cold-start strategy that automatically selects pseudo-normal images and synthesizes pseudo-anomalies for test-time training.

Extensive experiments show AnoCalib consistently improves multiple ZSAD frameworks, raising F1 and AUPRO by **22.9%** and **11.0%** for AnomalyCLIP, and by **4.4%** and **1.4%** for MuSc.

![AnoCalib framework showing the test-time trainable adapter, feature calibration loss, and label-free cold-start strategy.](assets/anocalib-framework.png)

<a id="setup" name="setup"></a>

## 🎯 Environment setup: <a href="#catalogue">[Back to Catalogue]</a>

- Python 3.10
- CUDA 12.1
- PyTorch 2.3.1

Clone the repository locally:

```
git clone https://github.com/ifunless/AnoCalib.git
```

Install the required packages:

```
pip install torch==2.3.1 torchvision==0.18.1
pip install -r requirements.txt
```

The OpenAI pretrained weights of `ViT-L-14-336` are downloaded automatically to `~/.cache/clip/` on the first run (you can also put the checkpoint there manually, or override the location with the `CLIP_CKPT_PATH` environment variable).

<a id="datasets" name="datasets"></a>

## 👇 Dataset downloads: <a href="#catalogue">[Back to Catalogue]</a>

Put all the datasets in the `./data` folder.

<a id="data-mvtec-ad" name="data-mvtec-ad"></a>

### [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad/)

```
data
|---mvtec_anomaly_detection
|-----|-- bottle
|-----|-----|----- ground_truth
|-----|-----|----- test
|-----|-----|----- train
|-----|-- cable
|-----|--- ...
```

<a id="data-visa" name="data-visa"></a>

### [VisA](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar)

```
data
|----visa
|-----|-- split_csv
|-----|-----|--- 1cls.csv
|-----|-----|--- ...
|-----|-- candle
|-----|-----|--- Data
|-----|-----|-----|----- Images
|-----|-----|-----|--------|------ Anomaly
|-----|-----|-----|--------|------ Normal
|-----|-----|-----|----- Masks
|-----|-----|-----|--------|------ Anomaly
|-----|-----|--- image_anno.csv
|-----|-- capsules
|-----|--- ...
```

The VisA dataset needs a `meta.json` file to separate the train set from the test set. If it is not provided by your copy of the dataset, generate it with:

```
python ./datasets/visa_preprocess.py
```

<a id="data-dtd" name="data-dtd"></a>

### [DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/)

The texture images of the DTD dataset are used to synthesize the pseudo-anomaly images for the test-time adapter training.

```
data
|---dtd
|-----|--- images
|-----|-----|--- banded
|-----|-----|--- blotchy
|-----|-----|--- ...
```

<a id="run" name="run"></a>

## 💎 Run AnoCalib: <a href="#catalogue">[Back to Catalogue]</a>

AnoCalib provides two pipelines that share the same test-time image-adapter calibration (both are zero-shot settings, no training set is used). We provide two ways to run our code.

**Python**

```
python examples/Anocalib_main.py --config ./configs/muscbase_mvtec.yaml
```

Follow the configuration in `./configs/muscbase_mvtec.yaml`.

**Shell script**

```
sh scripts/muscbase_mvtec.sh
```

The configuration in the script takes precedence.

<a id="run-muscbase" name="run-muscbase"></a>

### MuSc-based pipeline

```
# MVTec AD
python examples/Anocalib_main.py --config ./configs/muscbase_mvtec.yaml \
--data_path ./data/mvtec_anomaly_detection/ --dataset_name mvtec_ad --class_name ALL \
--dtd_path ./data/dtd/images --device 0 --output_dir ./output/muscbase_mvtec --vis False

# VisA
python examples/Anocalib_main.py --config ./configs/muscbase_visa.yaml \
--data_path ./data/visa/ --dataset_name visa --class_name ALL \
--dtd_path ./data/dtd/images --device 0 --output_dir ./output/muscbase_visa --vis False
```

<a id="run-clipbase" name="run-clipbase"></a>

### CLIP-based pipeline

```
# MVTec AD
python examples/Anocalib_main.py --config ./configs/clipbase_mvtec.yaml \
--data_path ./data/mvtec_anomaly_detection/ --dataset_name mvtec_ad --class_name ALL \
--dtd_path ./data/dtd/images --device 0 --output_dir ./output/clipbase_mvtec --vis False

# VisA
python examples/Anocalib_main.py --config ./configs/clipbase_visa.yaml \
--data_path ./data/visa/ --dataset_name visa --class_name ALL \
--dtd_path ./data/dtd/images --device 0 --output_dir ./output/clipbase_visa --vis False
```

The key arguments are as follows:

- `--config`: The path of the config file, which contains all the hyper-parameters of the pipeline.
- `--data_path`: The directory of datasets.
- `--dataset_name`: Dataset name, `mvtec_ad` or `visa`.
- `--class_name`: Category to be tested. If the parameter is set to `ALL`, all the categories are tested.
- `--device`: GPU id.
- `--dtd_path`: The directory of the DTD texture images, used for pseudo-anomaly synthesis.
- `--prompt_path`: The path of the text-prompt features (`.pt`). The CLIP-based pipeline supports the prompt features of different prompt methods, see [Compatible prompt methods](#prompts).
- `--output_dir`: The directory that saves the anomaly prediction maps and the log file. This directory will be automatically created.
- `--vis`: Whether to save the visualized anomaly prediction maps (`True` / `False`).
- `--seed`: Random seed (default `8`).

<a id="prompts" name="prompts"></a>

## 💬 Compatible prompt methods: <a href="#catalogue">[Back to Catalogue]</a>

The CLIP-based pipeline computes the anomaly map from the similarity between the calibrated patch features and the text-prompt features of normal and abnormal states. The text-prompt features of several prompt methods are provided in `./models/prompts`, and can be selected with `--prompt_path`:

| Prompt method   | MVTec AD                                     | VisA                                          |
| :-------------- | :------------------------------------------- | :-------------------------------------------- |
| AnomalyCLIP     | `models/prompts/anomaly_clip_mvtec_text_features.pt` | `models/prompts/anomaly_clip_visa_text_features.pt` |
| AdaptCLIP       | `models/prompts/adaptclip_mvtec_text_features.pt`   | `models/prompts/adaptclip_visa_text_features.pt`     |
| VCP-CLIP        | `models/prompts/vcpclip_mvtec_text_features.pt`     | `models/prompts/vcpclip_visa_text_features.pt`       |

Example:

```
python examples/Anocalib_main.py --config ./configs/clipbase_mvtec.yaml \
--data_path ./data/mvtec_anomaly_detection/ --dataset_name mvtec_ad --class_name bottle \
--dtd_path ./data/dtd/images --device 0 \
--prompt_path models/prompts/vcpclip_mvtec_text_features.pt \
--output_dir ./output/clipbase_mvtec_vcpclip --vis False
```

> Note: the default `prompt_path` in each config file reproduces the results reported in our paper.

<a id="results" name="results"></a>

## 🎖️ Results: <a href="#catalogue">[Back to Catalogue]</a>

All the results are obtained with the default settings in `./configs` (backbone `ViT-L-14-336`, image size `518`, seed `8`). "Ours" denotes the calibration framework of AnoCalib applied to the corresponding base method. "-" indicates that the authors did not measure this metric in their paper.

<a id="results-mvtec-ad" name="results-mvtec-ad"></a>

### Main results on MVTec AD

| Method                 | Ref & Year | Pixel AUROC | Pixel F1 | Pixel AP | Pixel AUPRO | Image AUROC | Image F1 | Image AP |
| :--------------------- | :--------: | :---------: | :------: | :------: | :---------: | :---------: | :------: | :------: |
| AdaCLIP                | ECCV'24    | 88.7        | 43.4     | 41.6     | -           | 89.2        | 90.6     | 95.7     |
| AA-CLIP                | CVPR'25    | 91.9        | 46.6     | 45.3     | 87.9        | 90.5        | 91.3     | 95.4     |
| Bayes-PFL              | CVPR'25    | 91.8        | -        | 48.3     | 87.4        | 92.3        | 93.1     | 96.7     |
| AF-CLIP                | MM'25      | 92.3        | -        | -        | 85.7        | 92.9        | -        | 96.8     |
| FAPrompt               | ICCV'25    | 90.6        | -        | -        | 83.3        | 91.9        | -        | 95.7     |
| MuSc                   | ICLR'24    | 97.3        | 62.6     | 62.7     | 93.8        | 97.8        | 97.5     | 99.1     |
| MuSc*                  | ICLR'24    | 97.1        | 61.8     | 62.0     | 93.3        | 97.4        | 97.1     | 98.9     |
| **MuSc* + Ours**       | -          | **98.1**    | **66.2** | **68.6** | **94.7**    | **98.4**    | **97.6** | **99.4** |
| AnomalyCLIP            | ICLR'24    | 91.1        | 39.1     | 34.5     | 81.4        | 91.5        | 92.7     | 96.2     |
| **AnomalyCLIP + Ours** | -          | **96.5**    | **62.0** | **64.5** | **92.4**    | **96.9**    | **96.0** | **98.5** |
| AdaptCLIP              | AAAI'26    | 90.9        | 43.2     | 38.3     | 83.5        | 93.5        | 93.7     | 96.7     |
| **AdaptCLIP + Ours**   | -          | **96.5**    | **61.9** | **64.3** | **92.5**    | **96.8**    | **96.2** | **98.4** |
| VCP-CLIP               | ECCV'24    | 92.0        | 49.4     | 49.1     | 87.3        | 92.1        | 91.7     | 95.5     |
| **VCP-CLIP + Ours**    | -          | **96.7**    | **62.1** | **64.5** | **92.9**    | **97.0**    | **96.1** | **98.6** |
| AnomalyVFM             | CVPR'26    | 93.4        | 41.7     | -        | -           | 90.2        | 83.4     | -        |
| **AnomalyVFM + Ours**  | -          | **96.6**    | **55.9** | -        | -           | **91.3**    | **93.5** | -        |
| VisualAD               | CVPR'26    | 91.3        | 47.4     | 45.4     | 88.6        | 90.1        | 92.4     | 94.8     |
| **VisualAD + Ours**    | -          | **96.5**    | **61.3** | **63.8** | **92.3**    | **97.0**    | **96.2** | **98.5** |

<a id="results-visa" name="results-visa"></a>

### Main results on VisA

| Method                 | Ref & Year | Pixel AUROC | Pixel F1 | Pixel AP | Pixel AUPRO | Image AUROC | Image F1 | Image AP |
| :--------------------- | :--------: | :---------: | :------: | :------: | :---------: | :---------: | :------: | :------: |
| AdaCLIP                | ECCV'24    | 95.5        | 37.7     | 31.5     | -           | 85.8        | 83.1     | 88.8     |
| AA-CLIP                | CVPR'25    | 95.5        | -        | -        | 83.0        | 84.6        | -        | 82.2     |
| Bayes-PFL              | CVPR'25    | 95.6        | -        | 29.8     | 88.9        | 87.0        | 84.1     | 89.2     |
| AF-CLIP                | MM'25      | 96.2        | -        | -        | 88.7        | 88.5        | -        | 90.0     |
| FAPrompt               | ICCV'25    | 95.9        | -        | -        | 87.7        | 84.6        | -        | 86.8     |
| MuSc                   | ICLR'24    | 98.8        | 48.8     | 45.1     | 92.7        | 92.8        | 89.5     | 93.5     |
| MuSc*                  | ICLR'24    | 98.7        | 48.8     | 45.0     | 92.2        | 92.5        | 88.8     | 93.4     |
| **MuSc* + Ours**       | -          | **98.8**    | **51.7** | **47.4** | **93.1**    | **93.1**    | **89.1** | **93.7** |
| AnomalyCLIP            | ICLR'24    | 95.5        | 28.3     | 21.3     | 86.8        | 82.1        | 80.7     | 85.4     |
| **AnomalyCLIP + Ours** | -          | **96.6**    | **42.0** | **35.1** | **90.8**    | **87.0**    | **84.4** | **88.2** |
| AdaptCLIP              | AAAI'26    | 95.7        | 32.6     | 26.1     | 87.9        | 84.8        | 83.0     | 87.6     |
| **AdaptCLIP + Ours**   | -          | **96.4**    | **41.5** | **34.8** | **90.6**    | **87.2**    | **84.8** | **89.0** |
| VCP-CLIP               | ECCV'24    | 95.7        | 34.7     | 31.0     | 90.7        | 83.8        | 81.5     | 87.3     |
| **VCP-CLIP + Ours**    | -          | **97.0**    | **43.2** | **36.2** | **91.3**    | **87.9**    | **84.4** | **89.3** |
| AnomalyVFM             | CVPR'26    | 94.6        | 29.3     | -        | -           | 89.1        | 67.6     | -        |
| **AnomalyVFM + Ours**  | -          | **98.6**    | **47.5** | -        | -           | **88.5**    | **86.4** | -        |
| VisualAD               | CVPR'26    | 95.3        | 35.2     | 29.9     | 88.2        | 83.1        | 81.4     | 86.8     |
| **VisualAD + Ours**    | -          | **97.3**    | **43.4** | **36.7** | **91.9**    | **87.9**    | **84.6** | **89.3** |

<a id="results-reproducibility" name="results-reproducibility"></a>

### Verified reproducibility in this repository

|            | Classification |            |        | Segmentation |             |         |          |
| :--------: | :------------: | :--------: | :----: | :----------: | :---------: | :-----: | :------: |
|  Category  |   AUROC-cls    | F1-max-cls | AP-cls |  AUROC-segm  | F1-max-segm | AP-segm | PRO-segm |
| bottle (muscbase) |   99.92   |   99.21    | 99.98  |    98.51     |    77.61    |  83.31  |  95.65   |
| bottle (clipbase) |   99.37   |   98.41    | 99.80  |    96.91     |    67.90    |  74.56  |  91.80   |

<a id="citation" name="citation"></a>

## Citation: <a href="#catalogue">[Back to Catalogue]</a>

If you use AnoCalib in your research, please cite our paper.

```bibtex
@article{ma2027anocalib,
  title   = {{AnoCalib}: Unified anomaly-aware feature calibration for zero-shot industrial anomaly detection},
  author  = {Ma, Tianyi and Xue, Feng and Huang, Dayou and Li, Xurui and
             Zeng, Shilei and Tian, Yuyi and Zhou, Yu},
  journal = {Pattern Recognition},
  volume  = {183},
  pages   = {114810},
  year    = {2027},
  doi     = {10.1016/j.patcog.2026.114810}
}
```

<a id="thanks" name="thanks"></a>

## Thanks: <a href="#catalogue">[Back to Catalogue]</a>

We thank the authors of [MuSc](https://github.com/xrli-U/MuSc) and [AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP) for sharing the code on which AnoCalib is built.

<a id="license" name="license"></a>

## License: <a href="#catalogue">[Back to Catalogue]</a>

AnoCalib is released under the **MIT Licence**, is fully open for academic research, and also allows free commercial usage. To apply for a commercial license, please contact [yuzhou@hust.edu.cn](mailto:yuzhou@hust.edu.cn).
