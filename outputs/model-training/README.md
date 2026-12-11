# SortWise image model training

This folder contains a local workflow to prepare labeled photos, fine-tune a small pretrained image classifier, evaluate it, and export a browser model. The training script fine-tunes Torchvision MobileNetV3-Small initialized with its pretrained ImageNet weights; it does not train a model from scratch.

## Public starter dataset

For this first run, SortWise uses [Mayank14/Multi-Class-Waste-Image-Classification-Dataset](https://huggingface.co/datasets/Mayank14/Multi-Class-Waste-Image-Classification-Dataset), licensed CC BY 2.5. The dataset card lists nine source folders. `import_huggingface_dataset.py` maps organic to wet, general waste to dry, plastic/paper-cardboard/glass/metal to recyclable, and electronic/medicinal/hazardous to hazardous. These are broad training labels, not local municipal acceptance guarantees. Preserve attribution to the dataset when redistributing derived data or models and review the license terms.

The imported dataset is a starter set of roughly 770 photos. It does not cover every household object, every region's rules, or all materials/conditions. Its labels are coarse: in particular, `dry` uses the source dataset's general-waste class. The model should abstain or request more details when uncertain, and must not be treated as a dependable hazardous-waste safety system.

## 1. Prepare labeled photos

Create `work/waste-raw/images/`, copy in photos you have permission to use, and make `work/waste-raw/labels.csv` using [labels.template.csv](labels.template.csv) as a guide. Each row labels one image:

- `filename`: filename within `images/`
- `category`: exactly `wet`, `dry`, `recyclable`, or `hazardous`
- `item`: ordinary item name, which becomes searchable in the app
- `materials`: visible or known materials, such as `steel` or `paper, plastic coating`

Use one consistent local disposal policy when labeling. For example, a clean PET bottle may be `recyclable`, while a flexible snack wrapper may be `dry`. Keep hazardous items out of the other classes. Aim for at least 100 varied photos per class for an initial experiment and more for a dependable result. Include different backgrounds, angles, lighting, and item conditions; avoid near-duplicate photos crossing splits. Never use private or scraped images without permission.

## 2. Install dependencies and prepare the split

From the project root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r outputs/model-training/requirements.txt
python outputs/model-training/prepare_dataset.py \
  --images work/waste-raw/images \
  --labels work/waste-raw/labels.csv \
  --output work/waste-processed
```

The preparation script checks labels, file formats, unreadable photos, duplicate image contents, and class coverage. It then creates reproducible, stratified train, validation, and test folders plus an item catalog. It stops if any of the four classes has fewer than three unique images; that is enough to split the files, not enough to train a useful model.

## 3. Fine-tune and evaluate

```sh
python outputs/model-training/train_model.py \
  --data work/waste-processed \
  --epochs 12 \
  --batch-size 24
```

The script uses CUDA when available, then Apple MPS, then CPU. It reports validation accuracy and macro F1 each epoch, keeps the best validation checkpoint, evaluates on the held-out test split, and exports:

- `outputs/models/waste-classifier/model.onnx`
- `outputs/models/waste-classifier/inference_config.json`
- `outputs/models/waste-classifier/item-catalog.json`
- `outputs/models/waste-classifier/metrics.json`

Review per-class precision, recall, F1, and the confusion matrix in `metrics.json`. A high overall accuracy can hide weak performance on hazardous items, so don’t rely on the model if it misses a safety-critical class. This workflow is not a substitute for collecting a larger, representative dataset or checking local disposal rules.

## 4. Use it in SortWise

The app checks for the exported ONNX model and catalog when served over HTTP. If those files are present, photo classification uses your fine-tuned model locally in the browser and text search can use the catalog entries from your labels. If no exported model is present, photo uploads continue to use the existing zero-shot fallback. Photos are not uploaded by either browser inference path.

Serve the app from the project’s `outputs/` directory so the browser can fetch the local model files:

```sh
python3 -m http.server 8000 --directory outputs
```

Then open `http://localhost:8000/`. Browser inference also loads ONNX Runtime Web from its CDN the first time a local model is used; later sessions may use the browser cache. Direct `file://` opening cannot load the exported ONNX files, so use the local server above.

## Important limitation

This model predicts one of four sorting streams from a photo. It is not an item detector or a language model, cannot inspect hidden materials, and can still make mistakes. The generated item catalog helps text search match the names you supplied; it does not train the chat assistant to answer unrestricted questions. Confirm uncertain or mixed-material items and follow municipal guidance, especially for hazardous waste.
