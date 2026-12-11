# SortWise waste image classifier

This browser-ready MobileNetV3-Small was fine-tuned from Torchvision ImageNet weights on 769 images from [Mayank14/Multi-Class-Waste-Image-Classification-Dataset](https://huggingface.co/datasets/Mayank14/Multi-Class-Waste-Image-Classification-Dataset), which declares a CC BY 2.5 license. Please retain attribution and review that license before redistributing the dataset or this derived model.

## Label mapping

| SortWise label | Source dataset folders |
| --- | --- |
| `wet` | Organic waste |
| `dry` | General waste |
| `recyclable` | Plastic, paper and cardboard, glass, metal |
| `hazardous` | Electronic, medicinal, hazardous |

The mappings are broad approximations. For example, the dataset's general-waste folder does not represent all residual dry items. Whether a material is accepted for recycling depends on local collection rules.

## Evaluation

The source images were split into train/validation/test partitions with a fixed seed. The held-out test split contains 116 images and reached **85.3% accuracy** and **0.804 macro F1**. Per-class test recall: dry 0.625 (5/8), hazardous 0.816 (31/38), recyclable 0.911 (51/56), wet 0.857 (12/14). The dry class has very few examples, so its estimate is especially uncertain. Validation accuracy was 89.7% (macro F1 0.858); use the test result as the less biased estimate.

This is a prototype image classifier, not a universal object recognizer or a safety-certified hazardous-waste detector. It can misclassify unseen items and cannot infer hidden materials or contamination. Use the app's confidence threshold and confirm uncertain/mixed items with their materials and local guidance.

## Files

- `model.onnx` — browser inference model.
- `inference_config.json` — input normalization and output label order.
- `item-catalog.json` — source category names for text search; it is not an open-ended language model.
- `metrics.json` — complete validation and held-out test metrics.
