# Corn Leaf Disease Classification

A PyTorch image classifier that fine-tunes ResNet-18 to distinguish blight, common rust, gray leaf spot and healthy corn leaves.

## Prepare the images

Download the [corn and maize leaf dataset](https://www.kaggle.com/datasets/smaranjitghose/corn-or-maize-leaf-disease-dataset). Extract the class folders directly under `dataset/` in the repository root.

[Training](train_model.py) uses the alphabetical folder order from TorchVision ImageFolder. Check that the order matches the labels in [predict.py](predict.py) before interpreting predictions.

```text
dataset/
├── Blight/
├── Common_Rust/
├── Gray_Leaf_Spot/
└── Healthy/
```

## Train and evaluate

In a Python virtual environment, run

```sh
python -m pip install torch torchvision numpy matplotlib seaborn scikit-learn pillow
python train_model.py
python evaluate.py
python predict.py
```

Training starts from ImageNet weights, splits the images 80/20 and writes the best checkpoint to `best_model.pth`. The prediction script reads [test_image2.jpeg](test_image2.jpeg) by default.

**Interpreting results** — [evaluate.py](evaluate.py) reads the entire dataset directory, including training images. Its confusion matrix and classification report describe that collection. Use a separate test set to estimate performance on unseen leaves.

## Optional rule-based labels

Install `opencv-python` and `pandas`, then run `python auto_label.py` to generate `auto_labels.csv`. This is a separate experiment. The training script reads folder labels directly.
