# CornDiseaseDetection

Download the dataset from this link https://www.kaggle.com/datasets/smaranjitghose/corn-or-maize-leaf-disease-dataset?resource=download

And add a folder named dataset in this directory, then transfer the content in downloaded zipped dataset

## Running the Project

Step 1: Auto-label Dataset (Rule-Based Annotation)

```bash
python auto_label.py
```

This generates a CSV file mapping images to labels using simple rules (color, lesion shape, etc.).

Step 2: Train the Model

```bash
python train_model.py
```

Trains a ResNet18 model on the dataset. Model checkpoints will be saved in the `models/` folder.

Step 3: Evaluate the Model

```bash
python evaluate.py
```

Outputs confusion matrix, classification report, and accuracy.

Step 4: Predict on New Images

```bash
python predict.py --image path/to/test_image.jpg
```

Example:

```bash
python predict.py --image samples/disease1.jpg
```
