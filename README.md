# **MLP_for_Classification**

This repository provides tools to train and make predictions using a
Multi-Layer Perceptron (MLP) for classification tasks, implemented with
PyTorch. You can use this framework for binary or multiclass classification problems.

Before training, make sure your dataset is properly preprocessed, including:

- Encoding categorical features into numeric form (e.g., one-hot or label encoding).
- Handling missing values, irrelevant values, and outliers.
- Ensuring the target column contains valid class labels.

As an example, the dataset provided in this repository is from Kaggle:

[🔗 Mobile Price Classification Dataset](https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification)

------------------------------------------------------------------------

## **📦 Installation**

Install the required dependencies:

``` bash
pip3 install -r requirements.txt
```

------------------------------------------------------------------------

## **🚀 Training the Model**

To train the model, use the `train.py` script.\
This script requires a configuration file `config.yaml`.\
An example can be found in the `config/` directory:

``` yaml
data:
  path: "dataset/mobile_phone_price.csv"
  target_column: "price_range"   
  test_size: 0.2
  num_classes: 4        

training:
  num_epochs: 500
  batch_size: 16
  learning_rate: 0.001
  patience: null

model:
  hidden_layers: [16, 8]
  activation: "tanh"
  task: "multiclass"          
```

### 🔧 Configuration Notes:

-   Adjust `data.path` to your dataset location.
-   `target_column` must point to the label column.
-   `num_classes` must match the number of unique classes in your
    target.
-   The `activation` parameter supports `"sigmoid"`, `"relu"`, `"tanh"`.
-   Other parameters can be adjusted as needed to achieve the best model performance.

------------------------------------------------------------------------

### ▶️ Running the Training Script

Once the configuration file is ready, train the model with:

``` bash
python3 train.py --config config/config.yaml
```

By default, the script saves results under `results/` with an
auto-generated model folder (e.g., `model_1`).\
You can specify your own folder:

``` bash
python3 train.py --config config/config.yaml --output results/my_model
```

Training will display logs like:

    Starting training for 500 epochs with batch size 16
    Epoch [1/500], Train Loss: 1.368518, Test Loss: 1.279300 (Best)
    Epoch [2/500], Train Loss: 1.138888, Test Loss: 0.968350 (Best)
    Epoch [3/500], Train Loss: 0.854088, Test Loss: 0.763017 (Best)
    Epoch [4/500], Train Loss: 0.709094, Test Loss: 0.655923 (Best)
    ...

------------------------------------------------------------------------

## **🧪 Predicting with the Model**

Once training is complete, use `predict.py` to run inference and
evaluate classification metrics.

### ▶️ Example command:

``` bash
python predict.py \
  --model results/model_1/best_model/model_full.pth \
  --scaler-x results/model_1/scaler_X.pkl \
  --input dataset/test_mobile_phone_price.csv \
  --task multiclass \
  --num-classes 4 \
  --target-col "price_range"
```

### ⚙️ Key Arguments

-   `--model` → path to trained `.pth` model\
-   `--scaler-x` → feature scaler\
-   `--input` → CSV file with features + labels\
-   `--target-col` → column with ground-truth labels\
-   `--task` → `"binary"` or `"multiclass"`\
-   `--num-classes` → required if `multiclass`

Check all arguments:

``` bash
python3 predict.py -h
```

------------------------------------------------------------------------

### 📤 Prediction Output

The script saves predictions + metrics into an Excel file (default:
`predictions.xlsx`).

**Sheet 1: Predictions** \* **Predicted Label** \* **Actual Label**

**Sheet 2: Metrics** \* **Accuracy** \* **Precision (weighted)** \*
**Recall (weighted)** \* **F1-score**

Console output also shows:

    ✅ Predictions and metrics saved to predictions.xlsx

    📊 Evaluation Metrics:
     Accuracy   0.8450
     Precision  0.8422
     Recall     0.8450
     F1-score   0.8418

    Detailed Report:
                  precision    recall  f1-score   support
               0       0.85      0.83      0.84       300
               1       0.84      0.86      0.85       320
               2       0.83      0.85      0.84       380

------------------------------------------------------------------------

## **📌 Notes**

-   For **classification**, the target column must contain
    integer-encoded labels.\
    If your dataset has string labels, preprocess them (e.g.,
    `LabelEncoder`).\
-   For **binary classification**, `num_classes` can be omitted, and
    `--task binary` will be enough.\
-   Model export to **ONNX** is supported --- useful for C++ deployment
    with ONNX Runtime.