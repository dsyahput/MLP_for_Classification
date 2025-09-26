import argparse
import pandas as pd
import os
from utils.predictor import ClassificationPredictor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


def main():
    """Make predictions with a trained classification model (tanpa menyimpan probabilitas)."""
    parser = argparse.ArgumentParser(description="Make predictions with a trained classification model.")
    parser.add_argument("--model", type=str, required=True, help="Path to the saved model file")
    parser.add_argument("--scaler-x", type=str, required=True, help="Path to the saved feature scaler")
    parser.add_argument("--input", type=str, required=True, help="Path to input CSV file with features and expected labels")
    parser.add_argument("--output", type=str, default="predictions.xlsx", help="Base path to save predictions (e.g., predictions.xlsx)")
    parser.add_argument("--task", type=str, default="multiclass", choices=["binary", "multiclass"], help="Classification task type")
    parser.add_argument("--num-classes", type=int, default=None, help="Number of classes (needed for multiclass)")
    parser.add_argument("--target-col", type=str, default="Expected", help="Name of the column in input CSV with expected labels")
    
    args = parser.parse_args()
    
    try:
        predictor = ClassificationPredictor(args.model, args.scaler_x, task=args.task, num_classes=args.num_classes)
        
        input_data = pd.read_csv(args.input)
        print(f"Loaded input data with shape: {input_data.shape}")

        if args.target_col not in input_data.columns:
            raise ValueError(f"Target column '{args.target_col}' not found in input CSV.")

        # Extract features and labels
        features = input_data.drop(columns=[args.target_col])
        expected = input_data[args.target_col].values
        
        preds, _ = predictor.predict(features)

        accuracy = accuracy_score(expected, preds)
        precision = precision_score(expected, preds, average="weighted", zero_division=0)
        recall = recall_score(expected, preds, average="weighted", zero_division=0)
        f1 = f1_score(expected, preds, average="weighted", zero_division=0)

        results = pd.DataFrame({
            "Sample": range(1, len(preds) + 1),
            "Predicted Label": preds,
            "Actual Label": expected
        })

        metrics_df = pd.DataFrame({
            "Metric": ["Accuracy", "Precision", "Recall", "F1-score"],
            "Value": [accuracy, precision, recall, f1]
        })

        excel_output_path = os.path.splitext(args.output)[0] + ".xlsx"
        with pd.ExcelWriter(excel_output_path) as writer:
            results.to_excel(writer, index=False, sheet_name="Predictions")
            metrics_df.to_excel(writer, index=False, sheet_name="Metrics")
        
        print(f"\n✅ Predictions and metrics saved to {excel_output_path}\n")
        print("📊 Evaluation Metrics:")
        print(metrics_df.to_string(index=False))
        print("\nDetailed Report:")
        print(classification_report(expected, preds, zero_division=0))
        
    except Exception as e:
        print(f"❌ Error during prediction: {str(e)}")
        raise


if __name__ == "__main__":
    main()
