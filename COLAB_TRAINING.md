# Train and install the resume role classifier

The app can use a scikit-learn text-classification pipeline trained in Google Colab to predict a career role from the full resume text. Job-description similarity and skill matching remain unchanged.

## Prepare the training data

The supplied sample dataset is [`data/resume_dataset.csv`](data/resume_dataset.csv). To add more training examples, use the same two-column format; [`data/resume_role_training_template.csv`](data/resume_role_training_template.csv) is an empty template:

- `resume_text`: plain-text resume content.
- `career_role`: the correct role label, consistently spelled (for example, `Data Analyst`).

Use resumes you have permission to use. Remove names, email addresses, phone numbers, and other personally identifying information before training. Include multiple varied examples for every role. At least two examples per role are needed to create the notebook's stratified holdout split; more examples are recommended for a meaningful evaluation.

## Train in Colab

1. Open [`colab/train_role_classifier.ipynb`](colab/train_role_classifier.ipynb) in Google Colab.
2. Run each cell in order and upload `data/resume_dataset.csv` (or your expanded dataset) when prompted.
3. Review the holdout accuracy and per-role report. Improve the labeled data if role results are weak or uneven.
4. Run the final cell to download `career_role_model.pkl`.

The notebook evaluates on a stratified holdout split, then refits the same TF-IDF and logistic-regression pipeline on all labeled rows before exporting. The resulting artifact contains the text preprocessing and classifier together.

## Install the exported model

Copy the downloaded `career_role_model.pkl` into the project's `models/` directory (create it if needed), then restart the Flask app. `MLService` loads this model at initialization and uses it to predict from the full extracted resume text. Existing job matching remains based on the application's current job descriptions.

The notebook prints its scikit-learn version. Keep the Colab and application scikit-learn versions aligned when training and serving serialized models.

If the exported file is absent or cannot be loaded, the app logs the load failure and continues to use its existing skills-based fallback classifier. If a loaded model fails during prediction, evaluation reports an error.
