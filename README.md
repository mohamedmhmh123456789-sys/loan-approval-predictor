# Loan Approval Predictor

A logistic regression model that predicts whether a loan application will be approved, built on the 614-application loan prediction dataset.

**Team project.** The loan approval work was done by a team of three. This repository holds the notebook as I worked on it, and the write-up below describes what it does. The team's deployed version is at https://loan-predictor-team.vercel.app/.

The interesting result is not the 85% accuracy. It is that the model misses almost half of the rejections, and that is the failure a lender would actually care about.

## The data

614 applications, 13 columns: applicant and co-applicant income, loan amount, loan term, credit history, and categorical fields for gender, married, dependents, education, self-employed and property area. The target is `Loan_Status`, Y or N.

The classes are imbalanced: roughly 69% of the applications in the dataset are approved. That single fact explains most of what follows.

## Cleaning

- **Missing values.** Credit_History is missing 50 times, Self_Employed 32, LoanAmount 22, Dependents 15, Loan_Amount_Term 14, Gender 13, Married 3. Categoricals are filled with the mode, Dependents is mapped to 0-3 and filled with the median, LoanAmount with the median.
- **Outliers.** IQR fences (Q1 - 1.5*IQR, Q3 + 1.5*IQR) on ApplicantIncome, CoapplicantIncome and LoanAmount, applied by clipping rather than by dropping rows, so no application is lost.
- **Encoding.** Binary columns mapped to 0/1, Property_Area one-hot encoded, Loan_ID dropped.
- **Duplicates.** None.
- Boxplots before and after the clipping, a correlation heatmap, and a scatter of applicant income against loan amount coloured by outcome.

## The model

`Pipeline([SimpleImputer(median), StandardScaler, LogisticRegression(max_iter=1000)])`, on a stratified 80/20 split with `random_state=42`: 491 rows to train, 123 to test.

**Test accuracy: 0.8537.**

| | precision | recall | f1-score | support |
|---|---|---|---|---|
| Rejected (N) | 0.95 | 0.55 | 0.70 | 38 |
| Approved (Y) | 0.83 | 0.99 | 0.90 | 85 |

### The recall on rejections is the real result

Of the 38 applications in the test set that were actually rejected, the model found 21 and let 17 through. It flagged only 22 applications as rejections at all, and 21 of those were right.

So the model approves almost everything. At 85% accuracy it looks good, but a model that approved every single application would score about 69% on this dataset without learning anything. Accuracy is being carried by the majority class.

For a lender the two mistakes do not cost the same. A missed rejection is a loan that should not have been made. A missed approval is a customer who walks away. The number worth optimising here is recall on rejections, and 0.55 is not a number anyone should lend on.

### What I would do next

- **Fix the class balance.** `class_weight="balanced"` or resampling, then judge the model on recall for the rejected class instead of accuracy.
- **Try a tree model.** Random Forest or Gradient Boosting usually handle this kind of small tabular data better than a linear model, and give feature importances that say how much Credit_History is doing the work.
- **Move the clipping inside the pipeline.** The IQR fences are computed on the whole dataset before the split, so the test rows influence them slightly. Fitting them on the training split only would make the evaluation clean.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook loan_approval_predictor.ipynb
```

The first cell reads `train_u6lujuX_CVtuZ9i.csv` from the notebook's own folder. That CSV is not in this repo: it is the training file from the Kaggle Loan Prediction Problem dataset, so download it and drop it next to the notebook. Every cell runs top to bottom after that, and the outputs are saved in the notebook.
