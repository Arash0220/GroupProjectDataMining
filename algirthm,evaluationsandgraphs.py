import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC 
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
import seaborn as sns
import numpy as np

df = pd.read_csv("final_gp_cleaned_data.csv")
print (f"Dataset shape: {df.shape}")

X = df.drop(columns=['y'])
y = df['y']


#putting 20% of the data for testing, but the startification of yes and no is forced t be the same ratio in both train and test sets.
#random state is 42, instead of blank so everytime script is run, the split is the same
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"[INFO] train: {X_train.shape[0]} | test: {X_test.shape[0]}")

# dict of the 4 required classifiers. kept default params to keep comparison fair
models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'SVM': SVC(kernel='linear', random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB()
}

# loop through each model, train it, predict, and grab metrics
results = []
for name, model in models.items():
    print(f"\n--- Running {name} ---")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)


   # standard classification metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    #5-fold cross-validation on training data. catches overfitting before test set
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    cv_mean = cv_scores.mean()

    results.append([name, acc, prec, rec, f1, cv_mean])
    print(f"Test Acc: {acc:.3f} | CV Acc: {cv_mean:.3f}")
    print(classification_report(y_test, y_pred))

# build a clean summary table for the report
summary_df = pd.DataFrame(results, columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'CV Accuracy'])
print("\n=== MODEL COMPARISON ===")
print(summary_df.to_string(index=False))

# quick bar chart. saves directly to png so you can drop it into the report
plt.figure(figsize=(8, 5))
plt.bar(summary_df['Model'], summary_df['Accuracy'], color=['#4e79a7', '#f28e2b', '#59a14f', '#e15759'])
plt.title('Model Accuracy Comparison')
plt.xlabel('Algorithm')
plt.ylabel('Accuracy')
plt.ylim(0.7, 1.0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300)
print("\n[DONE] saved model_comparison.png")
plt.show()

# --- FIGURE 2: Grouped bar chart for all metrics ---
metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(metrics_to_plot))  # label locations
width = 0.2  # width of each bar group

fig, ax = plt.subplots(figsize=(10, 6))

# plot a set of bars for each model
for idx, model_name in enumerate(summary_df['Model']):
    values = [
        summary_df.iloc[idx]['Accuracy'],
        summary_df.iloc[idx]['Precision'],
        summary_df.iloc[idx]['Recall'],
        summary_df.iloc[idx]['F1-Score']
    ]
    ax.bar(x + idx * width, values, width, label=model_name)

ax.set_xlabel('Metrics')
ax.set_ylabel('Score')
ax.set_title('All Metrics Comparison Across Models')
ax.set_xticks(x + width * 1.5)  # center the labels
ax.set_xticklabels(metrics_to_plot)
ax.legend()
ax.set_ylim(0, 1)
ax.grid(axis='y', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig('grouped_metrics.png', dpi=300)
print("[DONE] saved grouped_metrics.png")
plt.show()

# --- FIGURE 3: Confusion matrices for all 4 models ---
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()  # makes it easier to loop through

for idx, (name, model) in enumerate(models.items()):
    # get predictions for test set
    y_pred = model.predict(X_test)
    
    # compute confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # plot heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx])
    axes[idx].set_title(f'{name} - Confusion Matrix')
    axes[idx].set_xlabel('Predicted')
    axes[idx].set_ylabel('Actual')

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=300)
print("[DONE] saved confusion_matrices.png")
plt.show()