import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings
warnings.filterwarnings('ignore')

class NaiveBayesClassifier:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.class_priors = {}
        self.feature_probs = {}
        self.classes = None
        
    def fit(self, X, y):
        self.classes = np.unique(y)
        n_samples = X.shape[0]
        n_features = X.shape[1]
        
        for c in self.classes:
            X_c = X[y == c]
            n_samples_c = X_c.shape[0]
            
            self.class_priors[c] = n_samples_c / n_samples
            
            feature_counts = np.asarray(X_c.sum(axis=0)).flatten()
            total_count = feature_counts.sum()
            
            self.feature_probs[c] = (feature_counts + self.alpha) / (total_count + self.alpha * n_features)
            
        return self
    
    def predict(self, X):
        predictions = []
        
        for i in range(X.shape[0]):
            x = X[i]
            class_scores = {}
            
            for c in self.classes:
                log_prior = np.log(self.class_priors[c])
                x_array = x.toarray().flatten()
                log_likelihood = np.sum(x_array * np.log(self.feature_probs[c]))
                class_scores[c] = log_prior + log_likelihood
            
            predicted_class = max(class_scores, key=class_scores.get)
            predictions.append(predicted_class)
            
        return np.array(predictions)
    
    def predict_proba(self, X):
        probas = []
        
        for i in range(X.shape[0]):
            x = X[i]
            class_scores = {}
            
            for c in self.classes:
                log_prior = np.log(self.class_priors[c])
                x_array = x.toarray().flatten()
                log_likelihood = np.sum(x_array * np.log(self.feature_probs[c]))
                class_scores[c] = log_prior + log_likelihood
            
            scores = np.array(list(class_scores.values()))
            max_score = np.max(scores)
            exp_scores = np.exp(scores - max_score)
            probs = exp_scores / np.sum(exp_scores)
            
            probas.append(probs)
            
        return np.array(probas)


def train_test_split_custom(X, y, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    
    indices = np.arange(len(X))
    
    unique_classes = np.unique(y)
    train_indices = []
    test_indices = []
    
    for c in unique_classes:
        class_indices = indices[y == c]
        np.random.shuffle(class_indices)
        
        n_test = int(len(class_indices) * test_size)
        
        test_indices.extend(class_indices[:n_test])
        train_indices.extend(class_indices[n_test:])
    
    train_indices = np.array(train_indices)
    test_indices = np.array(test_indices)
    
    np.random.shuffle(train_indices)
    np.random.shuffle(test_indices)
    
    X_train = X.iloc[train_indices].reset_index(drop=True)
    X_test = X.iloc[test_indices].reset_index(drop=True)
    y_train = y[train_indices]
    y_test = y[test_indices]
    
    return X_train, X_test, y_train, y_test


def calculate_confusion_matrix(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return tn, fp, fn, tp

def calculate_accuracy(y_true, y_pred):
    correct = np.sum(y_true == y_pred)
    total = len(y_true)
    return correct / total

def calculate_precision(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    if tp + fp == 0:
        return 0.0
    return tp / (tp + fp)

def calculate_recall(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    if tp + fn == 0:
        return 0.0
    return tp / (tp + fn)

def calculate_f1_score(precision, recall):
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)

def calculate_roc_auc(y_true, y_proba):
    n = len(y_true)
    
    sorted_indices = np.argsort(-y_proba)
    y_true_sorted = y_true[sorted_indices]
    
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    
    if n_pos == 0 or n_neg == 0:
        return 0.5
    
    tpr_values = [0]
    fpr_values = [0]
    
    tp = 0
    fp = 0
    
    for i in range(n):
        if y_true_sorted[i] == 1:
            tp += 1
        else:
            fp += 1
        
        tpr = tp / n_pos
        fpr = fp / n_neg
        
        tpr_values.append(tpr)
        fpr_values.append(fpr)
    
    auc = 0.0
    for i in range(len(fpr_values) - 1):
        width = fpr_values[i + 1] - fpr_values[i]
        height = (tpr_values[i + 1] + tpr_values[i]) / 2
        auc += width * height
    
    return auc


print("=" * 70)
print("FAKE NEWS CLASSIFICATION - NAIVE BAYES")
print("=" * 70)



df = pd.read_csv('merged_labeled.csv')
df = df.dropna()

print(f"\nDataset: {df.shape[0]} samples, {df.shape[1]} features")
print(f"Class distribution: {dict(df['label'].value_counts())}")

X = df['title_text']
y = df['label'].values

X_train, X_test, y_train, y_test = train_test_split_custom(X, y, test_size=0.2, random_state=42)

print(f"Train/Test split: {len(X_train)}/{len(X_test)} samples")

tfidf = TfidfVectorizer(max_features=5000, min_df=2, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print(f"TF-IDF features: {X_train_tfidf.shape[1]} (max_features=5000, min_df=2, ngram_range=(1,2))")

nb_model = NaiveBayesClassifier(alpha=1.0)
nb_model.fit(X_train_tfidf, y_train)

y_pred_train = nb_model.predict(X_train_tfidf)
y_pred_test = nb_model.predict(X_test_tfidf)

print("\n" + "=" * 70)
print("RESULTS")
print("=" * 70)

test_accuracy = calculate_accuracy(y_test, y_pred_test)
precision = calculate_precision(y_test, y_pred_test)
recall = calculate_recall(y_test, y_pred_test)
f1 = calculate_f1_score(precision, recall)

y_pred_proba = nb_model.predict_proba(X_test_tfidf)
roc_auc = calculate_roc_auc(y_test, y_pred_proba[:, 1])

print(f"\nAccuracy: {test_accuracy:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1-Score: {f1:.4f} | ROC-AUC: {roc_auc:.4f}")

tn, fp, fn, tp = calculate_confusion_matrix(y_test, y_pred_test)
print(f"\nConfusion Matrix:")
print(f"  [[TN={tn}, FP={fp}], [FN={fn}, TP={tp}]]")

print("\n" + "=" * 70)
