import numpy as np
import pandas as pd
import re

import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk
nltk.download('stopwords')


def tokenize(text):
    return re.findall(r'\b\w+\b', str(text).lower())

def tokenize_uni_bi_grams(text):
    tokens = re.findall(r'\b\w+\b', str(text).lower())
    bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams

def tokenize_bi_grams(text):
    tokens = re.findall(r'\b\w+\b', str(text).lower())
    bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    return bigrams

def preprocess_stopwords(text):
    stop_words = set(stopwords.words('english'))
    tokens = re.findall(r'\b[a-z]+\b', str(text).lower())
    tokens = [w for w in tokens if w not in stop_words]
    return tokens

def preprocess_stemming(text):
    ps = PorterStemmer()
    tokens = re.findall(r'\b[a-z]+\b', str(text).lower())
    tokens = [ps.stem(w) for w in tokens]
    return tokens

def preprocess_stem_stop(text):
    ps = PorterStemmer()
    stop_words = set(stopwords.words('english'))
    tokens = re.findall(r'\b[a-z]+\b', str(text).lower())
    tokens = [ps.stem(w) for w in tokens if w not in stop_words]
    return tokens



class NaiveBayes:
    def __init__(self):
        pass

    def fit(self, df, smoothening=1.0, class_col="label", text_col="content"):
        self.classes = np.sort(df[class_col].unique())
        self.class_count = len(self.classes)
        self.class_to_index = {c: i for i, c in enumerate(self.classes)}

        all_tokens = [token for tokens in df[text_col] for token in tokens]
        self.vocab = sorted(set(all_tokens))
        self.token_to_index = {t: i for i, t in enumerate(self.vocab)}
        vocab_size = len(self.vocab)

        self.occurences = np.zeros((self.class_count, vocab_size), dtype=np.float64)
        self.class_occurences = np.zeros(self.class_count, dtype=np.float64)

        exploded = df[[class_col, text_col]].explode(text_col)
        exploded["token_index"] = exploded[text_col].map(self.token_to_index)
        exploded["class_index"] = exploded[class_col].map(self.class_to_index)

        exploded = exploded.dropna(subset=["token_index"])

        counts = exploded.groupby(["class_index", "token_index"]).size().reset_index(name="count")

        class_idx = counts["class_index"].astype(int).to_numpy()
        token_idx = counts["token_index"].astype(int).to_numpy()
        count_vals = counts["count"].to_numpy()

        self.occurences[class_idx, token_idx] = count_vals

        class_counts = df[class_col].value_counts().sort_index()
        self.class_occurences = class_counts.to_numpy()

        self.occurences += smoothening

        self.log_phi = np.log(self.class_occurences) - np.log(np.sum(self.class_occurences))
        token_sums = np.sum(self.occurences, axis=1, keepdims=True)
        self.log_params = np.log(self.occurences) - np.log(token_sums)

    def predict(self, df, text_col="content", predicted_col="Predicted"):
        preds = np.zeros(len(df), dtype=int)

        for i in range(len(df)):
            tokens = df.iloc[i][text_col]
            token_indices = [self.token_to_index[t] for t in tokens if t in self.token_to_index]

            if not token_indices:
                preds[i] = self.classes[np.argmax(self.class_occurences)]
                continue

            log_probs = np.copy(self.log_phi)
            log_probs += np.sum(self.log_params[:, token_indices], axis=1)
            preds[i] = self.classes[np.argmax(log_probs)]

        df[predicted_col] = preds
        return df


class Implementer:
    def __init__(self):
        pass

    def simple_NB(self, train_df, test_df, smoothening, class_col, text_col):
        train_df[text_col] = train_df[text_col].apply(tokenize)
        nb = NaiveBayes()
        nb.fit(train_df, smoothening, class_col, text_col)

        test_df[text_col] = test_df[text_col].apply(tokenize)
        predicted = nb.predict(test_df, text_col=text_col, predicted_col="Predicted")
        predicted.to_csv(f"predict_simple_{text_col}.csv", index=False)
        accuracy = (predicted["Predicted"] == predicted["label"]).mean()
        print(f"Simple Naive Bayes Model Accuracy: {accuracy*100:.2f}%")

    def stopwords_NB(self, train_df, test_df, smoothening, class_col, text_col):
        train_df[text_col] = train_df[text_col].apply(preprocess_stopwords)
        nb = NaiveBayes()
        nb.fit(train_df, smoothening, class_col, text_col)

        test_df[text_col] = test_df[text_col].apply(preprocess_stopwords)
        predicted = nb.predict(test_df, text_col=text_col, predicted_col="Predicted")
        predicted.to_csv(f"predict_stopwords_{text_col}.csv", index=False)
        accuracy = (predicted["Predicted"] == predicted["label"]).mean()
        print(f"Stopword-Removed Model Accuracy: {accuracy*100:.2f}%")

    def stemmed_NB(self, train_df, test_df, smoothening, class_col, text_col):
        train_df[text_col] = train_df[text_col].apply(preprocess_stemming)
        nb = NaiveBayes()
        nb.fit(train_df, smoothening, class_col, text_col)

        test_df[text_col] = test_df[text_col].apply(preprocess_stemming)
        predicted = nb.predict(test_df, text_col=text_col, predicted_col="Predicted")
        predicted.to_csv(f"predict_stemmed_{text_col}.csv", index=False)
        accuracy = (predicted["Predicted"] == predicted["label"]).mean()
        print(f"Stemmed Model Accuracy: {accuracy*100:.2f}%")

    def stemmed_stopworded_NB(self, train_df, test_df, smoothening, class_col, text_col):
        train_df[text_col] = train_df[text_col].apply(preprocess_stem_stop)
        nb = NaiveBayes()
        nb.fit(train_df, smoothening, class_col, text_col)

        test_df[text_col] = test_df[text_col].apply(preprocess_stem_stop)
        predicted = nb.predict(test_df, text_col=text_col, predicted_col="Predicted")
        predicted.to_csv(f"predict_stem_stop_{text_col}.csv", index=False)
        accuracy = (predicted["Predicted"] == predicted["label"]).mean()
        print(f"Stemmed + Stopword-Removed Model Accuracy: {accuracy*100:.2f}%")

    def uni_bigrams_NB(self, train_df, test_df, smoothening, class_col, text_col):
        train_df[text_col] = train_df[text_col].apply(tokenize_uni_bi_grams)
        nb = NaiveBayes()
        nb.fit(train_df, smoothening, class_col, text_col)

        test_df[text_col] = test_df[text_col].apply(tokenize_uni_bi_grams)
        predicted = nb.predict(test_df, text_col=text_col, predicted_col="Predicted")
        predicted.to_csv(f"predict_unibigrams_{text_col}.csv", index=False)
        accuracy = (predicted["Predicted"] == predicted["label"]).mean()
        print(f"Unigram + Bigram Model Accuracy: {accuracy*100:.2f}%")

    def bigrams_NB(self, train_df, test_df, smoothening, class_col, text_col):
        train_df[text_col] = train_df[text_col].apply(tokenize_bi_grams)
        nb = NaiveBayes()
        nb.fit(train_df, smoothening, class_col, text_col)

        test_df[text_col] = test_df[text_col].apply(tokenize_bi_grams)
        predicted = nb.predict(test_df, text_col=text_col, predicted_col="Predicted")
        predicted.to_csv(f"predict_bigrams_{text_col}.csv", index=False)
        accuracy = (predicted["Predicted"] == predicted["label"]).mean()
        print(f"Bigram Model Accuracy: {accuracy*100:.2f}%")

    def title_content_combined_NB(self, train_df, test_df, smoothening, class_col='label', title_col='title', content_col='content'):
        train_df = train_df.copy()
        test_df = test_df.copy()

        # Best tokenizer for title: Unigram + Bigram
        train_df['title_tokens'] = train_df[title_col].apply(tokenize_uni_bi_grams)
        # Best tokenizer for content: Bigrams
        train_df['content_tokens'] = train_df[content_col].apply(tokenize_bi_grams)

        # Merge tokens for training
        train_df['combined_tokens'] = train_df['title_tokens'] + train_df['content_tokens']

        # Similarly for test set
        test_df['title_tokens'] = test_df[title_col].apply(tokenize_uni_bi_grams)
        test_df['content_tokens'] = test_df[content_col].apply(tokenize_bi_grams)
        test_df['combined_tokens'] = test_df['title_tokens'] + test_df['content_tokens']

        # Train Naive Bayes on combined tokens
        nb = NaiveBayes()
        nb.fit(train_df, smoothening=smoothening, class_col=class_col, text_col='combined_tokens')

        # Predict
        predicted = nb.predict(test_df, text_col='combined_tokens', predicted_col='Predicted')

        # Save predictions
        predicted.to_csv("predict_title_content_combined.csv", index=False)

        # Print accuracy
        accuracy = (predicted['Predicted'] == predicted[class_col]).mean()
        print(f"Accuracy (Title + Content combined): {accuracy*100:.2f}%")

    def title_content_seperate_NB(self, train_df, test_df, smoothening, class_col, title_col, content_col):
        # Tokenize title and content separately using best-performing tokenizers
        # title -> unigram+bigram, content -> bigram
        train_df[title_col] = train_df[title_col].apply(tokenize_uni_bi_grams)
        train_df[content_col] = train_df[content_col].apply(tokenize_bi_grams)
    
        test_df[title_col] = test_df[title_col].apply(tokenize_uni_bi_grams)
        test_df[content_col] = test_df[content_col].apply(tokenize_bi_grams)
    
        classes = np.sort(train_df[class_col].unique())
        class_to_index = {c: i for i, c in enumerate(classes)}
        class_count = len(classes)
    
        # Title vocab
        all_title_tokens = [t for tokens in train_df[title_col] for t in tokens]
        title_vocab = sorted(set(all_title_tokens))
        title_token_to_index = {t: i for i, t in enumerate(title_vocab)}
    
        # Content vocab
        all_content_tokens = [t for tokens in train_df[content_col] for t in tokens]
        content_vocab = sorted(set(all_content_tokens))
        content_token_to_index = {t: i for i, t in enumerate(content_vocab)}
    
        # Occurrence matrices
        title_occurences = np.zeros((class_count, len(title_vocab)), dtype=np.float64)
        content_occurences = np.zeros((class_count, len(content_vocab)), dtype=np.float64)
    
        class_counts = np.zeros(class_count, dtype=np.float64)
    
        # Fill title occurrences
        exploded_title = train_df[[class_col, title_col]].explode(title_col)
        exploded_title["token_index"] = exploded_title[title_col].map(title_token_to_index)
        exploded_title["class_index"] = exploded_title[class_col].map(class_to_index)
        exploded_title = exploded_title.dropna(subset=["token_index"])
        counts_title = exploded_title.groupby(["class_index", "token_index"]).size().reset_index(name="count")
        title_occurences[counts_title["class_index"].astype(int), counts_title["token_index"].astype(int)] = counts_title["count"]
    
        # Fill content occurrences
        exploded_content = train_df[[class_col, content_col]].explode(content_col)
        exploded_content["token_index"] = exploded_content[content_col].map(content_token_to_index)
        exploded_content["class_index"] = exploded_content[class_col].map(class_to_index)
        exploded_content = exploded_content.dropna(subset=["token_index"])
        counts_content = exploded_content.groupby(["class_index", "token_index"]).size().reset_index(name="count")
        content_occurences[counts_content["class_index"].astype(int), counts_content["token_index"].astype(int)] = counts_content["count"]
    
        # Class counts
        class_counts = train_df[class_col].value_counts().sort_index().to_numpy()
    
        # Laplace smoothing
        title_occurences += smoothening
        content_occurences += smoothening
    
        # Log priors
        log_phi = np.log(class_counts) - np.log(np.sum(class_counts))
    
        # Log likelihoods
        log_title_params = np.log(title_occurences) - np.log(np.sum(title_occurences, axis=1, keepdims=True))
        log_content_params = np.log(content_occurences) - np.log(np.sum(content_occurences, axis=1, keepdims=True))
    
        # Prediction
        preds = []
        for i in range(len(test_df)):
            title_tokens = test_df.iloc[i][title_col]
            content_tokens = test_df.iloc[i][content_col]
        
            title_indices = [title_token_to_index[t] for t in title_tokens if t in title_token_to_index]
            content_indices = [content_token_to_index[t] for t in content_tokens if t in content_token_to_index]
        
            log_probs = np.copy(log_phi)
            if title_indices:
                log_probs += np.sum(log_title_params[:, title_indices], axis=1)
            if content_indices:
                log_probs += np.sum(log_content_params[:, content_indices], axis=1)
        
            pred_class = classes[np.argmax(log_probs)]
            preds.append(pred_class)
    
        test_df["Predicted"] = preds
        test_df.to_csv("predict_title_content_seperate.csv", index=False)
    
        accuracy = (test_df["Predicted"] == test_df[class_col]).mean()
        print(f"Title+Content Separate Parameters NB Accuracy: {accuracy*100:.2f}%")
    
        


    def generate_wordcloud(self, df, class_col, text_col):
        for label in sorted(df[class_col].unique()):
            class_texts = df[df[class_col] == label][text_col]
            text = " ".join([" ".join(tokens) for tokens in class_texts])
            wc = WordCloud(background_color="white", max_words=2000,
                           width=800, height=600, colormap="viridis").generate(text)

            plt.figure(figsize=(10, 8))
            plt.imshow(wc, interpolation="bilinear")
            plt.axis("off")
            plt.title(f"Word Cloud for Class {label}", fontsize=16)
            plt.show()

            wc.to_file(f"wordcloud_class_{label}.png")


def accuracy_score(y_true, y_pred):
    """Simple accuracy: correct predictions / total"""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.sum(y_true == y_pred) / len(y_true)


def precision_recall_f1_per_class(y_true, y_pred):
    """Compute precision, recall, f1 for each class"""
    classes = sorted(np.unique(np.concatenate((y_true, y_pred))))
    metrics = {}

    for c in classes:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        metrics[c] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": np.sum(y_true == c)
        }

    return metrics


def weighted_average(metrics, classes):
    """Compute weighted average for precision, recall, f1"""
    total_support = sum(metrics[c]["support"] for c in classes)
    weighted = {}
    for key in ["precision", "recall", "f1"]:
        weighted[key] = sum(metrics[c][key] * metrics[c]["support"] for c in classes) / total_support
    return weighted


def classification_report(y_true, y_pred):
    """Prints a text-based report (like sklearn)"""
    metrics = precision_recall_f1_per_class(y_true, y_pred)
    classes = sorted(metrics.keys())
    weighted = weighted_average(metrics, classes)

    print(f"{'Class':<10}{'Precision':>10}{'Recall':>10}{'F1':>10}{'Support':>10}")
    for c in classes:
        vals = metrics[c]
        print(f"{str(c):<10}{vals['precision']:>10.2f}{vals['recall']:>10.2f}{vals['f1']:>10.2f}{vals['support']:>10}")

    print(f"\n{'Weighted Avg':<10}{weighted['precision']:>10.2f}{weighted['recall']:>10.2f}{weighted['f1']:>10.2f}{len(y_true):>10}")
    return metrics, weighted


class Analyzer:
    def __init__(self):
        self.results = []

    def evaluate(self, y_true, y_pred, model_name):
        """
        Compute accuracy, precision, recall, and F1-score manually
        and store the results in self.results.
        """
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        classes = np.unique(np.concatenate((y_true, y_pred)))

        metrics = {}
        for cls in classes:
            tp = np.sum((y_true == cls) & (y_pred == cls))
            fp = np.sum((y_true != cls) & (y_pred == cls))
            fn = np.sum((y_true == cls) & (y_pred != cls))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

            metrics[cls] = {'precision': precision, 'recall': recall, 'f1': f1}

        # Weighted / macro averages
        accuracy = np.sum(y_true == y_pred) / len(y_true)
        avg_precision = np.mean([m['precision'] for m in metrics.values()])
        avg_recall = np.mean([m['recall'] for m in metrics.values()])
        avg_f1 = np.mean([m['f1'] for m in metrics.values()])

        # Save results
        self.results.append({
            'Model': model_name,
            'Accuracy': round(accuracy*100, 2),
            'Precision': round(avg_precision*100, 2),
            'Recall': round(avg_recall*100, 2),
            'F1-Score': round(avg_f1*100, 2)
        })

    def analyse_csvs(self, csv_files):
        """
        csv_files: dict of {model_name: path_to_csv}
        Each CSV has columns 'Predicted' and 'label'.
        """
        self.results = []  # reset

        for model_name, path in csv_files.items():
            try:
                df = pd.read_csv(path)
                if 'Predicted' not in df.columns or 'label' not in df.columns:
                    print(f"CSV {path} missing required columns.")
                    continue

                y_true = df['label']
                y_pred = df['Predicted']
                self.evaluate(y_true, y_pred, model_name)
            except Exception as e:
                print(f"Error processing {model_name} ({path}): {e}")

        # Return results sorted by Accuracy
        results_df = pd.DataFrame(self.results).sort_values(by="Accuracy", ascending=False)
        print("\n===== COMPARISON TABLE =====")
        print(results_df.to_string(index=False))
        return results_df
    
    def run_all(self,train_df,test_df,smoothening,class_col,text_col):
        implementer = Implementer()

        models = {
            "Unigram": implementer.simple_NB,
            "Stemmed": implementer.stemmed_NB,
            "Stopwords Removed": implementer.stopwords_NB,
            "Stemmed + Stopwords": implementer.stemmed_stopworded_NB,
            "Unigram + Bigram": implementer.uni_bigrams_NB,
            "Bigrams":implementer.bigrams_NB
        }

        for name, model in models.items():
            try:
                predicted_df = model(
                    train_df.copy(), test_df.copy(),
                    smoothening=smoothening, class_col=class_col, text_col=text_col
                )
                if predicted_df is None:
                    continue

                y_true = np.array(predicted_df[class_col])
                y_pred = np.array(predicted_df["Predicted"])
                self.evaluate(y_true, y_pred, name)

            except Exception as e:
                print(f"Error running {name}: {e}")
    
    def random_baseline(self, df, class_col="label"):
        classes = df[class_col].unique()
        n = len(df)
        random_preds = np.random.choice(classes, n)
        accuracy = np.mean(random_preds == df[class_col].values)
        print(f"Random Prediction Accuracy: {accuracy*100:.2f}%")
        return accuracy

    def positive_baseline(self, df, class_col="label", positive_class=None):

        if positive_class is None:
            positive_class = df[class_col].mode()[0]
        preds = np.array([positive_class] * len(df))
        accuracy = np.mean(preds == df[class_col].values)
        print(f"All-{positive_class} Baseline Accuracy: {accuracy*100:.2f}%")
        return accuracy

    def baseline_comparison(self, predicted_csv, class_col="label", predicted_col="Predicted"):

        df = pd.read_csv(predicted_csv)
        if predicted_col not in df.columns or class_col not in df.columns:
            print("CSV must contain both predicted and true label columns.")
            return None

        model_acc = np.mean(df[predicted_col].values == df[class_col].values)
        random_acc = self.random_baseline(df, class_col)
        positive_acc = self.positive_baseline(df, class_col)

        print(f"\nModel Accuracy: {model_acc*100:.2f}%")
        print(f"Improvement over Random: {model_acc - random_acc:.4f} ({(model_acc - random_acc)*100:.2f}%)")
        print(f"Improvement over Positive Baseline: {model_acc - positive_acc:.4f} ({(model_acc - positive_acc)*100:.2f}%)")

        return {
            "model_acc": model_acc,
            "random_acc": random_acc,
            "positive_acc": positive_acc,
            "improvement_random": model_acc - random_acc,
            "improvement_positive": model_acc - positive_acc
        }
    
    def confusion_matrix(self, predicted_csv, class_col="label", predicted_col="Predicted"):

        df = pd.read_csv(predicted_csv)

        classes = sorted(df[class_col].unique())
        n_classes = len(classes)
        class_to_idx = {c: i for i, c in enumerate(classes)}

        # Initialize matrix
        cm = np.zeros((n_classes, n_classes), dtype=int)

        # Fill confusion matrix
        for true, pred in zip(df[class_col], df[predicted_col]):
            i = class_to_idx[true]
            j = class_to_idx[pred]
            cm[i, j] += 1

        return cm, classes
    
    


    def plot_confusion_matrix(self, cm, classes, title="Confusion Matrix", cmap=plt.cm.Blues):

        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest', cmap=cmap)
        plt.title(title, fontsize=16)
        plt.colorbar()

        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=45)
        plt.yticks(tick_marks, classes)

        # Annotate each cell with count
        for i in range(len(classes)):
            for j in range(len(classes)):
                plt.text(j, i, format(cm[i, j], 'd'),horizontalalignment="center",color="white" if cm[i, j] > cm.max() / 2 else "black",fontsize=12)

        plt.ylabel('True label', fontsize=12)
        plt.xlabel('Predicted label', fontsize=12)
        plt.tight_layout()
        plt.show()



outputs = {
    "Simple Title": "predict_simple_title.csv",
    "Stemmed Title": "predict_stemmed_title.csv",
    "Stopwords Removed Title": "predict_stopwords_title.csv",
    "Stemmed + Stopwords Title": "predict_stem_stop_title.csv",
    "Unigram + Bigram Title": "predict_unibigrams_title.csv",
    "Bigrams":"predict_bigrams_title.csv",
    "Simple": "predict_simple.csv",
    "Stemmed": "predict_stemmed.csv",
    "Stopwords Removed": "predict_stopwords.csv",
    "Stemmed + Stopwords": "predict_stem_stop.csv",
    "Unigram + Bigram": "predict_unibigrams.csv",
    "Bigrams":"predict_bigrams.csv",
    "Title Content Seperate":"predict_title_content_seperate.csv",
    "Title Content Combined":"predict_title_content_combined.csv"
}

# analyzer = Analyzer()
# cm, classes = analyzer.confusion_matrix("predict_title_content_seperate.csv")  # computes cm

# analyzer.plot_confusion_matrix(cm, classes, title="Best Model Confusion Matrix")


#We observe that the best performing tokenization is bigrams for content and unigram+bigram for title and we will create a function that does that
train=pd.read_csv("train.csv")
test=pd.read_csv("test.csv")
implementer = Implementer()
implementer.simple_NB(train.copy(), test.copy(), smoothening=1.0, class_col="label", text_col="content")


