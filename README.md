# Hate Speech Detection Using Machine Learning

## 📌 Project Overview

This project uses **Natural Language Processing (NLP)** and **Machine Learning** to detect hate speech in tweets.

The system takes tweet text as input, preprocesses the text, converts it into numerical features using **TF-IDF**, and uses **Logistic Regression** to classify the tweet.

The project also includes **Exploratory Data Analysis (EDA)** and **hyperparameter tuning** to improve the performance of the classification model.

---

## 🎯 Objective

The main objective of this project is to automatically classify tweets into:

* **0 → Non-Hate Speech**
* **1 → Hate Speech**

The model learns patterns from previously labelled tweets and uses those patterns to predict whether a new tweet contains hate speech.

---

## 📊 Dataset

The project uses a labelled Twitter dataset containing the following columns:

| Column  | Description                                                   |
| ------- | ------------------------------------------------------------- |
| `id`    | Unique identifier for each tweet                              |
| `label` | Target class: `0` for non-hate speech and `1` for hate speech |
| `tweet` | Text content of the tweet                                     |

The original training dataset contains **31,962 tweets**. After preprocessing and removing duplicate tweets, the notebook works with **29,345 unique tweets**.

Example:

```text
id    label    tweet
1     0        @user when a father is dysfunctional...
14    1        @user #cnn calls #michigan middle school...
```

The dataset is stored in:

```text
train.csv
```

---

## 🔄 Project Workflow

```text
                ┌─────────────────┐
                │   Twitter Data  │
                └────────┬────────┘
                         ↓
                ┌─────────────────┐
                │ Data Cleaning   │
                └────────┬────────┘
                         ↓
                ┌─────────────────┐
                │ Tokenization    │
                │ Stopword Removal│
                └────────┬────────┘
                         ↓
                ┌─────────────────┐
                │ Duplicate       │
                │ Removal         │
                └────────┬────────┘
                         ↓
                ┌─────────────────┐
                │ TF-IDF Feature  │
                │ Extraction      │
                └────────┬────────┘
                         ↓
                ┌─────────────────┐
                │ Logistic        │
                │ Regression      │
                └────────┬────────┘
                         ↓
                ┌─────────────────┐
                │ Prediction &    │
                │ Evaluation      │
                └─────────────────┘
```

---

## 🧹 Text Preprocessing

Tweets contain a lot of unnecessary information such as URLs, mentions, hashtags, punctuation and stopwords. Therefore, the tweets are cleaned before training the model.

The notebook performs the following preprocessing steps:

### 1. Convert text to lowercase

```python
tweet = tweet.lower()
```

This ensures that words such as:

```text
HATE
Hate
hate
```

are treated consistently.

### 2. Remove URLs

URLs are removed using regular expressions.

### 3. Remove mentions and hashtag symbols

For example:

```text
@user #hate
```

is cleaned before further processing.

### 4. Remove punctuation and special characters

Unnecessary characters are removed using regular expressions.

### 5. Tokenization

The cleaned tweet is divided into individual words using NLTK's `word_tokenize()`.

### 6. Stopword Removal

Common English words are removed using NLTK's English stopword list.

### 7. Duplicate Removal

Duplicate tweets are removed from the dataset:

```python
tweet_df = tweet_df.drop_duplicates('tweet')
```

The notebook reduces the dataset from **31,962 records to 29,345 records** after duplicate removal.

---

## 📈 Exploratory Data Analysis

EDA is performed to understand the dataset and the distribution of the target classes.

The project uses:

* Count plots
* Pie charts
* Word clouds

Word clouds are generated to identify frequently occurring words in different tweet categories.

This helps provide a visual understanding of the vocabulary present in the dataset.

---

## 🔢 Feature Extraction — TF-IDF

Machine learning algorithms cannot directly work with raw text.

Therefore, the cleaned tweets are converted into numerical vectors using:

```python
TfidfVectorizer
```

TF-IDF stands for:

**Term Frequency – Inverse Document Frequency**

It gives higher importance to words that are important within a document but less common across the entire collection of documents.

The notebook experiments with different n-gram ranges, including:

```text
(1,2) → Unigrams + Bigrams
(1,3) → Unigrams + Bigrams + Trigrams
```

---

## 🤖 Machine Learning Model

### Logistic Regression

The main classification algorithm used in this project is **Logistic Regression**.

The dataset is divided into training and testing data using:

```python
train_test_split
```

The model learns from the TF-IDF representations of the training tweets and predicts the class of unseen tweets.

### Why Logistic Regression?

Logistic Regression is suitable for binary classification problems and works well with high-dimensional sparse features such as TF-IDF vectors.

---

## ⚙️ Hyperparameter Tuning

The project also uses:

```python
GridSearchCV
```

to find better Logistic Regression hyperparameters.

The tuning process considers parameters such as:

* `C`
* Solver

The goal is to find a model configuration that provides better classification performance.

---

## 📊 Model Evaluation

The model is evaluated using:

### Accuracy

Measures the percentage of predictions that are correct.

### Classification Report

Provides:

* Precision
* Recall
* F1-score
* Support

### Confusion Matrix

Shows the number of:

* True Positives
* True Negatives
* False Positives
* False Negatives

These evaluation techniques are used for both the initial and tuned Logistic Regression models.

---

## 🛠️ Technologies Used

### Programming Language

* Python

### Libraries

* Pandas
* NumPy
* Regular Expressions (`re`)
* NLTK
* Matplotlib
* Seaborn
* WordCloud
* Scikit-learn

### Machine Learning

* TF-IDF
* Logistic Regression
* GridSearchCV
* Train/Test Split

### NLP

* Tokenization
* Stopword Removal
* Text Cleaning
* Lemmatization

---

## 📁 Project Structure

```text
Hate-Speech-Detection/
│
├── hate_speech.ipynb
├── train.csv
├── test.csv
└── README.md
```

---

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
cd Hate-Speech-Detection
```

### 2. Install the required libraries

```bash
pip install pandas numpy nltk matplotlib seaborn wordcloud scikit-learn
```

### 3. Download the required NLTK resources

Run the following in Python:

```python
import nltk

nltk.download('stopwords')
nltk.download('punkt_tab')
nltk.download('wordnet')
```

### 4. Open the notebook

```bash
jupyter notebook hate_speech.ipynb
```

Or open the notebook using **Google Colab**.

### 5. Make sure the dataset path is correct

The original notebook loads:

```python
tweet_df = pd.read_csv('/content/train.csv')
```

If you are running the project locally, change it to:

```python
tweet_df = pd.read_csv('train.csv')
```

---

## 🧪 Example Prediction

After training the model, a new tweet can be processed using the same preprocessing pipeline and converted into TF-IDF features before passing it to the trained Logistic Regression model.

The output is:

```text
0 → Non-Hate Speech
1 → Hate Speech
```

---

## 📌 Key Learning Outcomes

Through this project, the following concepts are demonstrated:

* Natural Language Processing
* Text preprocessing
* Regular expressions
* Tokenization
* Stopword removal
* Lemmatization
* TF-IDF
* N-grams
* Logistic Regression
* Hyperparameter tuning
* GridSearchCV
* Classification metrics
* Confusion matrices
* Exploratory Data Analysis

---

## 🔮 Future Improvements

Possible improvements to the project include:

* Using more advanced NLP models such as BERT
* Trying algorithms such as SVM, Random Forest or Naive Bayes
* Handling class imbalance more explicitly
* Improving emoji and Unicode preprocessing
* Creating a web interface for real-time predictions
* Deploying the trained model as an API
* Comparing traditional ML models with deep learning approaches

---

## 👩‍💻 Author

**Omika Singh**

B.Tech Computer Science Engineering — AI & ML

---

## ⭐ Acknowledgements

This project was developed as an NLP and Machine Learning project for detecting hate speech in Twitter data.
