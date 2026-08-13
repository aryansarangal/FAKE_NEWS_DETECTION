# 📰 Fake News Detection using Machine Learning

## 📌 Overview

The **Fake News Detection System** is a Machine Learning-based application designed to automatically classify news articles as **Real** or **Fake** using **Natural Language Processing (NLP)** techniques.

The project uses the **WELFake dataset** and applies text preprocessing, TF-IDF feature extraction, and multiple machine learning algorithms to identify misleading news. The best-performing model is integrated into an interactive **Streamlit web application** for real-time prediction.

---

## 🎯 Objectives

* Detect fake and misleading news automatically.
* Apply NLP techniques to process textual news data.
* Convert text into numerical features using **TF-IDF**.
* Compare multiple Machine Learning classification algorithms.
* Develop a simple web interface for real-time predictions.
* Evaluate models using standard classification metrics.

---

## 🛠️ Technologies Used

* **Python**
* **Pandas**
* **NumPy**
* **Scikit-learn**
* **NLTK**
* **Matplotlib**
* **Seaborn**
* **Streamlit**
* **Joblib**

### Machine Learning Models

* Logistic Regression
* Multinomial Naive Bayes
* Decision Tree
* Linear Support Vector Machine (SVM)

---

## 🔄 Project Workflow

```text
Dataset
   ↓
Data Cleaning
   ↓
Text Preprocessing
   ↓
Tokenization / Stop-word Removal
   ↓
Stemming
   ↓
TF-IDF Feature Extraction
   ↓
Train-Test Split
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Best Model Selection
   ↓
Streamlit Web Application
   ↓
Real/Fake Prediction
```

---

## 📊 Dataset

The project uses the **WELFake dataset**, which contains news articles labeled as real or fake.

The dataset contains approximately **71,000+ news articles** and provides a suitable benchmark for binary fake-news classification.

### Dataset Features

Typical information includes:

* News title
* News text
* News label

### Target Classes

| Label | Meaning   |
| ----- | --------- |
| `0`   | Fake News |
| `1`   | Real News |

---

## 🧹 Data Preprocessing

Raw news articles require preprocessing before they can be used by Machine Learning algorithms.

The following steps are performed:

1. Removal of missing values
2. Removal of unnecessary columns
3. Conversion of text to lowercase
4. Removal of punctuation
5. Removal of special characters
6. Removal of stop words
7. Stemming using **Porter Stemmer**
8. Combining relevant textual information

Example:

```text
"Breaking News! The Government Announces New Policy."
```

After preprocessing:

```text
"break news govern announc new polici"
```

---

## 🔢 Feature Extraction — TF-IDF

Since Machine Learning algorithms cannot directly process raw text, the processed news articles are converted into numerical vectors using **Term Frequency–Inverse Document Frequency (TF-IDF)**.

TF-IDF assigns importance to words based on how frequently they occur in a document while reducing the importance of words that occur across many documents.

The basic formulation is:

```text
TF-IDF = TF × IDF
```

This produces a numerical representation of each news article that can be provided to the classification models.

---

## 🤖 Machine Learning Models

### 1. Logistic Regression

Logistic Regression is used as the primary binary classification model for distinguishing between real and fake news.

### 2. Multinomial Naive Bayes

A probabilistic classifier that works particularly well with text classification and word-frequency-based features.

### 3. Decision Tree

A tree-based classification algorithm that makes predictions using a sequence of decision rules.

### 4. Linear SVM

Linear Support Vector Machine attempts to find an optimal decision boundary separating real and fake news in the feature space.

---

## 📈 Model Performance

The models are evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix

### Best Model

**Logistic Regression**

**Accuracy: ~94.7%**

This demonstrates that traditional Machine Learning combined with NLP and TF-IDF can provide highly effective results for binary fake-news classification.

---

## 🌐 Streamlit Web Application

The trained model is integrated into a **Streamlit** application.

Users can enter a news article into the application, and the system processes the text and provides an immediate prediction.

### Example

```text
Input:
"Government announces a new national education policy..."

Output:
✅ REAL NEWS
```

or

```text
Input:
"Scientists confirm humans can live without sleep..."

Output:
❌ FAKE NEWS
```

---

## 📁 Project Structure

```text
Fake_News_Detection/
│
├── data/
│   └── WELFake_Dataset.csv
│
├── notebooks/
│   ├── 01_Data_Exploration.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_Feature_Extraction.ipynb
│   ├── 04_Model_Training.ipynb
│   └── 05_Model_Evaluation.ipynb
│
├── models/
│   ├── logistic_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── app/
│   └── app.py
│
├── images/
│   └── screenshots/
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Fake_News_Detection.git
```

Navigate to the project directory:

```bash
cd Fake_News_Detection
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

Start the Streamlit application using:

```bash
streamlit run app/app.py
```

The application will open in your browser.

---

## 💻 Example Prediction

```text
Enter News Article
        ↓
Text Preprocessing
        ↓
TF-IDF Transformation
        ↓
Logistic Regression
        ↓
Prediction
        ↓
REAL / FAKE
```

---

## 📊 Results

The proposed system achieved approximately **94.7% accuracy** using Logistic Regression with TF-IDF features.

The results demonstrate that NLP-based Machine Learning models can effectively identify patterns associated with misleading and authentic news content.

---

## 🚀 Future Improvements

Possible improvements include:

* Implementing **Deep Learning** models such as LSTM and Transformers.
* Using **BERT/RoBERTa** for contextual text understanding.
* Adding explainable AI techniques to explain predictions.
* Deploying the application on a cloud platform.
* Adding multilingual fake-news detection.
* Incorporating news-source credibility analysis.
* Detecting misinformation from social-media content.
* Building an API for real-time fake-news detection.

---

## ⚠️ Disclaimer

This system is intended for **educational and research purposes**. A Machine Learning prediction should not be treated as absolute proof that a news article is true or false. News should be verified using reliable and independent sources.

---

## 👨‍💻 Author

**Aryan Sarangal**

**Electronics & Communication Engineering**

Interested in:

`AI/ML` • `NLP` • `IoT` • `Embedded Systems` • `Edge AI` • `Robotics`

---

## ⭐ If You Find This Project Useful

Consider giving this repository a ⭐ and exploring the project!

