# 🤖 Auto Email / Ticket Categorizer

> A lightweight NLP-based machine learning system that automatically classifies incoming support tickets into the appropriate department and performs confidence-based routing for real-time ticket triage.

---

## 📌 Overview

Modern organizations receive a large number of customer and employee support tickets every day. Manually reading and routing each ticket to the correct department can be time-consuming, repetitive, and prone to human error.

This project implements an **NLP-based Support Ticket Categorization System** that automatically reads an incoming ticket and predicts the department responsible for handling it.

The system classifies tickets into four departments:

- 💳 **BILLING**
- 🛠️ **TECHNICAL**
- 👥 **HR**
- 📋 **GENERAL**

For example:

```text
Input:
"My invoice has not arrived"

Prediction:
BILLING

The system also generates a confidence score and uses a configurable threshold to determine whether a ticket should be automatically routed or sent for manual review.

🎯 Project Objective

The objective is to build a lightweight text classification system that can:

Read incoming support tickets.
Clean and preprocess ticket text.
Convert text into numerical features.
Classify tickets into the correct department.
Evaluate classification performance.
Analyze incorrect predictions.
Improve the model using better training data.
Process new tickets in real time.
Provide a confidence score.
Automatically route sufficiently confident tickets.
Send low-confidence tickets for manual review.
🧩 Problem Statement

Given the text of an incoming support ticket, automatically determine the appropriate department.

Example
Incoming Ticket	Department
I have not received my invoice	BILLING
The application crashes when I login	TECHNICAL
I want to check my leave balance	HR
Where can I find the support center?	GENERAL

This is a multi-class text classification problem.

🏗️ System Architecture

The complete system follows this pipeline:

                 Incoming Support Ticket
                          │
                          ▼
                 Text Preprocessing
                          │
                          ▼
                   TF-IDF Vectorizer
                          │
                          ▼
                 Logistic Regression
                          │
                          ▼
                Department Prediction
                          │
                          ▼
                   Confidence Score
                          │
                 ┌────────┴────────┐
                 │                 │
                 ▼                 ▼
        Confidence >= 60%     Confidence < 60%
                 │                 │
                 ▼                 ▼
           AUTO-ROUTED         MANUAL REVIEW
🔄 Complete Machine Learning Workflow
Dataset Creation
       ↓
Data Loading
       ↓
Data Validation
       ↓
Text Cleaning
       ↓
Train/Test Split
       ↓
TF-IDF Vectorization
       ↓
Logistic Regression
       ↓
Prediction
       ↓
Model Evaluation
       ↓
Error Analysis
       ↓
Dataset Improvement
       ↓
Model Retraining
       ↓
Confusion Matrix
       ↓
Real-Time Classification
       ↓
Confidence-Based Routing
📊 Dataset

A custom dummy dataset was created specifically for this technical assessment.

The final dataset contains:

120 support tickets

distributed equally across four departments.

Department	Number of Tickets
BILLING	30
TECHNICAL	30
HR	30
GENERAL	30
Total	120
Dataset Columns
Column	Description
ticket_id	Unique identifier for the support ticket
ticket_text	Text describing the customer's or employee's issue
department	Target department/category
Example Records
ticket_id    ticket_text                              department
-----------------------------------------------------------------------
TCK-1001     I have not received my invoice           BILLING
TCK-1002     My payment was charged twice             BILLING
TCK-1003     The application crashes on login          TECHNICAL
TCK-1004     I cannot access my account                TECHNICAL
TCK-1005     I want to check my leave balance          HR
TCK-1006     I need a salary certificate               HR
TCK-1007     Where can I find the support center?      GENERAL
TCK-1008     What are your business hours?             GENERAL
🧹 Data Preparation and Validation

The dataset is inspected before model training.

The following checks are performed:

Dataset shape
Column names
Missing values
Class distribution
Duplicate records
Target categories
Feature and target separation

The final dataset is balanced across all four departments.

Balanced classes are useful for this small demonstration because they prevent one department from dominating the training and evaluation results.

🔤 Natural Language Processing

Machine learning algorithms cannot directly process raw text.

For example:

"My payment was charged twice"

must first be converted into numerical features.

This project uses TF-IDF (Term Frequency-Inverse Document Frequency) for text representation.

🔢 TF-IDF Vectorization

TF-IDF converts text into numerical feature vectors based on the importance of terms within the dataset.

The implementation uses:

TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2)
)
Configuration
Parameter	Value	Purpose
lowercase	True	Converts text to lowercase
stop_words	english	Removes common English stop words
ngram_range	(1, 2)	Uses unigrams and bigrams
Unigrams

Individual words such as:

invoice
payment
login
leave
salary
Bigrams

Two-word combinations such as:

payment failed
leave balance
billing information
login page
support center

Using both unigrams and bigrams helps the model capture useful short phrases in support tickets.

🤖 Machine Learning Model

The project uses Logistic Regression for multi-class classification.

LogisticRegression(
    max_iter=1000,
    random_state=42
)
Why Logistic Regression?

Logistic Regression is a suitable baseline for this problem because:

It performs well with sparse TF-IDF features.
It is computationally efficient.
It supports multi-class classification.
It is simple to understand and explain.
It is fast enough for real-time prediction.
It provides probability estimates that can be used for confidence-based routing.
🧪 Train/Test Split

The final dataset is divided into:

80% training data
20% testing data

This produces:

120 total tickets
       ↓
96 training tickets
24 testing tickets

A stratified split is used to maintain the department distribution.

train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
📈 Model Evaluation

The classifier is evaluated using:

Accuracy
Precision
Recall
F1-score
Confusion Matrix

These metrics provide both an overall performance measure and class-level performance information.

🔎 Initial Model

The initial version of the classifier was trained using an 80-ticket dataset.

The initial model achieved:

62.50% Accuracy

Rather than immediately changing the machine learning algorithm, prediction errors were analyzed to understand where the model was struggling.

Examples of observed errors included confusion between:

HR ↔ GENERAL
BILLING ↔ HR
TECHNICAL ↔ HR

The analysis indicated that the small training dataset did not contain enough representative examples for some ticket patterns.

🔄 Dataset Improvement

After performing error analysis, the training dataset was expanded from:

80 tickets

to:

120 tickets

Additional examples were created to better represent the language and terminology associated with each department.

The final dataset contains:

BILLING      → 30 tickets
TECHNICAL    → 30 tickets
HR           → 30 tickets
GENERAL      → 30 tickets

The model was then retrained using the same TF-IDF + Logistic Regression pipeline.

🏆 Final Model Performance

The improved model achieved:

91.67% Test Accuracy

The final evaluation was performed on 24 previously unseen test tickets.

Classification Report
Department	Precision	Recall	F1-Score	Support
BILLING	0.83	0.83	0.83	6
GENERAL	1.00	0.83	0.91	6
HR	0.86	1.00	0.92	6
TECHNICAL	1.00	1.00	1.00	6
Overall Accuracy			0.92	24
Performance Comparison
Model Version	Dataset Size	Test Accuracy
Initial Model	80	62.50%
Improved Model	120	91.67%

The improvement demonstrates the importance of representative training examples and error analysis in text classification.

🔍 Confusion Matrix

A confusion matrix is generated to understand class-level prediction behavior.

The rows represent the actual department, while the columns represent the predicted department.

                Predicted
             ┌──────┬──────┬────┬──────┐
             │ BILL │ TECH │ HR │ GEN  │
─────────────┼──────┼──────┼────┼──────┤
Actual BILL  │  ✓   │      │    │      │
Actual TECH  │      │  ✓   │    │      │
Actual HR    │      │      │ ✓  │      │
Actual GEN   │      │      │    │  ✓   │
─────────────┴──────┴──────┴────┴──────┘

Correct predictions appear along the diagonal, while off-diagonal values represent misclassifications.

⚡ Real-Time Ticket Classification

The project includes a real-time classification function that accepts a new support ticket and returns:

Predicted department
Confidence score
Routing status
Example 1

Input:

My payment was charged twice

Output:

Department   : BILLING
Confidence   : 57.38%
Routing      : MANUAL REVIEW

Because the confidence is below the 60% threshold, the ticket is sent for manual review.

Example 2

Input:

I cannot login to my account

Output:

Department   : TECHNICAL
Confidence   : 50.03%
Routing      : MANUAL REVIEW

Again, the confidence is below 60%, so the system does not automatically route the ticket.

🚦 Confidence-Based Routing

The assessment requires low-confidence predictions to be sent for human review.

The current demonstration threshold is:

60%

Routing logic:

Confidence >= 60%
        ↓
   AUTO-ROUTED

Confidence < 60%
        ↓
  MANUAL REVIEW
Example

Input:

where can I find the support center

Prediction:

GENERAL

Confidence:

39.53%

Routing:

MANUAL REVIEW

This provides a basic safeguard against automatically routing uncertain predictions.

Production Note: The 60% threshold is a demonstration value for this small assessment dataset. In a production environment, the threshold should be selected using validation data, confidence calibration, and the business cost of incorrect routing versus manual review.

🧪 Real-Time Prediction Examples

The model was tested with new tickets similar to the assessment examples.

Ticket	Predicted Department	Routing
I have not received my monthly invoice	BILLING	Confidence-based
The mobile application keeps crashing when I try to login	TECHNICAL	Confidence-based
How can I check my remaining annual leave?	HR	Confidence-based
Where can I find the company support contact details?	GENERAL	Confidence-based
My credit card was charged twice for the same subscription	BILLING	Confidence-based
I urgently need help because the application is not working	TECHNICAL	Confidence-based

The exact routing decision is determined by the model's predicted probability and the 60% confidence threshold.

🧩 Edge-Case Handling

Not every incoming ticket will clearly belong to one department.

For example:

"I need help with something"

may not provide enough information for a reliable classification.

To handle this, the system checks the highest predicted probability.

If confidence >= 60%
    → AUTO-ROUTED

If confidence < 60%
    → MANUAL REVIEW

This creates a simple human-in-the-loop fallback mechanism.

Instead of blindly routing every prediction, uncertain tickets can be reviewed by a human agent.

🧠 Model Choice Reasoning

The assessment specifically allows Naive Bayes or Logistic Regression.

Logistic Regression was selected because it is a strong and interpretable baseline for sparse TF-IDF text features.

It is particularly suitable here because:

Support ticket text is converted into high-dimensional sparse TF-IDF vectors.
Logistic Regression handles sparse numerical features efficiently.
It supports multi-class classification.
It provides class probability estimates.
The model is computationally lightweight.
Predictions can be generated quickly for real-time ticket queues.

Naive Bayes would also be a suitable alternative and could be evaluated in future iterations.

🛠️ Technologies Used
Programming
Python
Data Processing
Pandas
NumPy
Machine Learning
Scikit-learn
Logistic Regression
TF-IDF
Visualization
Matplotlib
Seaborn
Development
Jupyter Notebook
VS Code
Python Virtual Environment
📁 Project Structure
AI-Ticket-Categorizer/
│
├── ticket_categorizer.ipynb
├── tickets.csv
├── README.md
├── requirements.txt
└── .gitignore
🚀 Installation and Setup
1. Clone the Repository
git clone https://github.com/Adnan14101/AI-Ticket-Categorizer.git

Navigate into the project:

cd AI-Ticket-Categorizer
2. Create a Virtual Environment

Python 3.11 is recommended.

python -m venv venv
Windows

Activate the environment:

venv\Scripts\activate
3. Install Dependencies
pip install -r requirements.txt
4. Start Jupyter Notebook
jupyter notebook

Open:

ticket_categorizer.ipynb

Run the notebook from top to bottom.

📦 Requirements

The project requires:

pandas
numpy
scikit-learn
matplotlib
seaborn
jupyter
ipykernel

These dependencies are also available in:

requirements.txt
💻 Usage

After running the notebook and training the model, a new ticket can be classified using the prediction workflow.

Example:

ticket = "My payment was charged twice"

The system processes the text through the trained TF-IDF vectorizer and Logistic Regression classifier.

Example output:

============================================================
LIVE TICKET ROUTING
============================================================
Ticket       : My payment was charged twice
Department   : BILLING
Confidence   : 57.38%
Routing      : MANUAL REVIEW
============================================================

Because the confidence is below 60%, the system sends the ticket for manual review.

🎯 Assessment Requirements Covered
Assessment Requirement	Implementation
Text preprocessing	TF-IDF preprocessing with lowercase and stopword removal
Feature representation	TF-IDF with unigrams and bigrams
Model	Logistic Regression
Model reasoning	Explained suitability for sparse text features
Accuracy	91.67%
Precision / Recall / F1	Classification report
Confusion Matrix	Included in notebook
Real-time prediction	New ticket classification
At least 5 new tickets	6 new tickets tested
Confidence score	Probability-based confidence
Human review threshold	60%
Edge-case handling	Low-confidence manual review
Error analysis	Initial prediction errors analyzed
Dataset improvement	80 → 120 tickets
Reflection	Included in notebook
📚 Learning and Problem-Solving Approach

One of the key aspects of this project was not simply training a model once, but following an iterative machine learning workflow.

Initial Approach
80-ticket Dataset
       ↓
TF-IDF
       ↓
Logistic Regression
       ↓
62.50% Accuracy
Analysis

Incorrect predictions were inspected to identify patterns and weaknesses.

Improvement
Error Analysis
       ↓
Additional Representative Examples
       ↓
120-ticket Balanced Dataset
       ↓
Retraining
       ↓
91.67% Accuracy

This demonstrates an iterative approach to machine learning model development.

🔮 Future Improvements

The current implementation is intentionally lightweight and designed for a technical assessment.

A production-ready system could be extended in several ways.

1. Larger Real-World Dataset

Train the model using thousands or millions of historical support tickets.

2. Model Comparison

Compare the current Logistic Regression approach with:

Multinomial Naive Bayes
Linear SVM
Random Forest
Gradient Boosting
BERT
DistilBERT
Other transformer-based NLP models
3. Hyperparameter Optimization

Use:

GridSearchCV
RandomizedSearchCV
Cross-validation

to optimize model performance.

4. Better Confidence Calibration

The current confidence score is derived from the classifier's probability estimates.

A production implementation should evaluate and calibrate these probabilities before using them for automated routing decisions.

5. REST API

The trained classifier could be deployed using FastAPI or Flask.

Example API request:

POST /predict
{
    "ticket": "My invoice has not arrived"
}

Example response:

{
    "department": "BILLING",
    "confidence": 0.87,
    "status": "AUTO-ROUTED"
}
6. Helpdesk Integration

The system could be integrated with enterprise support platforms such as:

Zendesk
Freshdesk
ServiceNow
Jira Service Management
7. Database Integration

Ticket information, predictions, confidence scores, and routing decisions could be stored in a database for analytics and auditing.

8. Monitoring

A production implementation should monitor:

Prediction accuracy
Confidence distribution
Class distribution
Data drift
Model drift
Manual review rate
Incorrect routing rate
9. Human-in-the-Loop Learning

Tickets manually corrected by support staff could be added back into the training dataset for periodic model retraining.

10. Priority Tagging

A simple priority classifier could be added to identify urgent tickets using keywords such as:

urgent
down
not working
critical
immediately

This would allow the system to produce both:

Department → TECHNICAL
Priority   → URGENT
⚠️ Limitations

This project uses a small, manually created dummy dataset for demonstration and assessment purposes.

Therefore, the reported 91.67% accuracy should not be interpreted as production-level performance.

Real-world performance may differ because support tickets can contain:

Typos
Very short messages
Multiple issues in one ticket
Ambiguous requests
Unseen terminology
Domain-specific vocabulary
Different writing styles
Informal language

A larger real-world dataset, proper validation strategy, and production testing would be required before deployment.

🔐 Data and Privacy

The dataset used in this project is a manually created dummy dataset and does not contain real customer or employee support information.

For a production implementation, sensitive ticket information should be handled according to applicable organizational privacy and security policies.

📈 Production Deployment Vision

A possible production architecture could look like:

                Customer / Employee
                        │
                        ▼
                 Support Platform
                        │
                        ▼
                    REST API
                        │
                        ▼
                  NLP Classifier
                        │
                ┌───────┴────────┐
                ▼                ▼
          High Confidence   Low Confidence
                │                │
                ▼                ▼
         Automatic Routing   Human Review
                │                │
                └───────┬────────┘
                        ▼
                  Helpdesk Queue
                        │
                        ▼
                 Analytics / Logs

This architecture could eventually support real-time enterprise ticket triage.

📝 Reflection

With more data and time, I would train the model on a larger and more diverse collection of real-world support tickets to improve generalization. I would compare Logistic Regression with Multinomial Naive Bayes and transformer-based NLP models such as BERT. I would also perform hyperparameter tuning and confidence calibration to make the routing threshold more reliable. Finally, I would deploy the classifier through a simple Streamlit interface or REST API for real-time ticket routing.

🏁 Conclusion

The Auto Email / Ticket Categorizer demonstrates how Natural Language Processing and machine learning can be used to automate support-ticket triage.

The final system:

Processes textual support tickets.
Cleans and vectorizes text using TF-IDF.
Uses unigram and bigram features.
Uses Logistic Regression for classification.
Supports four departments.
Achieves 91.67% test accuracy on the final assessment dataset.
Performs error analysis.
Demonstrates iterative dataset improvement.
Supports real-time prediction.
Generates confidence scores.
Automatically routes sufficiently confident tickets.
Sends low-confidence predictions below 60% for manual review.
Includes an assessment-oriented reflection and future improvement plan.

The project provides a practical foundation that can be extended into a production-grade intelligent helpdesk routing system.

👨‍💻 Author
Adnan Ahamad

B.Tech — Artificial Intelligence & Data Science

Areas of Interest
Artificial Intelligence
Machine Learning
Data Science
Natural Language Processing
Data Analytics
Business Analytics
