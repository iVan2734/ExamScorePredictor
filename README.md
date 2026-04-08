# Exam Score Predictor

## Project Description
This project aims to predict students' exam scores using various machine learning models based on historical data. The goal is to provide insights into student performance and help educators to identify areas for improvement.

## Features
- Predict exam scores based on input features such as study hours, previous scores, and attendance.
- Provides visualizations of data and model performance.
- Implements multiple machine learning models for comparison, including Linear Regression, Decision Trees, and Random Forest.

## Dataset Information
The dataset used in this project is sourced from [Kaggle](https://www.kaggle.com) and includes various features:
- `Study Hours`: The number of hours a student has studied.
- `Previous Scores`: The score obtained in previous examinations.
- `Attendance`: The percentage of attendance in classes.
- `Exam Score`: The target variable which is the score obtained in the exam.

## Models Used
- **Linear Regression**: A linear approach to modeling the relationship between a target variable and one or more independent variables.
- **Decision Tree**: A decision support tool that uses a tree-like model of decisions.
- **Random Forest**: An ensemble of decision trees that improves predictive accuracy.

## Installation Instructions
To set up the project locally, follow these steps:
1. Clone the repository:
   ```bash
   git clone https://github.com/iVan2734/ExamScorePredictor.git
   ```
2. Navigate into the project directory:
   ```bash
   cd ExamScorePredictor
   ```
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
To run the prediction model, use the following command after ensuring all dependencies are installed:
```bash
python predict.py
```
Replace `predict.py` with the appropriate usage file if necessary.

## Results
The models give different scores based on the input features. The evaluation metrics used include:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R-squared score

## Contributing Guidelines
To contribute to this project, please follow these steps:
1. Fork the repository.
2. Create a new branch for your feature or bug fix:
   ```bash
   git checkout -b my-feature-branch
   ```
3. Make your changes and commit them:
   ```bash
   git commit -m 'Add some feature'
   ```
4. Push to the branch:
   ```bash
   git push origin my-feature-branch
   ```
5. Open a pull request.

Thank you for your contributions!