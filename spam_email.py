import pandas as pd
import numpy as np
import re
import string
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import pickle
import warnings
warnings.filterwarnings('ignore')

class SpamEmailDetector:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.pipeline = None

    def create_sample_data(self):
        """Create sample email dataset for demonstration"""
        # Sample spam emails
        spam_emails = [
            "URGENT! You've won $1,000,000! Click here NOW to claim your prize!",
            "Make money fast! Work from home! Earn $5000 per week! Call now!",
            "FREE VIAGRA! Order now! No prescription needed! Discreet shipping!",
            "Dear sir/madam, I am a prince from Nigeria with millions to share with you",
            "CONGRATULATIONS! You are our WINNER! Claim your FREE iPhone now!",
            "Hot singles in your area want to meet YOU! Click here for fun!",
            "Lose 30 pounds in 30 days! Miracle weight loss pill! Order today!",
            "Your account has been suspended! Click here to verify immediately!",
            "Make $500 daily working from home! No experience required!",
            "FREE CREDIT REPORT! Check your score now! Limited time offer!",
            "AMAZING OFFER! Buy one get one FREE! Limited stock available!",
            "Your computer is infected! Download antivirus software now!",
            "Cash advance approved! Get money in your account today!",
            "Diet pills that really work! Lose weight fast! Doctor approved!",
            "Work from home opportunity! Earn money online! Start today!"
        ]

        # Sample legitimate emails
        legitimate_emails = [
            "Hi John, thanks for your email. I'll review the document and get back to you by Friday.",
            "Meeting scheduled for tomorrow at 2 PM in conference room B. Please confirm attendance.",
            "Your order #12345 has been shipped and will arrive within 3-5 business days.",
            "Thank you for your purchase. Your receipt is attached for your records.",
            "Reminder: Your subscription renewal is due next week. Please update payment info.",
            "Project update: We've completed phase 1 and are moving to phase 2 next Monday.",
            "Welcome to our team! Your first day orientation is scheduled for 9 AM.",
            "Your flight booking confirmation for trip to New York on March 15th.",
            "Monthly newsletter: Updates from our company and industry insights.",
            "Password reset request confirmed. Your new temporary password is attached.",
            "Invoice for consulting services rendered in February. Payment due in 30 days.",
            "Conference call scheduled for Thursday 10 AM. Dial-in details in calendar invite.",
            "Your annual performance review is scheduled for next week with HR.",
            "Bank statement for March is now available in your online banking portal.",
            "Doctor appointment reminder: Annual checkup scheduled for Friday at 3 PM."
        ]

        # Create DataFrame
        emails = spam_emails + legitimate_emails
        labels = ['spam'] * len(spam_emails) + ['legitimate'] * len(legitimate_emails)

        df = pd.DataFrame({
            'email': emails,
            'label': labels
        })

        return df

    def clean_text(self, text):
        """Clean and preprocess email text"""
        # Convert to lowercase
        text = text.lower()

        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)

        # Remove phone numbers
        text = re.sub(r'\d{3}-\d{3}-\d{4}|\(\d{3}\)\s*\d{3}-\d{4}', '', text)

        # Remove excessive punctuation
        text = re.sub(r'[!]{2,}', '!', text)
        text = re.sub(r'[?]{2,}', '?', text)

        # Remove extra whitespace
        text = ' '.join(text.split())

        return text

    def extract_features(self, text):
        """Extract additional features from email text"""
        features = {}

        # Length features
        features['char_count'] = len(text)
        features['word_count'] = len(text.split())

        # Punctuation features
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['dollar_count'] = text.count('$')

        # Uppercase features
        features['uppercase_ratio'] = sum(1 for c in text if c.isupper()) / len(text) if len(text) > 0 else 0

        # Spam keywords
        spam_keywords = ['free', 'urgent', 'winner', 'click', 'money', 'offer', 'prize', 'call now']
        features['spam_keywords'] = sum(1 for word in spam_keywords if word in text.lower())

        return features

    def preprocess_data(self, df):
        """Complete data preprocessing pipeline"""
        print("=== DATA CLEANING SCRIPT ===")
        print(f"Original dataset shape: {df.shape}")

        # Clean text data
        df['cleaned_email'] = df['email'].apply(self.clean_text)

        # Extract additional features
        feature_data = df['cleaned_email'].apply(self.extract_features)
        feature_df = pd.DataFrame(list(feature_data))

        # Combine with original data
        processed_df = pd.concat([df, feature_df], axis=1)

        print(f"Processed dataset shape: {processed_df.shape}")
        print(f"Features extracted: {list(feature_df.columns)}")
        print("Data cleaning completed successfully!")

        return processed_df

    def create_feature_matrix(self, df):
        """Create feature matrix for machine learning"""
        print("\n=== FEATURE MATRIX CREATION ===")

        # Text vectorization
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            lowercase=True,
            ngram_range=(1, 2)
        )

        # Create text features
        text_features = self.vectorizer.fit_transform(df['cleaned_email'])
        text_feature_names = self.vectorizer.get_feature_names_out()

        # Additional numerical features
        numerical_features = df[['char_count', 'word_count', 'exclamation_count',
                               'question_count', 'dollar_count', 'uppercase_ratio',
                               'spam_keywords']].values

        # Combine features
        from scipy.sparse import hstack, csr_matrix
        numerical_sparse = csr_matrix(numerical_features)
        feature_matrix = hstack([text_features, numerical_sparse])

        print(f"Text features: {text_features.shape[1]}")
        print(f"Numerical features: {numerical_features.shape[1]}")
        print(f"Total feature matrix shape: {feature_matrix.shape}")
        print("Feature matrix created successfully!")

        return feature_matrix, df['label']

    def train_model(self, X, y):
        """Train the spam classifier"""
        print("\n=== TRAINED CLASSIFIER MODEL ===")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )

        # Train Naive Bayes classifier
        self.model = MultinomialNB(alpha=1.0)
        self.model.fit(X_train, y_train)

        # Store test data for evaluation
        self.X_test = X_test
        self.y_test = y_test

        print(f"Training set size: {X_train.shape[0]} emails")
        print(f"Test set size: {X_test.shape[0]} emails")
        print(f"Model: Multinomial Naive Bayes")
        print("Model training completed successfully!")

        return X_train, X_test, y_train, y_test

    def evaluate_model(self, X_train, X_test, y_train, y_test):
        """Generate comprehensive accuracy report"""
        print("\n=== ACCURACY REPORT ===")

        # Predictions
        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)

        # Accuracy scores
        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)

        print(f"Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
        print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

        # Cross-validation
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=5)
        print(f"Cross-validation Score: {cv_scores.mean():.4f} (±{cv_scores.std()*2:.4f})")

        # Detailed classification report
        print("\nDetailed Classification Report:")
        print(classification_report(y_test, y_test_pred))

        # Confusion matrix
        cm = confusion_matrix(y_test, y_test_pred)
        print("\nConfusion Matrix:")
        print(f"                Predicted")
        print(f"Actual    Legitimate  Spam")
        print(f"Legitimate    {cm[0,0]:3d}      {cm[0,1]:3d}")
        print(f"Spam          {cm[1,0]:3d}      {cm[1,1]:3d}")

        # Performance metrics
        from sklearn.metrics import precision_score, recall_score, f1_score
        precision = precision_score(y_test, y_test_pred, pos_label='spam')
        recall = recall_score(y_test, y_test_pred, pos_label='spam')
        f1 = f1_score(y_test, y_test_pred, pos_label='spam')

        print(f"\nSpam Detection Metrics:")
        print(f"Precision: {precision:.4f} (of predicted spam, {precision*100:.1f}% were actually spam)")
        print(f"Recall: {recall:.4f} (detected {recall*100:.1f}% of all spam emails)")
        print(f"F1-Score: {f1:.4f} (balanced measure)")

        return {
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'cv_score': cv_scores.mean(),
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }

    def predict_email(self, email_text):
        """Predict if a single email is spam or legitimate"""
        # Clean the email
        cleaned_email = self.clean_text(email_text)

        # Extract features (create a temporary dataframe)
        temp_df = pd.DataFrame({'cleaned_email': [cleaned_email]})
        feature_data = temp_df['cleaned_email'].apply(self.extract_features)
        feature_df = pd.DataFrame(list(feature_data))

        # Vectorize text
        text_features = self.vectorizer.transform([cleaned_email])
        numerical_features = feature_df.values

        # Combine features
        from scipy.sparse import hstack, csr_matrix
        numerical_sparse = csr_matrix(numerical_features)
        feature_vector = hstack([text_features, numerical_sparse])

        # Make prediction
        prediction = self.model.predict(feature_vector)[0]
        probability = self.model.predict_proba(feature_vector)[0]

        return prediction, probability

    def save_model(self, filename='spam_detector_model.pkl'):
        """Save the trained model"""
        model_data = {
            'model': self.model,
            'vectorizer': self.vectorizer
        }
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"\nModel saved as {filename}")

    def load_model(self, filename='spam_detector_model.pkl'):
        """Load a trained model"""
        with open(filename, 'rb') as f:
            model_data = pickle.load(f)
        self.model = model_data['model']
        self.vectorizer = model_data['vectorizer']
        print(f"Model loaded from {filename}")

def main():
    """Main execution function - Complete Pipeline"""
    print("SPAM EMAIL DETECTOR - COMPLETE SYSTEM")
    print("="*50)

    # Initialize detector
    detector = SpamEmailDetector()

    # 1. Create sample dataset
    df = detector.create_sample_data()
    print(f"Dataset created with {len(df)} emails")
    print(f"Spam emails: {len(df[df['label'] == 'spam'])}")
    print(f"Legitimate emails: {len(df[df['label'] == 'legitimate'])}")

    # 2. Data cleaning and preprocessing
    processed_df = detector.preprocess_data(df)

    # 3. Create feature matrix
    X, y = detector.create_feature_matrix(processed_df)

    # 4. Train classifier
    X_train, X_test, y_train, y_test = detector.train_model(X, y)

    # 5. Generate accuracy report
    metrics = detector.evaluate_model(X_train, X_test, y_train, y_test)

    # 6. Save model
    detector.save_model()

    # 7. Test with new emails
    print("\n=== TESTING WITH NEW EMAILS ===")

    test_emails = [
        "URGENT! You've won a lottery! Send your details now!",
        "Hi, can we schedule a meeting for next week to discuss the project?",
        "FREE MONEY! Click here to claim your reward!",
        "Your monthly bank statement is ready for download."
    ]

    for i, email in enumerate(test_emails, 1):
        prediction, probability = detector.predict_email(email)
        confidence = max(probability) * 100

        print(f"\nTest Email {i}:")
        print(f"Text: {email[:50]}...")
        print(f"Prediction: {prediction.upper()}")
        print(f"Confidence: {confidence:.1f}%")

    print("\n" + "="*50)
    print("SPAM EMAIL DETECTOR SYSTEM - COMPLETE!")
    print("All deliverables successfully created:")
    print("✓ Data Cleaning Script")
    print("✓ Feature Matrix")
    print("✓ Trained Classifier Model")
    print("✓ Accuracy Report")
    print("✓ Python Implementation")

if __name__ == "__main__":
    main()

# Additional utility functions for extended functionality

def batch_predict(detector, email_list):
    """Predict multiple emails at once"""
    results = []
    for email in email_list:
        pred, prob = detector.predict_email(email)
        results.append({
            'email': email[:50] + '...' if len(email) > 50 else email,
            'prediction': pred,
            'confidence': max(prob) * 100
        })
    return results

def analyze_feature_importance(detector, feature_names=None):
    """Analyze which features are most important for classification"""
    if hasattr(detector.model, 'feature_log_prob_'):
        # For Naive Bayes, we can look at feature probabilities
        feature_importance = np.exp(detector.model.feature_log_prob_[1]) - np.exp(detector.model.feature_log_prob_[0])

        if feature_names:
            top_indices = np.argsort(np.abs(feature_importance))[-10:]
            print("Top 10 Most Important Features:")
            for i, idx in enumerate(top_indices[::-1], 1):
                print(f"{i:2d}. {feature_names[idx] if idx < len(feature_names) else f'Feature_{idx}'}: {feature_importance[idx]:.4f}")

# Example usage with custom dataset
def use_custom_dataset(csv_path):
    """Load and process custom email dataset"""
    detector = SpamEmailDetector()

    # Load custom data (assuming columns: 'email', 'label')
    df = pd.read_csv(csv_path)

    # Process the data
    processed_df = detector.preprocess_data(df)
    X, y = detector.create_feature_matrix(processed_df)
    X_train, X_test, y_train, y_test = detector.train_model(X, y)
    metrics = detector.evaluate_model(X_train, X_test, y_train, y_test)

    return detector, metrics