import pandas as pd
import mysql.connector

def insert_csv_to_mysql(csv_file, host="127.0.0.1", user="root", password="yash22@sql049", database="study_buddy"):
    # 1. Load CSV into Pandas
    df = pd.read_csv("student_study_dataset.csv")

    # 2. Connect to MySQL
    conn = mysql.connector.connect(
        host="127.0.0.1",
        user="root",
        password="yash22@sql049",
        database="study_buddy"
    )
    cursor = conn.cursor()

    # 3. Insert data row by row
    for row in df.itertuples(index=False, name=None):
        cursor.execute("""
            INSERT INTO student_study_sessions 
            (student_id, subject, topic, difficulty_level, hours_spent, attention_span, study_method,
             days_left_for_exam, past_performance, marks_obtained, priority_score, recommended_hours, next_best_topic)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """, row)

    conn.commit()
    cursor.close()
    conn.close()
    print("✅ Data inserted successfully!")

# Run function
insert_csv_to_mysql("student_study_dataset.csv", password="yash22@sql049")


def fetch_data_from_mysql(host="127.0.0.1", user="root", password="yash22@sql049", database="study_buddy"):
    # 1. Connect to MySQL
    conn = mysql.connector.connect(
         host="127.0.0.1",
        user="root",
        password="yash22@sql049",
        database="study_buddy"
    )
    
    # 2. Query the data
    query = "SELECT * FROM student_study_sessions"
    df = pd.read_sql(query, conn)
    
    conn.close()
    return df

# Fetch data
df = fetch_data_from_mysql(password="yash22@sql049")

# Show first 5 rows
print(df.head())

print(df.shape)     
print(df.info())      # column types + null values
print(df.describe())  # summary statistics for numeric cols
print(df.isnull().sum())  
print(df['subject'].value_counts())
print(df['study_method'].value_counts())
print(df['priority_score'].value_counts())


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from xgboost import XGBRegressor, XGBClassifier
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score, f1_score
import joblib


df = pd.read_csv("student_study_dataset.csv")

df = df.drop(columns=["student_id"])

lb_subject = LabelEncoder()
df["subject"] = lb_subject.fit_transform(df["subject"])
joblib.dump(lb_subject, "lb_subject.pkl")

lb_topic = LabelEncoder()
df["topic"] = lb_topic.fit_transform(df["topic"])
joblib.dump(lb_topic, "lb_topic.pkl")

lb_method = LabelEncoder()
df["study_method"] = lb_method.fit_transform(df["study_method"])
joblib.dump(lb_method, "lb_method.pkl")

lb_priority = LabelEncoder()
df["priority_score"] = lb_priority.fit_transform(df["priority_score"])
joblib.dump(lb_priority, "lb_priority.pkl")

lb_next_topic = LabelEncoder()
df["next_best_topic"] = lb_next_topic.fit_transform(df["next_best_topic"])
joblib.dump(lb_next_topic, "lb_next_topic.pkl")

# ==================== Model 1: marks_obtained (Regression) ====================
X = df.drop(columns=["marks_obtained"])
y = df["marks_obtained"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model_marks = XGBRegressor(n_estimators=200, random_state=42)
model_marks.fit(X_train, y_train)
y_pred = model_marks.predict(X_test)
print("Marks Obtained → R²:", r2_score(y_test, y_pred), " MAE:", mean_absolute_error(y_test, y_pred))
joblib.dump(model_marks, open("marks_obtained_model.pkl", "wb"))

# ==================== Model 2: recommended_hours (Regression) ====================
X = df.drop(columns=["recommended_hours"])
y = df["recommended_hours"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model_hours = RandomForestRegressor(n_estimators=200, random_state=42)
model_hours.fit(X_train, y_train)
y_pred = model_hours.predict(X_test)
print("Recommended Hours → R²:", r2_score(y_test, y_pred), " MAE:", mean_absolute_error(y_test, y_pred))
joblib.dump(model_hours, open("recommended_hours_model.pkl", "wb"))

# ==================== Model 3: priority_score (Classification) ====================
X = df.drop(columns=["priority_score"])
y = df["priority_score"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model_priority = RandomForestClassifier(n_estimators=200, random_state=42)
model_priority.fit(X_train, y_train)
y_pred = model_priority.predict(X_test)
print("Priority Score → Accuracy:", accuracy_score(y_test, y_pred), " F1:", f1_score(y_test, y_pred, average='weighted'))
joblib.dump(model_priority, open("priority_score_model.pkl", "wb"))

# ==================== Model 4: next_best_topic (Classification / Recommender) ====================
X = df.drop(columns=["next_best_topic"])
y = df["next_best_topic"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model_next = XGBClassifier(n_estimators=200, random_state=42)
model_next.fit(X_train, y_train)
y_pred = model_next.predict(X_test)
print("Next Best Topic → Accuracy:", accuracy_score(y_test, y_pred), " F1:", f1_score(y_test, y_pred, average='weighted'))
joblib.dump(model_next, open("next_best_topic_model.pkl", "wb"))


# ==================== Simple Recommendation System ====================
def recommend_next_topic(student_row):
    subject = student_row["subject"]
    difficulty = student_row["difficulty_level"]

    subset = df[(df["subject"] == subject) & (df["difficulty_level"] == difficulty)]
    if subset.empty:
        subset = df[df["subject"] == subject]

    return lb_next_topic.inverse_transform([subset["next_best_topic"].mode()[0]])[0]


# Example usage
sample_student = df.iloc[0]
print("\nRecommended next topic for sample student:", recommend_next_topic(sample_student))
