import mysql.connector

# ✅ DB connection
def get_connection():
    return mysql.connector.connect(
        host="127.0.0.1",
        user="root",
        password="yash22@sql049",  # 🔒 change if needed
        database="study_buddy"
    )

# ✅ Save prediction
def save_prediction_to_db(data, prediction_type, prediction_value):
    try:
        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO predictions 
            (subject, topic, difficulty_level, hours_spent, attention_span, study_method,
             days_left_for_exam, past_performance, prediction_type, prediction_value)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """, (
            data["subject"], 
            data["topic"], 
            int(data["difficulty_level"]), 
            float(data["hours_spent"]),
            int(data["attention_span"]), 
            data["study_method"], 
            int(data["days_left_for_exam"]), 
            float(data["past_performance"]),
            prediction_type, 
            str(prediction_value)
        ))

        conn.commit()
        cursor.close()
        conn.close()
        print("✅ Prediction stored in DB")
    except Exception as e:
        print("❌ DB Error:", e)

# ✅ Fetch all stored predictions
def fetch_all_predictions():
    try:
        conn = get_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM predictions ORDER BY created_at DESC")
        rows = cursor.fetchall()
        conn.close()
        return rows
    except Exception as e:
        print("❌ Fetch Error:", e)
        return []
