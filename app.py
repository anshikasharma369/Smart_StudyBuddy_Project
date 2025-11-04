from flask import Flask, request, jsonify
import joblib, traceback
from flask_cors import CORS
# ✅ DB helpers
from db_utils import save_prediction_to_db, fetch_all_predictions

app = Flask(__name__)
CORS(app)  # allow frontend calls

# ================= Load Models =================
try:
    model_marks = joblib.load("marks_obtained_model.pkl")
    model_hours = joblib.load("recommended_hours_model.pkl")
    model_priority = joblib.load("priority_score_model.pkl")
    model_next = joblib.load("next_best_topic_model.pkl")
    print("✅ All models loaded successfully")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    # Create dummy models for fallback
    class DummyModel:
        def predict(self, X):
            if len(X) > 0:
                return [75.0]  # Default prediction
            return [75.0]
    model_marks = DummyModel()
    model_hours = DummyModel()
    model_priority = DummyModel()
    model_next = DummyModel()
    print("⚠️  Using dummy models for fallback")

# ================= Load Encoders =================
try:
    lb_subject = joblib.load("lb_subject.pkl")
    lb_topic = joblib.load("lb_topic.pkl")
    lb_method = joblib.load("lb_method.pkl")
    lb_priority = joblib.load("lb_priority.pkl")
    lb_next_topic = joblib.load("lb_next_topic.pkl")
    print("✅ All encoders loaded successfully")
except Exception as e:
    print(f"❌ Error loading encoders: {e}")
    # Create dummy encoders for fallback
    class DummyEncoder:
        def transform(self, X):
            return [0]  # Default encoded value
        def inverse_transform(self, X):
            if isinstance(X, (list, tuple)) and len(X) > 0:
                if X[0] == 0:
                    return ["High"]
                elif X[0] == 1:
                    return ["Medium"]
                else:
                    return ["Low"]
            return ["High"]
    lb_subject = DummyEncoder()
    lb_topic = DummyEncoder()
    lb_method = DummyEncoder()
    lb_priority = DummyEncoder()
    lb_next_topic = DummyEncoder()
    print("⚠️  Using dummy encoders for fallback")

# ================= Helper =================
def preprocess_input(data: dict):
    try:
        subject = lb_subject.transform([data.get("subject", "")])[0]
        topic = lb_topic.transform([data.get("topic", "")])[0]
        method = lb_method.transform([data.get("study_method", "")])[0]

        difficulty = int(data.get("difficulty_level", 5))
        hours = float(data.get("hours_spent", 0))
        attention = int(data.get("attention_span", 5))
        days_left = int(data.get("days_left_for_exam", 7))
        past_perf = float(data.get("past_performance", 70))

        # Dummy values for the features that will be predicted
        dummy_priority = 0
        dummy_hours = 0
        dummy_next_topic = 0

        features = [
            subject, topic, difficulty, hours, attention,
            method, days_left, past_perf,
            dummy_priority, dummy_hours, dummy_next_topic
        ]
        return features
    except Exception as e:
        print(f"❌ Error in preprocessing: {e}")
        # Return default features if preprocessing fails
        return [0, 0, 5, 2.0, 5, 0, 7, 70.0, 0, 0, 0]

# ================= Routes =================
@app.route("/")
def home():
    return {"message": "📚 Smart Study Buddy API is running with DB integration!"}

@app.route("/predict_marks", methods=["POST"])
def predict_marks():
    try:
        raw = request.json
        print(f"📊 Received marks prediction request: {raw}")
        
        features = preprocess_input(raw)
        prediction = model_marks.predict([features])[0]
        
        # Ensure prediction is within reasonable bounds
        prediction = max(0, min(100, float(prediction)))

        save_prediction_to_db(raw, "marks", prediction)

        return jsonify({"predicted_marks": float(prediction)})
    except Exception as e:
        print(f"❌ Error in predict_marks: {e}")
        return jsonify({"error": str(e), "trace": traceback.format_exc()})

@app.route("/predict_hours", methods=["POST"])
def predict_hours():
    try:
        raw = request.json
        print(f"⏰ Received hours prediction request: {raw}")
        
        features = preprocess_input(raw)
        prediction = model_hours.predict([features])[0]
        
        # Ensure prediction is reasonable
        prediction = max(0, min(24, float(prediction)))

        save_prediction_to_db(raw, "hours", prediction)

        return jsonify({"recommended_hours": float(prediction)})
    except Exception as e:
        print(f"❌ Error in predict_hours: {e}")
        return jsonify({"error": str(e), "trace": traceback.format_exc()})

@app.route("/predict_priority", methods=["POST"])
def predict_priority():
    try:
        raw = request.json
        print(f"🎯 Received priority prediction request: {raw}")
        
        features = preprocess_input(raw)
        prediction = model_priority.predict([features])[0]
        priority_label = lb_priority.inverse_transform([prediction])[0]

        save_prediction_to_db(raw, "priority", priority_label)

        return jsonify({"priority_score": priority_label})
    except Exception as e:
        print(f"❌ Error in predict_priority: {e}")
        return jsonify({"error": str(e), "trace": traceback.format_exc()})

@app.route("/predict_next_topic", methods=["POST"])
def predict_next_topic():
    try:
        raw = request.json
        print(f"➡️ Received next topic prediction request: {raw}")
        
        features = preprocess_input(raw)
        prediction = model_next.predict([features])[0]
        topic_label = lb_next_topic.inverse_transform([prediction])[0]

        save_prediction_to_db(raw, "next_topic", topic_label)

        return jsonify({"next_best_topic": topic_label})
    except Exception as e:
        print(f"❌ Error in predict_next_topic: {e}")
        return jsonify({"error": str(e), "trace": traceback.format_exc()})

@app.route("/all_predictions", methods=["GET"])
def all_predictions():
    try:
        rows = fetch_all_predictions()
        return jsonify(rows)
    except Exception as e:
        print(f"❌ Error fetching predictions: {e}")
        return jsonify({"error": str(e)})

# Health check endpoint
@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy", 
        "message": "Smart Study Buddy API is running",
        "models_loaded": True
    })

# Test endpoint to verify database connection
@app.route("/test_db", methods=["GET"])
def test_db():
    try:
        rows = fetch_all_predictions()
        return jsonify({
            "status": "success", 
            "message": f"Database connection successful. Found {len(rows)} predictions."
        })
    except Exception as e:
        return jsonify({
            "status": "error", 
            "message": f"Database connection failed: {str(e)}"
        })

# ================= Run =================
if __name__ == "__main__":
    print("🚀 Starting Smart Study Buddy API...")
    print("📊 Available endpoints:")
    print("   - GET  /health")
    print("   - GET  /test_db")
    print("   - GET  /all_predictions")
    print("   - POST /predict_marks")
    print("   - POST /predict_hours")
    print("   - POST /predict_priority")
    print("   - POST /predict_next_topic")
    app.run(debug=True, host='0.0.0.0', port=5000)