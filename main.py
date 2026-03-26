from flask import Flask, request, render_template, jsonify  # Import jsonify
import numpy as np
import pandas as pd
import pickle
import anthropic
import os
from dotenv import load_dotenv

load_dotenv()

# flask app
app = Flask(__name__)

# ── Anthropic client ──────────────────────────────────────
_api_key  = os.getenv("ANTHROPIC_API_KEY", "")           # ← ADD
ai_client = anthropic.Anthropic(api_key=_api_key) if _api_key else None  # ← ADD

# ── Chatbot system prompt ─────────────────────
CHAT_SYSTEM_PROMPT = """You are MediSense Assistant — a friendly, knowledgeable AI health guide
built into the MediSense disease prediction platform.

Your role is to:
- Help users understand their symptoms in plain, clear language
- Explain the 41 diseases MediSense can detect and what they mean
- Walk users through their diagnosis results — medications, diet, precautions, workouts
- Answer general health, wellness, and prevention questions

Tone: warm, calm, empathetic. Keep answers concise (2-4 paragraphs).

Always end responses involving diagnoses or medications with:
⚕️ Remember: I am an AI assistant, not a doctor. Please consult a qualified healthcare
professional for proper diagnosis and treatment."""


# load databasedataset===================================
sym_des = pd.read_csv("D:\Medicine-Recommendation-System-Personalized-Medical-Recommendation-System-with-Machine-Learning-main\datasets\symtoms_df.csv")
precautions = pd.read_csv("D:\Medicine-Recommendation-System-Personalized-Medical-Recommendation-System-with-Machine-Learning-main\datasets\precautions_df.csv")
workout = pd.read_csv("D:\Medicine-Recommendation-System-Personalized-Medical-Recommendation-System-with-Machine-Learning-main\datasets\workout_df.csv")
description = pd.read_csv("D:\Medicine-Recommendation-System-Personalized-Medical-Recommendation-System-with-Machine-Learning-main\datasets\description.csv")
medications = pd.read_csv("D:\Medicine-Recommendation-System-Personalized-Medical-Recommendation-System-with-Machine-Learning-main\datasets\medications.csv")
diets = pd.read_csv("D:\Medicine-Recommendation-System-Personalized-Medical-Recommendation-System-with-Machine-Learning-main\datasets\diets.csv")


# load model===========================================
svc = pickle.load(open('models/svc.pkl','rb'))


#============================================================
# custome and helping functions
#==========================helper funtions================
symptoms_dict = {
    'itching': 0, 'skin_rash': 1, 'nodal_skin_eruptions': 2, 'continuous_sneezing': 3,
    'shivering': 4, 'chills': 5, 'joint_pain': 6, 'stomach_pain': 7, 'acidity': 8,
    'ulcers_on_tongue': 9, 'muscle_wasting': 10, 'vomiting': 11, 'burning_micturition': 12,
    'spotting_ urination': 13, 'fatigue': 14, 'weight_gain': 15, 'anxiety': 16,
    'cold_hands_and_feets': 17, 'mood_swings': 18, 'weight_loss': 19, 'restlessness': 20,
    'lethargy': 21, 'patches_in_throat': 22, 'irregular_sugar_level': 23, 'cough': 24,
    'high_fever': 25, 'sunken_eyes': 26, 'breathlessness': 27, 'sweating': 28,
    'dehydration': 29, 'indigestion': 30, 'headache': 31, 'yellowish_skin': 32,
    'dark_urine': 33, 'nausea': 34, 'loss_of_appetite': 35, 'pain_behind_the_eyes': 36,
    'back_pain': 37, 'constipation': 38, 'abdominal_pain': 39, 'diarrhoea': 40,
    'mild_fever': 41, 'yellow_urine': 42, 'yellowing_of_eyes': 43, 'acute_liver_failure': 44,
    'fluid_overload': 45, 'swelling_of_stomach': 46, 'swelled_lymph_nodes': 47,
    'malaise': 48, 'blurred_and_distorted_vision': 49, 'phlegm': 50,
    'throat_irritation': 51, 'redness_of_eyes': 52, 'sinus_pressure': 53,
    'runny_nose': 54, 'congestion': 55, 'chest_pain': 56, 'weakness_in_limbs': 57,
    'fast_heart_rate': 58, 'pain_during_bowel_movements': 59, 'pain_in_anal_region': 60,
    'bloody_stool': 61, 'irritation_in_anus': 62, 'neck_pain': 63, 'dizziness': 64,
    'cramps': 65, 'bruising': 66, 'obesity': 67, 'swollen_legs': 68,
    'swollen_blood_vessels': 69, 'puffy_face_and_eyes': 70, 'enlarged_thyroid': 71,
    'brittle_nails': 72, 'swollen_extremeties': 73, 'excessive_hunger': 74,
    'extra_marital_contacts': 75, 'drying_and_tingling_lips': 76, 'slurred_speech': 77,
    'knee_pain': 78, 'hip_joint_pain': 79, 'muscle_weakness': 80, 'stiff_neck': 81,
    'swelling_joints': 82, 'movement_stiffness': 83, 'spinning_movements': 84,
    'loss_of_balance': 85, 'unsteadiness': 86, 'weakness_of_one_body_side': 87,
    'loss_of_smell': 88, 'bladder_discomfort': 89, 'foul_smell_of urine': 90,
    'continuous_feel_of_urine': 91, 'passage_of_gases': 92, 'internal_itching': 93,
    'toxic_look_(typhos)': 94, 'depression': 95, 'irritability': 96,
    'muscle_pain': 97, 'altered_sensorium': 98, 'red_spots_over_body': 99,
    'belly_pain': 100, 'abnormal_menstruation': 101, 'dischromic _patches': 102,
    'watering_from_eyes': 103, 'increased_appetite': 104, 'polyuria': 105,
    'family_history': 106, 'mucoid_sputum': 107, 'rusty_sputum': 108,
    'lack_of_concentration': 109, 'visual_disturbances': 110, 'receiving_blood_transfusion': 111,
    'receiving_unsterile_injections': 112, 'coma': 113, 'stomach_bleeding': 114,
    'distention_of_abdomen': 115, 'history_of_alcohol_consumption': 116,
    'fluid_overload.1': 117, 'blood_in_sputum': 118, 'prominent_veins_on_calf': 119,
    'palpitations': 120, 'painful_walking': 121, 'pus_filled_pimples': 122,
    'blackheads': 123, 'scurring': 124, 'skin_peeling': 125, 'silver_like_dusting': 126,
    'small_dents_in_nails': 127, 'inflammatory_nails': 128, 'blister': 129,
    'red_sore_around_nose': 130, 'yellow_crust_ooze': 131
}
 
# ─────────────────────────────────────────────
# Alias Map  (common natural words → exact key)
# Covers the most frequent mismatches users type
# ─────────────────────────────────────────────
SYMPTOM_ALIASES = {
    # fever variants
    'fever':              'high_fever',
    'temperature':        'high_fever',
    'high temperature':   'high_fever',
    'low fever':          'mild_fever',
    'slight fever':       'mild_fever',
 
    # pain shortcuts
    'stomach ache':       'stomach_pain',
    'tummy ache':         'stomach_pain',
    'belly ache':         'belly_pain',
    'back ache':          'back_pain',
    'backache':           'back_pain',
    'headache':           'headache',
    'head ache':          'headache',
    'chest ache':         'chest_pain',
    'knee ache':          'knee_pain',
    'neck ache':          'neck_pain',
    'joint ache':         'joint_pain',
    'muscle ache':        'muscle_pain',
    'hip pain':           'hip_joint_pain',
    'eye pain':           'pain_behind_the_eyes',
 
    # digestive
    'loose motion':       'diarrhoea',
    'loose motions':      'diarrhoea',
    'diarrhea':           'diarrhoea',
    'loose stools':       'diarrhoea',
    'upset stomach':      'indigestion',
    'gas':                'passage_of_gases',
    'bloating':           'distention_of_abdomen',
    'blood in stool':     'bloody_stool',
    'no appetite':        'loss_of_appetite',
    'appetite loss':      'loss_of_appetite',
    'not eating':         'loss_of_appetite',
    'nausea':             'nausea',
    'vomit':              'vomiting',
    'throwing up':        'vomiting',
 
    # respiratory
    'cold':               'congestion',
    'common cold':        'congestion',
    'running nose':       'runny_nose',
    'runny nose':         'runny_nose',
    'blocked nose':       'congestion',
    'stuffy nose':        'congestion',
    'sneezing':           'continuous_sneezing',
    'shortness of breath':'breathlessness',
    'difficulty breathing':'breathlessness',
    'breathless':         'breathlessness',
    'mucus':              'phlegm',
    'sputum':             'phlegm',
    'sore throat':        'throat_irritation',
 
    # skin
    'rash':               'skin_rash',
    'pimples':            'pus_filled_pimples',
    'acne':               'pus_filled_pimples',
    'itchy':              'itching',
    'itchy skin':         'itching',
    'peeling skin':       'skin_peeling',
    'blisters':           'blister',
    'blister':            'blister',
    'yellow skin':        'yellowish_skin',
 
    # general
    'tired':              'fatigue',
    'tiredness':          'fatigue',
    'exhaustion':         'fatigue',
    'exhausted':          'fatigue',
    'weakness':           'fatigue',
    'weak':               'fatigue',
    'dizzy':              'dizziness',
    'light headed':       'dizziness',
    'lightheaded':        'dizziness',
    'sweating':           'sweating',
    'chills':             'chills',
    'shivering':          'shivering',
    'trembling':          'shivering',
    'dehydrated':         'dehydration',
    'weight loss':        'weight_loss',
    'losing weight':      'weight_loss',
    'weight gain':        'weight_gain',
    'gaining weight':     'weight_gain',
    'anxiety':            'anxiety',
    'anxious':            'anxiety',
    'depressed':          'depression',
    'low mood':           'depression',
    'mood swings':        'mood_swings',
    'irritable':          'irritability',
    'restless':           'restlessness',
    'sleepy':             'lethargy',
    'lethargic':          'lethargy',
 
    # urinary
    'burning urination':  'burning_micturition',
    'painful urination':  'burning_micturition',
    'frequent urination': 'continuous_feel_of_urine',
    'urge to urinate':    'continuous_feel_of_urine',
    'dark urine':         'dark_urine',
    'yellow urine':       'yellow_urine',
    'foul urine':         'foul_smell_of urine',
    'smelly urine':       'foul_smell_of urine',
 
    # eyes
    'red eyes':           'redness_of_eyes',
    'watery eyes':        'watering_from_eyes',
    'blurry vision':      'blurred_and_distorted_vision',
    'blurred vision':     'blurred_and_distorted_vision',
    'yellow eyes':        'yellowing_of_eyes',
 
    # cardiovascular
    'palpitation':        'palpitations',
    'heart racing':       'fast_heart_rate',
    'fast heartbeat':     'fast_heart_rate',
    'irregular heartbeat':'palpitations',
 
    # neurological
    'slurred speech':     'slurred_speech',
    'stiff neck':         'stiff_neck',
    'loss of balance':    'loss_of_balance',
    'can not smell':      'loss_of_smell',
    'no smell':           'loss_of_smell',
    'spinning':           'spinning_movements',
    'vertigo':            'spinning_movements',
}

# ─────────────────────────────────────────────
# Fuzzy symptom resolver
# Strategy: alias map → exact match → partial/substring match
# ─────────────────────────────────────────────
def resolve_symptom(raw: str) -> str | None:
    """
    Given a raw user string, return the best matching key in symptoms_dict.
    Returns None if no reasonable match is found.
    """
    cleaned = raw.strip().lower().replace('-', '_').replace(' ', '_')
    natural = raw.strip().lower()
 
    # 1. Exact match (already correct)
    if cleaned in symptoms_dict:
        return cleaned
 
    # 2. Alias map (natural language → canonical)
    if natural in SYMPTOM_ALIASES:
        return SYMPTOM_ALIASES[natural]
    if cleaned in SYMPTOM_ALIASES:
        return SYMPTOM_ALIASES[cleaned]
 
    # 3. Partial substring match against dict keys
    #    e.g. "fever" hits "high_fever" and "mild_fever" → pick highest priority
    candidates = [k for k in symptoms_dict if natural in k or cleaned in k]
    if candidates:
        # Prefer shorter (more specific) key
        return sorted(candidates, key=len)[0]
 
    # 4. Reverse substring: dict key words inside user input
    #    e.g. "I have a bad headache" → "headache"
    candidates = [k for k in symptoms_dict if k.replace('_', ' ') in natural]
    if candidates:
        return sorted(candidates, key=len, reverse=True)[0]
 
    return None
 
 
diseases_list = {
    15: 'Fungal infection', 4: 'Allergy', 16: 'GERD', 9: 'Chronic cholestasis',
    14: 'Drug Reaction', 33: 'Peptic ulcer diseae', 1: 'AIDS', 12: 'Diabetes',
    17: 'Gastroenteritis', 6: 'Bronchial Asthma', 23: 'Hypertension', 30: 'Migraine',
    7: 'Cervical spondylosis', 32: 'Paralysis (brain hemorrhage)', 28: 'Jaundice',
    29: 'Malaria', 8: 'Chicken pox', 11: 'Dengue', 37: 'Typhoid', 40: 'hepatitis A',
    19: 'Hepatitis B', 20: 'Hepatitis C', 21: 'Hepatitis D', 22: 'Hepatitis E',
    3: 'Alcoholic hepatitis', 36: 'Tuberculosis', 10: 'Common Cold', 34: 'Pneumonia',
    13: 'Dimorphic hemmorhoids(piles)', 18: 'Heart attack', 39: 'Varicose veins',
    26: 'Hypothyroidism', 24: 'Hyperthyroidism', 25: 'Hypoglycemia',
    31: 'Osteoarthritis', 5: 'Arthritis', 0: '(vertigo) Paroymsal Positional Vertigo',
    2: 'Acne', 38: 'Urinary tract infection', 35: 'Psoriasis', 27: 'Impetigo'
}
 
# ─────────────────────────────────────────────
# Helper: get recommendations for a disease
# ─────────────────────────────────────────────
def get_predicted_value(patient_symptoms):
    input_vector = np.zeros(len(symptoms_dict))

    for item in patient_symptoms:
        item = item.lower().strip().replace(" ", "_")

        if item in symptoms_dict:
            input_vector[symptoms_dict[item]] = 1
        else:
            print(f"Warning: '{item}' not found in symptoms dictionary.")

    pred_index = svc.predict([input_vector])[0]
    return diseases_list.get(pred_index, "Unknown Disease")
 
 
def helper(dis: str) -> dict:
    """Return all recommendation data for a given disease name."""
    # Description
    desc_row = description[description['Disease'] == dis]['Description']
    desc = desc_row.values[0] if not desc_row.empty else "No description available."
 
    # Precautions
    pre_row = precautions[precautions['Disease'] == dis][
        ['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']
    ]
    pre = pre_row.values.flatten().tolist() if not pre_row.empty else []
 
    # Medications
    med_row = medications[medications['Disease'] == dis]['Medication']
    med = [m.strip() for m in med_row.values[0].strip("[]'").split("', '")] \
        if not med_row.empty else []
 
    # Diet
    diet_row = diets[diets['Disease'] == dis]['Diet']
    die = [d.strip() for d in diet_row.values[0].strip("[]'").split("', '")] \
        if not diet_row.empty else []
 
    # Workout
    wrkout_row = workout[workout['disease'] == dis]['workout']
    wrkout = wrkout_row.values.tolist() if not wrkout_row.empty else []
 
    return {
        "description": desc,
        "precautions": [p for p in pre if isinstance(p, str) and p],
        "medications": med,
        "diet": die,
        "workout": wrkout,
    }
 
 
# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.route("/")
def index():
    symptom_list = sorted(symptoms_dict.keys())
    return render_template("index.html", symptom_list=symptom_list)
 
 
@app.route("/predict", methods=["POST"])
def predict():
    """Accept JSON or form data; return prediction + recommendations."""
    try:
        # Support both JSON API and HTML form submission
        if request.is_json:
            data = request.get_json()
            symptoms = data.get("symptoms", [])
        else:
            raw = request.form.get("symptoms", "")
            symptoms = [s.strip() for s in raw.split(",") if s.strip()]
 
        if not symptoms:
            return jsonify({"error": "No symptoms provided."}), 400
 
        # ── Resolve each symptom: alias map + fuzzy matching ──
        resolved_valid   = {}   # original → resolved key
        unresolved = []
 
        for s in symptoms:
            key = resolve_symptom(s)
            if key:
                resolved_valid[s] = key
            else:
                unresolved.append(s)
 
        if not resolved_valid:
            return jsonify({
                "error": "None of the provided symptoms were recognised.",
                "invalid_symptoms": unresolved
            }), 400
 
        valid   = list(resolved_valid.values())   # resolved canonical keys
        invalid = unresolved
 
        # Log any auto-corrected symptoms for transparency
        corrections = {orig: res for orig, res in resolved_valid.items() if orig.lower().replace(' ','_') != res}
 
        disease = get_predicted_value(valid)
        data    = helper(disease)
 
        result = {
            "disease":      disease,
            "description":  data["description"],
            "precautions":  data["precautions"],
            "medications":  data["medications"],
            "diet":         data["diet"],
            "workout":      data["workout"],
            "valid_symptoms":   valid,
            "invalid_symptoms": invalid,
        }
 
        if request.is_json:
            return jsonify(result)
 
        # HTML form: re-render with results
        symptom_list = sorted(symptoms_dict.keys())
        return render_template("index.html", result=result, symptom_list=symptom_list,
                               selected_symptoms=valid)
 
    except Exception as e:
        app.logger.error(f"Prediction error: {e}")
        return jsonify({"error": "Internal server error. Please try again."}), 500
 
# ─────────────────────────────────────────────
# ✨ AI Chatbot Route
# ─────────────────────────────────────────────
@app.route("/chat", methods=["POST"])
def chat():
    """
    POST body:
      {
        "messages": [{"role":"user","content":"..."},...],   ← full history
        "context":  {                                         ← optional, injected after diagnosis
          "disease":     "Fungal infection",
          "symptoms":    ["itching", "skin_rash"],
          "medications": [...],
          "diet":        [...],
          "precautions": [...],
          "workout":     [...]
        }
      }
    Returns:
      { "reply": "..." }
    """
    # ── Guard: no API key configured ──────────────────────────
    if not ai_client:
        return jsonify({
            "error": "Chatbot not configured. Add ANTHROPIC_API_KEY to your .env file."
        }), 503
 
    try:
        body     = request.get_json(force=True)
        messages = body.get("messages", [])
        context  = body.get("context", {})
 
        if not messages:
            return jsonify({"error": "No messages provided."}), 400
 
        # ── Inject diagnosis context into system prompt if available ──
        system = CHAT_SYSTEM_PROMPT
        if context.get("disease"):
            system += f"""
 
═══ ACTIVE SESSION CONTEXT ═══
The user has just received a MediSense diagnosis. Use this to personalise your answers:
  Predicted disease : {context.get('disease', 'N/A')}
  Symptoms entered  : {', '.join(context.get('symptoms', []))}
  Medications       : {', '.join(context.get('medications', []))}
  Diet advice       : {', '.join(context.get('diet', []))}
  Precautions       : {', '.join(context.get('precautions', []))}
  Workout advice    : {', '.join(context.get('workout', []))}
 
When the user asks "what does this mean?", "tell me more", "is this serious?" etc.,
refer directly to this diagnosis context in your answer.
══════════════════════════════"""
 
        # ── Keep last 20 messages to control token usage ──────────
        trimmed = messages[-20:]
 
        # ── Call Claude ───────────────────────────────────────────
        response = ai_client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1024,
            system=system,
            messages=trimmed
        )
 
        return jsonify({"reply": response.content[0].text})
 
    except anthropic.AuthenticationError:
        return jsonify({"error": "Invalid API key. Check ANTHROPIC_API_KEY in .env"}), 401
    except anthropic.RateLimitError:
        return jsonify({"error": "Rate limit reached. Please wait a moment and try again."}), 429
    except Exception as e:
        app.logger.error(f"Chat error: {e}")
        return jsonify({"error": "Chat unavailable right now. Please try again."}), 500


# ─────────────────────────────────────────────
# Other pages
# ─────────────────────────────────────────────

@app.route("/api/symptoms")
def api_symptoms():
    """Return full list of valid symptoms as JSON."""
    return jsonify({"symptoms": sorted(symptoms_dict.keys())})
 
 
@app.route("/about")
def about():
    return render_template("about.html")
 
 
@app.route("/blog")
def blog():
    return render_template("blog.html")
 
 
@app.route("/contact")
def contact():
    return render_template("contact.html")
 
 
if __name__ == "__main__":
    app.run(debug=True)
