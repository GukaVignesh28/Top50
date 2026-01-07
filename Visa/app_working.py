import os
import re
import json
import sqlite3
import faiss
import pickle
import subprocess
from flask import Flask, request, jsonify, send_from_directory
from sentence_transformers import SentenceTransformer

app = Flask(__name__)

# ---------------- CONFIG & MODELS ----------------
DB_PATH = 'C:/Visa/visa_hackathon_final (1).db'
INDEX_PATH = "rag/index.faiss"
DOCS_PATH = "rag/docs.pkl"
USER_INFO_PATH = "rag/user_info.json"
EMBED_SCRIPT = "rag/embed.py"

# Embedder for FAISS
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Groq API Configuration
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_API_KEY = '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'
GROQ_MODEL = "llama-3.3-70b-versatile"

SESSION_MEMORY = {}

# ---------------- UPDATED KEYWORD MAPS ----------------
PERSONA_MAP = {
    "traveler": [
        r"travel", r"flight", r"hotel", r"airport", r"vacation", 
        r"lounge", r"trip", r"journey", r"tour", r"holiday"
    ],
    "foodie": [
        r"dining", r"restaurant", r"food", r"cafe", r"zomato", 
        r"swiggy", r"eat", r"meal", r"cuisine", r"culinary"
    ],
    "shopper": [
        r"shopping", r"mall", r"retail", r"amazon", r"fashion", 
        r"grocery", r"store", r"purchase", r"buy", r"e-commerce"
    ],
    "professional": [
        r"professional", r"business", r"corporate", r"executive",
        r"work", r"office", r"enterprise", r"b2b", r"career",
        r"doctor", r"physician", r"surgeon", r"medical", r"healthcare",
        r"engineer", r"developer", r"programmer", r"software", r"technical",
        r"lawyer", r"attorney", r"legal", r"advocate", r"counsel",
        r"teacher", r"professor", r"educator", r"instructor", r"faculty",
        r"accountant", r"cpa", r"auditor", r"finance", r"accounting",
        r"manager", r"director", r"ceo", r"cfo", r"cto",
        r"entrepreneur", r"founder", r"startup", r"business owner",
        r"consultant", r"advisor", r"consulting",
        r"salesperson", r"sales executive", r"marketing",
        r"designer", r"creative", r"artist", r"graphic",
        r"analyst", r"data analyst", r"business analyst",
        r"architect", r"architectural",
        r"freelancer", r"freelance", r"self-employed", r"independent"
    ],
    "student": [
        r"student", r"college", r"university", r"education",
        r"academic", r"campus", r"study", r"scholar"
    ],
    "family": [
        r"family", r"kids", r"children", r"parent", r"spouse",
        r"household", r"home", r"family-friendly"
    ],
    "vip": [
        r"vip", r"premium", r"luxury", r"exclusive", r"elite",
        r"concierge", r"priority", r"high-end"
    ]
}

LOCATION_MAP = {
    "chennai": [
        r"chennai", r"madras", r"tamil nadu", r"tn", 
        r"t\.?\s*nagar", r"anna nagar", r"velachery", r"adyar",
        r"mylapore", r"egmore", r"mount road"
    ],
    "india": [
        r"india", r"indian", r"domestic", r"local", r"within india",
        r"mumbai", r"delhi", r"bangalore", r"kolkata", r"hyderabad",
        r"pune", r"ahmedabad", r"jaipur", r"metro", r"tier-\d+ city"
    ],
    "global": [
        r"global", r"international", r"abroad", r"overseas", r"foreign",
        r"worldwide", r"world", r"outside india", r"us", r"uk", r"europe",
        r"asia", r"america", r"dubai", r"singapore", r"london", r"new york"
    ]
}

# ---------------- UTILITIES ----------------

def call_llm_api(prompt, max_tokens=1000):
    """Call Groq API for chat completion using open-source LLMs"""
    try:
        import requests
        
        if not GROQ_API_KEY:
            print("[ERROR] GROQ_API_KEY not set!")
            print("[INFO] Get your free API key at: https://console.groq.com/")
            return None
        
        payload = {
            "model": GROQ_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful credit card benefits advisor. Provide clear, accurate information based only on the benefits provided to you."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "top_p": 1,
            "stream": False
        }
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {GROQ_API_KEY}"
        }
        
        response = requests.post(
            GROQ_API_URL,
            headers=headers,
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            message = data.get("choices", [{}])[0].get("message", {})
            content = message.get("content", "").strip()
            
            usage = data.get("usage", {})
            print(f"[DEBUG] Groq API - Tokens used: {usage.get('total_tokens', 0)}")
            
            return content
        else:
            print(f"[ERROR] Groq API error: {response.status_code} - {response.text}")
            return None
            
    except Exception as e:
        print(f"[ERROR] Groq API call failed: {e}")
        return None

def luhn_check(card):
    """Validate card number using Luhn algorithm"""
    digits = [int(d) for d in card]
    for i in range(len(digits)-2, -1, -2):
        digits[i] *= 2
        if digits[i] > 9: digits[i] -= 9
    return sum(digits) % 10 == 0

def get_card_info(card_last_four):
    """Get card tier, bank, and type from card_registry"""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT tier, bank, type
            FROM card_registry
            WHERE bin_range LIKE ?
            LIMIT 1
        """, [f"%{card_last_four}"])
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return {
                'tier': result[0],
                'bank': result[1],
                'type': result[2]
            }
        return None
    except Exception as e:
        print(f"Error getting card info: {e}")
        return None

def extract_tags(text, mapping):
    """Extract persona or location tags from text"""
    text = text.lower()
    print(f"[DEBUG] Extracting tags from: '{text}'")
    
    if mapping == PERSONA_MAP:
        for tag in ["professional", "student", "vip", "family"]:
            if tag in mapping:
                patterns = mapping[tag]
                for p in patterns:
                    try:
                        if re.search(rf"\b{p}\b", text, re.IGNORECASE):
                            print(f"[DEBUG] ✓ Matched persona '{tag}'")
                            return tag
                    except re.error:
                        continue
        
        for tag in ["traveler", "foodie", "shopper"]:
            if tag in mapping:
                patterns = mapping[tag]
                for p in patterns:
                    try:
                        if re.search(rf"\b{p}\b", text, re.IGNORECASE):
                            print(f"[DEBUG] ✓ Matched persona '{tag}'")
                            return tag
                    except re.error:
                        continue
    else:
        priority_order = ["chennai", "india", "global"]
        for tag in priority_order:
            if tag in mapping:
                patterns = mapping[tag]
                for p in patterns:
                    try:
                        if re.search(rf"\b{p}\b", text, re.IGNORECASE):
                            print(f"[DEBUG] ✓ Matched location '{tag}'")
                            return tag
                    except re.error:
                        continue
    
    return None

def translate_text(text, target_lang='ta'):
    """Translate text using googletrans library"""
    try:
        from googletrans import Translator
        translator = Translator()
        
        if target_lang == 'en':
            return text
        
        result = translator.translate(text, dest=target_lang)
        return result.text
    except Exception as e:
        print(f"[ERROR] Translation failed: {e}")
        return text

def save_user_info_to_json(user_info):
    """Save user_info to JSON file"""
    try:
        os.makedirs("rag", exist_ok=True)
        
        required_fields = ["card_last_four", "tier", "bank", "card_type", "persona", "location", "query"]
        for field in required_fields:
            if field not in user_info:
                user_info[field] = None
        
        with open(USER_INFO_PATH, "w") as f:
            json.dump(user_info, f, indent=4)
        
        print(f"[SUCCESS] user_info.json saved successfully")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to save user_info.json: {e}")
        return False

def run_embed_script():
    """Run the embed.py script to regenerate FAISS index"""
    try:
        result = subprocess.run(
            ["python", EMBED_SCRIPT],
            capture_output=True,
            text=True,
            timeout=60
        )
        if result.returncode != 0:
            print(f"Embed script error: {result.stderr}")
            return False
        print(f"Embed script output: {result.stdout}")
        return True
    except Exception as e:
        print(f"Failed to run embed script: {e}")
        return False

def get_benefits_from_faiss(query, top_k=5):
    """Query the FAISS index to get relevant benefits"""
    try:
        if not os.path.exists(INDEX_PATH) or not os.path.exists(DOCS_PATH):
            print("[ERROR] FAISS index files not found")
            return []
        
        index = faiss.read_index(INDEX_PATH)
        with open(DOCS_PATH, "rb") as f:
            all_docs = pickle.load(f)
        
        if not all_docs or (len(all_docs) == 1 and "No benefits available" in all_docs[0]):
            return []
        
        query_vec = embedder.encode([query])
        distances, indices = index.search(query_vec, k=min(top_k, len(all_docs)))
        
        relevant_docs = [all_docs[i] for i in indices[0] if i < len(all_docs)]
        print(f"[DEBUG] Retrieved {len(relevant_docs)} relevant documents")
        
        return relevant_docs
    except Exception as e:
        print(f"[ERROR] FAISS query error: {e}")
        return []

def get_benefits_from_db_fallback(card_last_four, persona=None, location=None):
    """Fallback: Query the database directly to get benefits"""
    try:
        card_info = get_card_info(card_last_four)
        if not card_info:
            return []
        
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        query = """
            SELECT DISTINCT
                bm.title,
                bm.category,
                bm.short_desc,
                bm.full_terms,
                bm.location_tags,
                bm.persona_tags
            FROM benefits_master bm
            JOIN benefit_eligibility be ON bm.benefit_id = be.benefit_id
            WHERE be.card_tier = ?
        """
        params = [card_info['tier']]
        
        if persona:
            query += " AND (bm.persona_tags LIKE ? OR bm.category LIKE ?)"
            params.extend([f"%{persona}%", f"%{persona}%"])
        
        if location:
            query += " AND bm.location_tags LIKE ?"
            params.append(f"%{location}%")
        
        query += " LIMIT 15"
        
        cursor.execute(query, params)
        results = cursor.fetchall()
        conn.close()
        
        formatted = []
        for title, category, desc, terms, loc_tags, pers_tags in results:
            doc = f"Benefit: {title}\nCategory: {category}\nDescription: {desc}"
            if loc_tags:
                doc += f"\nAvailable at: {loc_tags}"
            if pers_tags:
                doc += f"\nPerfect for: {pers_tags}"
            formatted.append(doc)
        
        return formatted
    except Exception as e:
        print(f"Database fallback error: {e}")
        return []

def format_benefits_for_llm(benefit_docs):
    """Format benefit documents into a context string for the LLM"""
    if not benefit_docs:
        return "No specific benefits found for your query."
    
    context = "Here are the relevant benefits for your card:\n\n"
    for idx, doc in enumerate(benefit_docs, 1):
        context += f"{idx}. {doc}\n\n"
    return context

def format_response_neatly(response_text):
    """Format the response in a neat line-by-line format"""
    lines = response_text.split('\n')
    formatted_lines = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        if line.startswith('•') or line.startswith('-') or line.startswith('*'):
            formatted_lines.append(f"  {line}")
        elif re.match(r'^\d+\.', line):
            formatted_lines.append(f"  {line}")
        else:
            formatted_lines.append(line)
    
    formatted_text = '\n\n'.join(formatted_lines)
    return formatted_text

def generate_fallback_response(benefit_docs, user_msg):
    """Generate a structured response when LLM fails"""
    if not benefit_docs or benefit_docs == ["No benefits available for your card and preferences."]:
        return "I apologize, but I couldn't find specific benefits matching your query.\n\nPlease try rephrasing your question or contact customer service for more details."
    
    response = "Based on your card, here are the relevant benefits:\n\n"
    
    for idx, doc in enumerate(benefit_docs[:5], 1):
        lines = doc.split('\n')
        benefit_title = ""
        benefit_desc = ""
        
        for line in lines:
            if "Benefit:" in line:
                benefit_title = line.replace("Benefit:", "").strip()
            elif "Description:" in line:
                benefit_desc = line.replace("Description:", "").strip()
        
        if benefit_title:
            response += f"✓ {benefit_title}\n"
            if benefit_desc:
                response += f"  {benefit_desc[:150]}...\n\n"
    
    if len(benefit_docs) > 5:
        response += f"\nPlus {len(benefit_docs) - 5} more benefits!\n\nAsk me about specific categories for details."
    
    return format_response_neatly(response)

# ---------------- ROUTES ----------------

@app.route("/")
def home():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    return send_from_directory(root_dir, "index.html")

@app.route("/process", methods=["POST"])
def process():
    """Initialize session with card number and initial query"""
    data = request.json
    user_query = data.get("user_query", "")
    card_number = re.sub(r"\D", "", data.get("card", ""))
    
    if not card_number or not luhn_check(card_number):
        return jsonify({"error": "Invalid Card Number"}), 400

    card_last_four = card_number[-4:]
    
    card_info = get_card_info(card_last_four)
    if not card_info:
        return jsonify({"error": "Card not found in registry"}), 404

    persona = extract_tags(user_query, PERSONA_MAP)
    location = extract_tags(user_query, LOCATION_MAP)
    
    user_info = {
        "card_last_four": card_last_four,
        "tier": card_info['tier'],
        "bank": card_info['bank'],
        "card_type": card_info['type'],
        "persona": persona,
        "location": location,
        "query": user_query
    }

    save_user_info_to_json(user_info)

    embed_success = run_embed_script()
    
    if embed_success:
        benefit_docs = get_benefits_from_faiss(user_query, top_k=10)
        if not benefit_docs or benefit_docs == ["No benefits available for your card and preferences."]:
            benefit_docs = get_benefits_from_db_fallback(card_last_four, persona, location)
    else:
        benefit_docs = get_benefits_from_db_fallback(card_last_four, persona, location)

    benefits_context = format_benefits_for_llm(benefit_docs)

    session_id = card_last_four
    SESSION_MEMORY[session_id] = {
        "benefits_context": benefits_context,
        "history": [],
        "user_info": user_info,
        "benefit_docs": benefit_docs
    }
    
    welcome_msg = f"Welcome! I found {len(benefit_docs)} benefits for your {card_info['bank']} {card_info['tier']} card"
    
    if persona:
        welcome_msg += f" tailored for {persona}s"
    
    if location:
        welcome_msg += f" available in {location}"
    
    welcome_msg += ".\n\nHow can I help you today?"

    return jsonify({
        "status": "Session initialized", 
        "session_id": session_id, 
        "user_info": user_info,
        "benefits_found": len(benefit_docs),
        "welcome_message": welcome_msg
    })

@app.route("/chat", methods=["POST"])
def chat():
    """Handle ongoing conversation with dynamic benefit updates"""
    data = request.json
    session_id = data.get("session_id")
    user_msg = data.get("message", "").strip()
    
    if not user_msg:
        return jsonify({"error": "Empty message"}), 400
    
    session = SESSION_MEMORY.get(session_id)
    if not session:
        return jsonify({"error": "Session expired or not found"}), 401

    new_persona = extract_tags(user_msg, PERSONA_MAP)
    new_location = extract_tags(user_msg, LOCATION_MAP)

    tags_updated = False
    old_persona = session['user_info'].get('persona')
    old_location = session['user_info'].get('location')
    
    if new_persona and new_persona != old_persona:
        session['user_info']['persona'] = new_persona
        tags_updated = True
    
    if new_location and new_location != old_location:
        session['user_info']['location'] = new_location
        tags_updated = True
    
    if tags_updated:
        session['user_info']['query'] = user_msg
        save_user_info_to_json(session['user_info'])
        
        embed_success = run_embed_script()
        
        if embed_success:
            benefit_docs = get_benefits_from_faiss(user_msg, top_k=10)
            if not benefit_docs or benefit_docs == ["No benefits available for your card and preferences."]:
                benefit_docs = get_benefits_from_db_fallback(
                    session['user_info']['card_last_four'],
                    session['user_info'].get('persona'),
                    session['user_info'].get('location')
                )
        else:
            benefit_docs = get_benefits_from_db_fallback(
                session['user_info']['card_last_four'],
                session['user_info'].get('persona'),
                session['user_info'].get('location')
            )
        
        session['benefits_context'] = format_benefits_for_llm(benefit_docs)
        session['benefit_docs'] = benefit_docs

    history_str = "\n".join([
        f"{m['role'].title()}: {m['content']}" 
        for m in session["history"][-4:]
    ])

    persona_str = session['user_info'].get('persona', 'general users')
    
    system_context = f"""You are a helpful credit card benefits advisor for {session['user_info']['bank']} {session['user_info']['tier']} cardholders.

Your task is to answer questions about card benefits for {persona_str} using ONLY the information provided below.

IMPORTANT: Respond in a clear, line-by-line format with proper spacing.

AVAILABLE BENEFITS:
{session['benefits_context']}"""

    user_prompt = user_msg
    
    if history_str:
        user_prompt = f"Previous conversation:\n{history_str}\n\nCurrent question: {user_msg}"

    full_prompt = f"{system_context}\n\nUser: {user_prompt}\n\nProvide a helpful answer based on the benefits listed above:"

    response = call_llm_api(full_prompt, max_tokens=1000)
    
    if not response:
        response = generate_fallback_response(session['benefit_docs'], user_msg)
    else:
        response = format_response_neatly(response)
        
        if (len(session.get('benefit_docs', [])) > 0 and 
            ("no benefits" in response.lower() or 
             "don't have any" in response.lower() or
             "couldn't find" in response.lower())):
            
            response = generate_fallback_response(session['benefit_docs'], user_msg)

    session["history"].append({"role": "user", "content": user_msg})
    session["history"].append({"role": "assistant", "content": response})

    return jsonify({
        "response": response, 
        "updated_tags": session['user_info'],
        "tags_updated": tags_updated,
        "benefits_count": len(session.get('benefit_docs', []))
    })

@app.route("/translate", methods=["POST"])
def translate():
    """Translate text between English and Tamil"""
    data = request.json
    text = data.get("text", "")
    target_lang = data.get("target_lang", "ta")
    
    if not text:
        return jsonify({"error": "No text provided"}), 400
    
    translated_text = translate_text(text, target_lang)
    
    return jsonify({
        "original": text,
        "translated": translated_text,
        "target_lang": target_lang
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)