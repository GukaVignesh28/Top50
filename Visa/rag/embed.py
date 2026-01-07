import sqlite3
import json
import pandas as pd
import faiss
import os
import pickle
from sentence_transformers import SentenceTransformer

# Load Model
model = SentenceTransformer("all-MiniLM-L6-v2")
db_path = 'C:/Visa/visa_hackathon_final (1).db'

def get_card_info(card_last_four):
    """Get card tier and bank from card_registry using last 4 digits"""
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        # Query to find card info by matching last 4 digits in bin_range
        cursor.execute("""
            SELECT tier, bank, type
            FROM card_registry
            WHERE bin_range LIKE ?
            LIMIT 1
        """, [f"%{card_last_four}"])
        result = cursor.fetchone()
        
        if result:
            return {
                'tier': result[0],
                'bank': result[1],
                'type': result[2]
            }
        return None

def get_personalized_docs(user_json_path):
    """
    Get personalized benefit documents based on user profile.
    Filters by card tier and optionally by persona_tags and location_tags.
    """
    # 1. Load User Profile
    with open(user_json_path, 'r') as f:
        user = json.load(f)
    
    card_last_four = user.get('card_last_four')
    if not card_last_four:
        print("Error: card_last_four not found in user info")
        return []
    
    # 2. Get card information from card_registry
    card_info = get_card_info(card_last_four)
    if not card_info:
        print(f"Error: No card found for last 4 digits: {card_last_four}")
        return []
    
    tier = card_info['tier']
    bank = card_info['bank']
    persona = user.get('persona_tags')
    location = user.get('location_tags')
    
    print(f"Filtering benefits for: Bank={bank}, Tier={tier}, Persona={persona}, Location={location}")

    # 3. Build Query with Dynamic Filtering
    with sqlite3.connect(db_path) as conn:
        # Base query: Get benefits eligible for this card tier
        query = """
        SELECT DISTINCT
            bm.benefit_id,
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
        params = [tier]

        # Add persona filtering if available
        if persona:
            query += " AND (bm.persona_tags LIKE ? OR bm.category LIKE ?)"
            params.extend([f"%{persona}%", f"%{persona}%"])
        
        # Add location filtering if available
        if location:
            query += " AND bm.location_tags LIKE ?"
            params.append(f"%{location}%")
        
        df = pd.read_sql(query, conn, params=params)
    
    if df.empty:
        print("No benefits found matching the criteria. Fetching all eligible benefits for the tier.")
        # Fallback: Get all benefits for the tier without filters
        with sqlite3.connect(db_path) as conn:
            query = """
            SELECT DISTINCT
                bm.benefit_id,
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
            df = pd.read_sql(query, conn, params=[tier])

    # 4. Create rich context chunks for embedding
    def create_context(row):
        context = f"Bank: {bank} | Card Tier: {tier} | Card Type: {card_info['type']}\n"
        context += f"Benefit: {row['title']}\n"
        context += f"Category: {row['category']}\n"
        context += f"Description: {row['short_desc']}\n"
        
        if pd.notna(row['location_tags']):
            context += f"Locations: {row['location_tags']}\n"
        
        if pd.notna(row['persona_tags']):
            context += f"Perfect for: {row['persona_tags']}\n"
        
        if pd.notna(row['full_terms']):
            context += f"Terms & Conditions: {row['full_terms']}"
        
        return context.strip()
    
    df['combined'] = df.apply(create_context, axis=1)
    
    print(f"Successfully retrieved {len(df)} personalized benefits")
    return df['combined'].tolist()

def build_index(user_json_path):
    """
    Build FAISS index from personalized benefit documents.
    """
    docs = get_personalized_docs(user_json_path)
    
    if not docs:
        print("No eligible benefits found for this profile.")
        # Create empty index to prevent errors
        empty_embedding = model.encode(["No benefits available"])
        index = faiss.IndexFlatL2(empty_embedding.shape[1])
        index.add(empty_embedding)
        
        os.makedirs("rag", exist_ok=True)
        faiss.write_index(index, "rag/index.faiss")
        with open("rag/docs.pkl", "wb") as f:
            pickle.dump(["No benefits available for your card and preferences."], f)
        return

    # Embed documents
    print("Generating embeddings...")
    embeddings = model.encode(docs, show_progress_bar=True)
    
    # Create FAISS index
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    
    # Save index and documents
    os.makedirs("rag", exist_ok=True)
    faiss.write_index(index, "rag/index.faiss")
    with open("rag/docs.pkl", "wb") as f:
        pickle.dump(docs, f)
    
    print(f"[SUCCESS] Personalized FAISS index created with {len(docs)} benefit documents")
    print(f"[SUCCESS] Saved to: rag/index.faiss and rag/docs.pkl")

if __name__ == "__main__":
    # Run with user_info.json
    user_json_path = "rag/user_info.json"
    
    if not os.path.exists(user_json_path):
        print(f"Error: {user_json_path} not found!")
        print("Please ensure the Flask app has created the user_info.json file first.")
    else:
        build_index(user_json_path)