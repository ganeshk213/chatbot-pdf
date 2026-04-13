import os
import hashlib
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
from supabase import create_client, Client

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from groq import Groq as GroqClient

# Prevent HuggingFace Tokenizers from causing Segmentation Faults in Flask
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Load environment variables
load_dotenv()
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("Missing Supabase environment variables.")

if not GROQ_API_KEY:
    # Optional warning if GROQ is still needed for whisper
    pass

if not GOOGLE_API_KEY:
    raise ValueError("Missing GOOGLE_API_KEY. Please ensure it is set in your .env file.")

# Initialize global clients
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
groq_client = GroqClient(api_key=GROQ_API_KEY)

app = Flask(__name__, static_folder="static")
CORS(app)

# In-memory storage for vectorstores per user
user_vectorstores = {}

def make_hashes(password):
    return hashlib.sha256(str.encode(password)).hexdigest()

# --- SERVE FRONTEND ---
@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/<path:path>", methods=["GET", "HEAD"])
def serve_static(path):
    # Only serve actual static files — never intercept API routes
    if path.startswith("api/"):
        from flask import abort
        abort(404)
    return send_from_directory("static", path)

# --- AUTH ROUTES ---
@app.route("/api/signup", methods=["POST"])
def signup():
    data = request.json
    username = data.get("username")
    password = data.get("password")
    if not username or not password:
        return jsonify({"success": False, "message": "Missing fields"}), 400
    
    hashed_pw = make_hashes(password)
    try:
        response = supabase.table("users").insert({
            "username": username,
            "password_hash": hashed_pw
        }).execute()
        if response.data:
            return jsonify({"success": True})
        return jsonify({"success": False, "message": "Add user failed"}), 400
    except Exception as e:
        error_str = str(e)
        if "getaddrinfo" in error_str or "ConnectError" in error_str or "Failed to establish" in error_str:
            return jsonify({"success": False, "message": "Network error connecting to DB"}), 500
        elif "23505" in error_str: # Postgres duplicate key error code
            return jsonify({"success": False, "message": "Username already exists"}), 400
        elif "PGRST205" in error_str:
            return jsonify({"success": False, "message": "Database Error: The 'users' table was not found. Have you run schema.sql in Supabase?"}), 500
        return jsonify({"success": False, "message": f"Sign up error: {error_str}"}), 500

@app.route("/api/login", methods=["POST"])
def login():
    data = request.json
    username = data.get("username")
    password = data.get("password")
    try:
        response = supabase.table("users").select("*").eq("username", username).execute()
        user_data = response.data
        if user_data and make_hashes(password) == user_data[0]['password_hash']:
            return jsonify({"success": True, "username": username})
        return jsonify({"success": False, "message": "Incorrect username or password"}), 401
    except Exception as e:
        return jsonify({"success": False, "message": f"Database error: {str(e)}"}), 500

# --- TRANSCRIPTION ROUTE ---
@app.route("/api/transcribe", methods=["POST"])
def transcribe():
    try:
        audio_file = request.files.get("audio")
        if not audio_file:
            return jsonify({"success": False, "message": "No audio file received"}), 400

        import uuid
        tmp_path = f"temp_audio_{uuid.uuid4().hex}.webm"
        audio_file.save(tmp_path)

        transcript_text = ""
        with open(tmp_path, "rb") as f:
            result = groq_client.audio.transcriptions.create(
                file=("recording.webm", f, "audio/webm"),
                model="whisper-large-v3-turbo",
                language="en",
                response_format="text"
            )
            # When response_format="text", Groq returns a plain string
            transcript_text = result if isinstance(result, str) else result.text

        if os.path.exists(tmp_path):
            os.remove(tmp_path)

        if not transcript_text or not transcript_text.strip():
            return jsonify({"success": False, "message": "No speech detected. Please speak clearly and try again."}), 200

        return jsonify({"success": True, "text": transcript_text.strip()})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "message": str(e)}), 500

# --- SESSION ROUTES ---
@app.route("/api/sessions", methods=["GET"])
def get_sessions():
    username = request.args.get("username")
    try:
        response = supabase.table("chat_sessions").select("*").eq("username", username).order("created_at", desc=True).execute()
        return jsonify({"success": True, "sessions": response.data})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/sessions", methods=["POST"])
def create_session():
    data = request.json
    username = data.get("username")
    title = data.get("title", "New Chat")
    
    try:
        response = supabase.table("chat_sessions").insert({
            "username": username,
            "title": title
        }).execute()
        
        if response.data:
            return jsonify({"success": True, "session": response.data[0]})
        return jsonify({"success": False}), 400
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/sessions/<session_id>", methods=["DELETE"])
def delete_session(session_id):
    try:
        # ON DELETE CASCADE handles the chat_history deletion automatically
        supabase.table("chat_sessions").delete().eq("id", session_id).execute()
        # Also clean up any in-memory vectorstore for this session
        if session_id in user_vectorstores:
            del user_vectorstores[session_id]
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

# --- APP ROUTES ---
@app.route("/api/history", methods=["GET"])
def history():
    username = request.args.get("username")
    session_id = request.args.get("session_id")
    
    if not session_id:
        return jsonify({"success": False, "message": "No session ID"}), 400
        
    try:
        response = supabase.table("chat_history").select("*").eq("username", username).eq("session_id", session_id).order("created_at", desc=False).execute()
        return jsonify({"success": True, "history": response.data})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/upload", methods=["POST"])
def upload():
    try:
        username = request.form.get("username")
        session_id = request.form.get("session_id")
        file = request.files.get("file")
        
        if not file or not username or not session_id:
            return jsonify({"success": False, "message": "Missing file, username, or session_id"}), 400
        
        # Make the filename secure
        from werkzeug.utils import secure_filename
        safe_filename = secure_filename(file.filename)
        file_path = f"temp_{session_id}_{safe_filename}"
        
        # Save to current directory
        file.save(file_path)
        
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)
        
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(chunks, embeddings)
        
        # Store vectorstore by session_id so multiple sessions can have different PDFs active
        user_vectorstores[session_id] = vectorstore
        
        # Automatically update the session title to the PDF name if it's new
        try:
            supabase.table("chat_sessions").update({"title": safe_filename}).eq("id", session_id).execute()
        except Exception:
            pass # Ignore if this fails
            
        # Clean up temp file
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except:
                pass
                
        return jsonify({"success": True, "chunk_count": len(chunks), "title": safe_filename})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/chat", methods=["POST"])
def chat():
    try:
        data = request.json
        username = data.get("username")
        session_id = data.get("session_id")
        query = data.get("query")
        
        if session_id not in user_vectorstores:
            return jsonify({"success": False, "message": "Please upload a PDF to this chat session first."}), 400
            
        vectorstore = user_vectorstores[session_id]
        retriever = vectorstore.as_retriever()
        docs = retriever.invoke(query)
        context = "\n\n".join([d.page_content for d in docs[:3]])
        
        prompt = f"""You are a helpful assistant. Answer the user's question based ONLY on the following context provided from a PDF document.
Explain it briefly but in more than 200 words using your knowledge and the pdf data.
If the answer is not in the context, clearly say 'I cannot find the answer in the provided document.'

CONTEXT:
{context}

QUESTION:
{query}
"""
        # Using Google Gemini instead of Groq
        model = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.7, google_api_key=GOOGLE_API_KEY)
        response = model.invoke(prompt)
        answer = response.content
        
        supabase.table("chat_history").insert({
            "username": username,
            "session_id": session_id,
            "user_query": query,
            "ai_response": answer
        }).execute()
        
        return jsonify({"success": True, "answer": answer})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "message": str(e)}), 500

if __name__ == "__main__":
    if not os.path.exists("static"):
        os.makedirs("static")
    # threaded=True is required so the Groq Whisper API call doesn't block
    # other requests. TOKENIZERS_PARALLELISM=false prevents HuggingFace deadlocks.
    app.run(debug=True, use_reloader=False, threaded=True, port=5000)
