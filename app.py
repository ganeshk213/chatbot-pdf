import streamlit as st
import os
import hashlib
from dotenv import load_dotenv
from supabase import create_client, Client
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import google.generativeai as genai

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="AI PDF Analyzer", page_icon="📄", layout="wide")

# --- CUSTOM STYLING (CSS) ---
st.markdown("""
<style>
    /* ==========================================
       GLOBAL ANIMATIONS & THEME
       ========================================== */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes breatheGlow {
        0% { box-shadow: 0 0 10px rgba(0, 240, 255, 0.2); }
        50% { box-shadow: 0 0 25px rgba(0, 240, 255, 0.6); }
        100% { box-shadow: 0 0 10px rgba(0, 240, 255, 0.2); }
    }
    @keyframes slideInRight {
        from { opacity: 0; transform: translateX(30px); }
        to { opacity: 1; transform: translateX(0); }
    }
    
    /* Global App Background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        color: #E0E0E0;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #00F0FF !important;
        text-shadow: 0 0 8px rgba(0, 240, 255, 0.4);
        animation: fadeIn 0.8s ease-out;
    }
    
    /* ==========================================
       BUTTONS
       ========================================== */
    div[data-testid="stButton"] > button {
        background: linear-gradient(90deg, #00F0FF 0%, #10F5A5 100%);
        color: #0F0C29 !important;
        font-weight: 800;
        border-radius: 8px;
        border: none;
        padding: 0.6rem 1.2rem;
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
        animation: fadeIn 1s ease-out;
    }
    div[data-testid="stButton"] > button:hover {
        transform: scale(1.05) translateY(-2px);
        box-shadow: 0 8px 20px rgba(0, 240, 255, 0.5);
    }
    div[data-testid="stButton"] > button:active {
        transform: scale(0.98);
    }

    /* ==========================================
       INPUT FIELDS
       ========================================== */
    div[data-testid="stTextInput"] input {
        border-radius: 8px;
        border: 2px solid rgba(255, 255, 255, 0.1);
        background: rgba(15, 12, 41, 0.6) !important;
        color: #FFF !important;
        transition: all 0.3s ease;
        backdrop-filter: blur(5px);
    }
    div[data-testid="stTextInput"] input:focus {
        border-color: #00F0FF !important;
        box-shadow: 0 0 15px rgba(0, 240, 255, 0.4) !important;
        background: rgba(15, 12, 41, 0.9) !important;
    }
    
    /* Streamlit's chat input styling specifically */
    div[data-testid="stChatInput"] {
        background: rgba(255, 255, 255, 0.03) !important;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(0, 240, 255, 0.3) !important;
        border-radius: 12px;
        transition: all 0.3s ease;
    }
    div[data-testid="stChatInput"]:focus-within {
        border-color: #00F0FF !important;
        box-shadow: 0 0 20px rgba(0, 240, 255, 0.5) !important;
    }

    /* ==========================================
       GLASSMORPHISM CONTAINERS
       ========================================== */
    /* Form & Login Container */
    div[data-testid="stForm"] {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 2.5rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.5);
        animation: fadeIn 0.8s ease-out;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(15, 12, 41, 0.85);
        border-right: 1px solid rgba(0, 240, 255, 0.1);
        backdrop-filter: blur(15px);
    }

    /* File Uploader Border Glow */
    div[data-testid="stFileUploader"] {
        transition: all 0.3s ease;
        animation: fadeIn 1s ease-out;
    }
    div[data-testid="stFileUploader"]:hover {
        transform: translateY(-2px);
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background: rgba(0, 240, 255, 0.05);
        backdrop-filter: blur(8px);
        padding: 1.5em;
        border-radius: 12px;
        border: 1px solid rgba(0, 240, 255, 0.2);
        animation: breatheGlow 4s infinite alternate;
    }

    /* ==========================================
       CHAT UI
       ========================================== */
    .stChatMessage {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 12px !important;
        padding: 1.2rem !important;
        margin-bottom: 15px !important;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2) !important;
        animation: slideInRight 0.5s cubic-bezier(0.25, 0.8, 0.25, 1);
        transition: all 0.3s ease;
    }
    .stChatMessage:hover {
        transform: translateY(-2px);
        border-color: rgba(0, 240, 255, 0.2) !important;
        box-shadow: 0 6px 20px rgba(0, 240, 255, 0.15) !important;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD ENV & SUPABASE ---
load_dotenv()
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    st.error("Supabase URL or Key is missing. Please check your .env file.")
    st.stop()

if not GOOGLE_API_KEY:
    st.error("Google API Key is missing. Please check your .env file.")
    st.stop()

# Initialize Supabase and Google Gen AI clients
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
genai.configure(api_key=GOOGLE_API_KEY)

# --- UTILITY AUTH FUNCTIONS ---
def make_hashes(password):
    return hashlib.sha256(str.encode(password)).hexdigest()

def check_hashes(password, hashed_text):
    if make_hashes(password) == hashed_text:
        return True
    return False

def add_user(username, password):
    hashed_pw = make_hashes(password)
    try:
        response = supabase.table("users").insert({
            "username": username,
            "password_hash": hashed_pw
        }).execute()
        if response.data:
            return "SUCCESS"
        return "FAIL"
    except Exception as e:
        error_str = str(e)
        if "getaddrinfo" in error_str or "ConnectError" in error_str or "Failed to establish" in error_str:
            return "CONNECTION_ERROR"
        elif "23505" in error_str:
            return "EXISTS"
        elif "PGRST205" in error_str:
            return "TABLENOTFOUND"
        st.session_state['last_db_error'] = error_str
        return "ERROR"

def get_user(username):
    try:
        response = supabase.table("users").select("*").eq("username", username).execute()
        return response.data
    except Exception as e:
        st.error(f"Database error: {str(e)}")
        if "PGRST205" in str(e):
            st.warning("⚠️ Table 'users' not found. Please run schema.sql in your Supabase SQL Editor.")
        return []

# --- CHAT HISTORY FUNCTIONS ---
def save_chat(username, query, response_text):
    try:
        supabase.table("chat_history").insert({
            "username": username,
            "user_query": query,
            "ai_response": response_text
        }).execute()
    except Exception as e:
        st.error(f"Failed to save chat history: {e}")

def load_chat_history(username):
    try:
        response = supabase.table("chat_history").select("*").eq("username", username).order("created_at", desc=False).execute()
        return response.data
    except Exception as e:
        st.error(f"Failed to load chat history: {e}")
        return []

# --- PDF PROCESSING ---
@st.cache_resource(show_spinner=False)
def process_pdf(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    
    # We use HuggingFace embeddings as per your original architecture
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, len(chunks)

# --- THE MAIN CHAT APPLICATION ---
def chat_application():
    st.sidebar.title(f"👋 Welcome, {st.session_state['username']}!")

    if st.sidebar.button("Logout", key="logout_button"):
        st.session_state['logged_in'] = False
        st.session_state.pop('username', None)
        st.session_state.pop('messages', None)
        st.rerun()

    st.title("📄 AI PDF Analyzer")
    st.markdown("Your document assistant is ready. Upload a PDF and ask questions about its content below.")

    uploaded_file = st.sidebar.file_uploader("Upload your PDF", type="pdf", key="pdf_uploader")
    
    # Initialize session state messages if not present
    if "messages" not in st.session_state:
        # Load history from Supabase for this logged in user
        hist = load_chat_history(st.session_state['username'])
        st.session_state.messages = []
        for h in hist:
            st.session_state.messages.append({"role": "user", "content": h['user_query']})
            st.session_state.messages.append({"role": "assistant", "content": h['ai_response']})

    if uploaded_file:
        file_path = f"temp_{uploaded_file.name}"
        # Save uploaded file temporarily for processing
        if not os.path.exists(file_path):
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

        with st.spinner("Analyzing your PDF... please wait."):
            vectorstore, chunk_count = process_pdf(file_path)

        st.sidebar.success("✅ Analysis Complete")
        st.sidebar.metric(label="📚 PDF Chunks Ready", value=chunk_count)
        
        # Display chat messages (history + current session)
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        
        user_query = st.chat_input("Ask a question about your PDF...")
        if user_query:
            # 1. Update UI with the user message immediately
            st.session_state.messages.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            # 2. Retrieve docs and generate answer using Gemini
            with st.spinner("Searching document context..."):
                retriever = vectorstore.as_retriever()
                docs = retriever.get_relevant_documents(user_query)
                context = "\n\n".join([d.page_content for d in docs[:3]])
                
                # Constructing the strict context prompt
                prompt = f"""
You are a helpful assistant. Answer the user's question based ONLY on the following context provided from a PDF document.
Explain it briefly but in more than 200 words using your knowledge and the pdf data.
If the answer is not in the context, clearly say 'I cannot find the answer in the provided document.'

CONTEXT:
{context}

QUESTION:
{user_query}
"""
                
                model = genai.GenerativeModel('gemini-1.5-flash-latest')
                response = model.generate_content(prompt)
                answer = response.text

            # 3. Show AI message in UI
            st.session_state.messages.append({"role": "assistant", "content": answer})
            with st.chat_message("assistant"):
                st.markdown(answer)

            # 4. Save this specific interaction to Supabase chat_history table
            save_chat(st.session_state['username'], user_query, answer)
    else:
        st.info("👈 Please upload a PDF from the sidebar to begin analyzing.")
        
        # We can still show chat history without an active PDF uploaded
        if st.session_state.messages:
            st.subheader("Your Chat History")
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

# --- MAIN APP ROUTING / LOGIN PAGE ---
def login_page():
    st.markdown("<h1 style='text-align: center; color: #10F5A5;'>🧠 AI PDF Analyzer</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; margin-bottom: 2rem;'>Log in or sign up to access your AI document assistant.</p>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        tabs = st.tabs(["Login", "Sign Up"])
        
        with tabs[0]:
            with st.form("login_form"):
                st.subheader("Login to Your Account")
                username = st.text_input("Username")
                password = st.text_input("Password", type='password')
                submitted = st.form_submit_button("Login", use_container_width=True)
                
                if submitted:
                    user_data = get_user(username)
                    if user_data and check_hashes(password, user_data[0]['password_hash']):
                        st.session_state['logged_in'] = True
                        st.session_state['username'] = username
                        st.rerun()
                    else:
                        st.error("Incorrect username or password.")
        
        with tabs[1]:
            with st.form("signup_form"):
                st.subheader("Create a New Account")
                new_username = st.text_input("Choose a Username")
                new_password = st.text_input("Choose a Password", type='password')
                confirm_password = st.text_input("Confirm Password", type='password')
                submitted = st.form_submit_button("Sign Up", use_container_width=True)
                
                if submitted:
                    if new_password == confirm_password:
                        status = add_user(new_username, new_password)
                        if status == "SUCCESS":
                            st.success("Account created successfully! Please go to the Login tab.")
                        elif status == "CONNECTION_ERROR":
                            st.error("Network Error: Could not connect to Supabase. Make sure your URL is correct inside .env and the project is active.")
                        elif status == "EXISTS":
                            st.error("Username already exists. Please choose another one.")
                        elif status == "TABLENOTFOUND":
                            st.error("Database Error: Table 'users' not found. Please run the schema.sql in Supabase.")
                        elif status == "ERROR":
                            st.error(f"Sign up failed: {st.session_state.get('last_db_error', 'Unknown Error')}")
                        else:
                            st.error("An unknown error occurred while signing up.")
                    else:
                        st.warning("Passwords do not match.")

def main():
    if 'logged_in' not in st.session_state:
        st.session_state['logged_in'] = False
        
    if st.session_state['logged_in']:
        chat_application()
    else:
        login_page()

if __name__ == '__main__':
    main()
#yiuyuiy