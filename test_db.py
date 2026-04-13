import os
from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv()
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

print(f"Connecting to: {SUPABASE_URL}")
try:
    supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
    response = supabase.table("users").select("*").limit(1).execute()
    print("Connection successful!")
    print(response.data)
except Exception as e:
    print(f"Connection failed!")
    print(f"Type: {type(e)}")
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
