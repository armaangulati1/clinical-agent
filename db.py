import os, json, psycopg
from dotenv import load_dotenv
load_dotenv()
DB_URL = os.environ["DATABASE_URL"]

def init_db():
    with psycopg.connect(DB_URL) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS agent_runs (
            id SERIAL PRIMARY KEY, task TEXT, answer TEXT,
            tools_called JSONB, created_at TIMESTAMP DEFAULT now());""")
    print("Agent DB ready.")

def save_run(task, answer, tools_called):
    with psycopg.connect(DB_URL) as conn:
        conn.execute("INSERT INTO agent_runs (task, answer, tools_called) VALUES (%s,%s,%s)",
                     (task, answer, json.dumps(tools_called)))
