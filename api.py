from fastapi import FastAPI
from pydantic import BaseModel
from agent import run_agent
from db import save_run

app = FastAPI(title="Clinical Drug-Safety Agent")

class RunRequest(BaseModel):
    task: str

@app.get("/health")
def health(): return {"status": "ok"}

@app.post("/run")
def run(req: RunRequest):
    out = run_agent(req.task)
    save_run(req.task, out["answer"], out["tools_called"])
    return out
