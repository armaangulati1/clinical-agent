import json, requests
from dotenv import load_dotenv
from langfuse.openai import OpenAI      # was: from openai import OpenAI
from langfuse import observe            # if it errors: from langfuse.decorators import observe
load_dotenv()
client = OpenAI()
MODEL = "gpt-4o-mini"

def _fda_section(drug, section):
    r = requests.get("https://api.fda.gov/drug/label.json",
        params={"search": f'openfda.generic_name:"{drug}"', "limit": 1}, timeout=30)
    results = r.json().get("results") if r.status_code == 200 else None
    if not results:
        return {"drug": drug, "section": section, "text": "No FDA label found."}
    raw = results[0].get(section)
    text = " ".join(raw) if isinstance(raw, list) else (raw or "Not listed.")
    return {"drug": drug, "section": section, "text": text[:1500]}

def get_warnings(drug):     return _fda_section(drug, "warnings")
def get_interactions(drug): return _fda_section(drug, "drug_interactions")
def get_indications(drug):  return _fda_section(drug, "indications_and_usage")

TOOL_FUNCS = {"get_warnings": get_warnings,
              "get_interactions": get_interactions,
              "get_indications": get_indications}

def _schema(name, desc):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object",
            "properties": {"drug": {"type": "string", "description": "generic drug name"}},
            "required": ["drug"]}}}

TOOLS = [
    _schema("get_warnings", "Get the FDA label WARNINGS section for a drug."),
    _schema("get_interactions", "Get the FDA label DRUG INTERACTIONS section for a drug."),
    _schema("get_indications", "Get what a drug is FDA-approved to treat."),
]

SYSTEM = ("You are a clinical drug-safety assistant. Read the note, identify the medications, "
          "and use the tools to look up real FDA info for each. Base every claim ONLY on tool "
          "results, name the drug for each fact, and end with a clear, organized summary of key "
          "warnings and interactions.")

@observe()
def run_agent(task, max_steps=8, trace=False):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": task}]
    called = []
    for _ in range(max_steps):
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
        msg = resp.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            return {"answer": msg.content, "tools_called": called}
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            result = TOOL_FUNCS[tc.function.name](**args)
            called.append((tc.function.name, args.get("drug", "").lower()))
            if trace: print(f"  ↳ {tc.function.name}({args})")
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(result)})
    return {"answer": "Stopped: reached max steps.", "tools_called": called}

if __name__ == "__main__":
    note = ("Patient is a 70-year-old on warfarin for atrial fibrillation, metoprolol for "
            "hypertension, and recently started metformin.")
    out = run_agent(note, trace=True)
    print("\n" + out["answer"], "\n\nTools used:", out["tools_called"])