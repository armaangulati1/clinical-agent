from agent import run_agent

def test_terminates_and_looks_up_the_right_drugs():     # trajectory eval
    out = run_agent("Patient takes warfarin and metoprolol.")
    assert "max steps" not in out["answer"].lower()      # it finished
    drugs = {d for _, d in out["tools_called"]}
    assert {"warfarin", "metoprolol"} <= drugs           # looked up both

def test_flags_a_known_interaction():                    # outcome eval (tolerant)
    out = run_agent("Patient on warfarin and amiodarone.")
    a = out["answer"].lower()
    assert "warfarin" in a and any(w in a for w in ["interact", "bleed", "inr", "caution"])