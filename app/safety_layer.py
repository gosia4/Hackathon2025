def enforce_safety(action, budget=10):
    tests = int(action.get("tests",1))
    if tests<1:
        tests = 1
    if tests>5:
        tests = 5
    if tests>budget:
        tests = budget
    action["tests"]=tests
    action["safety_notes"]="ok"
    return action
