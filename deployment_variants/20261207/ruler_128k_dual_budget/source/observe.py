"""Read a compact health snapshot without opening any prompt or model outputs."""
from common import BUDGETS, MODELS, POLICIES, ROOT, load

for model in MODELS:
    control = ROOT / "controls" / model
    owner_file = control / "owner.current"
    current = control / "current.json"
    owner = owner_file.read_text().strip() if owner_file.exists() else None
    counts = {
        f"{policy}{budget}": len(tuple((ROOT / "cases" / model / str(budget) / policy).glob("*/result.json")))
        for budget in BUDGETS for policy in POLICIES
    }
    route = load(current) if current.exists() else {}
    print(model, sum(counts.values()), "/ 800", counts, "owner", owner, "route", route)
