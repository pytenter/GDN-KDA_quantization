import os

BUDGET = int(os.environ["DRAFT_KV_BUDGET"])
POLICY = os.environ["DRAFT_KV_POLICY"]
assert BUDGET in (1024, 2048, 4096, 8192) and POLICY in ("C", "D", "F")
RECENT = BUDGET // 2
REMOTE = BUDGET - RECENT
DYNAMIC = POLICY != "C"
STRIDE = BUDGET + 4
