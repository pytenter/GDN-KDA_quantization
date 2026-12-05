"""One immutable history budget per CUDA Graph engine."""
import os

BUDGET = int(os.environ["DRAFT_HISTORY_BUDGET"])
assert BUDGET in (1024, 2048, 4096, 8192)
RECENT = BUDGET // 2
REMOTE = BUDGET - RECENT
