"""The submission contract's fixed shapes (from the repository's evaluate.py)."""
BATCH, HIST, SKIP, HORIZON, SIZE, ACTION_DIM = 64, 3, 5, 5, 64, 2
SPAN_BACK, SPAN_FWD = (HIST - 1) * SKIP, HORIZON * SKIP  # frames before t and actions after t in one window
OPSET = 17
