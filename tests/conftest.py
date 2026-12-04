# Use a non-interactive matplotlib backend so tests run headless (e.g. in CI).
import matplotlib

matplotlib.use("Agg")
