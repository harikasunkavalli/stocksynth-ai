"""Feature layout shared by the PyTorch VAE and its NumPy copy (no torch import here)."""
CONT = ["units", "avg_price", "orders", "customers", "est_inventory_units"]
N_CONT = len(CONT)
N_TARGET = N_CONT + 2  # + returned amount + has_return flag
