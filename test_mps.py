import torch

print("PyTorch:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using:", device)

x = torch.randn(1026, 16, 5, device=device)
print("GPU computation:", (x * x).mean().item())
