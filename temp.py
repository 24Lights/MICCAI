import kagglehub

# Download latest version
path = kagglehub.dataset_download("/bcic")

print("Path to dataset files:", path)