
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image
import hashlib

folder = Path("datasets/alphabet/Dataset/Validation/Z")

file_hashes = defaultdict(list)
visual_hashes = defaultdict(list)

files = sorted(folder.glob("*"))

for file in files:
    try:
        # Check exact file duplicates
        raw_hash = hashlib.sha256(file.read_bytes()).hexdigest()
        file_hashes[raw_hash].append(file.name)

        # Check visually identical images, even if file encoding differs
        image = Image.open(file).convert("L").resize((96, 96))
        visual_hash = hashlib.sha256(image.tobytes()).hexdigest()
        visual_hashes[visual_hash].append(file.name)

    except Exception as error:
        print("Could not read:", file.name, error)

exact_groups = [v for v in file_hashes.values() if len(v) > 1]
visual_groups = [v for v in visual_hashes.values() if len(v) > 1]

print("\n========== Z DATASET DUPLICATE CHECK ==========")
print("Total files:", len(files))
print("Unique exact files:", len(file_hashes))
print("Exact duplicate groups:", len(exact_groups))
print("Unique resized images:", len(visual_hashes))
print("Visually identical groups:", len(visual_groups))

print("\n========== EXAMPLE DUPLICATE GROUPS ==========")

for group in visual_groups[:10]:
    print(group[:10], "..." if len(group) > 10 else "")

print("\n========== CHECK COMPLETE ==========")
