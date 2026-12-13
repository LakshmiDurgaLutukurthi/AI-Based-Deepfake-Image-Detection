import os
import shutil

REAL_SOURCE = "dataset/all/real"
FAKE_SOURCE = "dataset/all/fake"

folders = [
    "dataset/train/real",
    "dataset/train/fake",
    "dataset/test/real",
    "dataset/test/fake"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        if os.path.isfile(path):
            os.remove(path)

real_images = [
    f for f in os.listdir(REAL_SOURCE)
    if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
]

fake_images = [
    f for f in os.listdir(FAKE_SOURCE)
    if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
]

real_images = real_images[:750]
fake_images = fake_images[:750]

real_train = real_images[:600]
real_test = real_images[600:750]

fake_train = fake_images[:600]
fake_test = fake_images[600:750]

for file in real_train:
    shutil.copy2(
        os.path.join(REAL_SOURCE, file),
        "dataset/train/real"
    )

for file in real_test:
    shutil.copy2(
        os.path.join(REAL_SOURCE, file),
        "dataset/test/real"
    )

for file in fake_train:
    shutil.copy2(
        os.path.join(FAKE_SOURCE, file),
        "dataset/train/fake"
    )

for file in fake_test:
    shutil.copy2(
        os.path.join(FAKE_SOURCE, file),
        "dataset/test/fake"
    )

print("Dataset split completed!")
print("Train Real:", len(real_train))
print("Train Fake:", len(fake_train))
print("Test Real:", len(real_test))
print("Test Fake:", len(fake_test))