
import re
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

DATA_DIR = Path("dataset/Ignition_points")
OUTPUT = Path("dataset/grouped_split_manifest.csv")

files = sorted(DATA_DIR.glob("*__Ignition.tif"))

rows = []

for path in files:
    match = re.match(r"^(branch_\d+)_point_\d+__Ignition\.tif$", path.name)

    if not match:
        raise ValueError(f"Unexpected filename: {path.name}")

    rows.append({
        "scenario": path.name.replace("__Ignition.tif", ""),
        "branch": match.group(1)
    })

df = pd.DataFrame(rows)

# First split: 70% train, 30% temporary
split1 = GroupShuffleSplit(
    n_splits=1,
    train_size=0.70,
    random_state=42
)

train_idx, temp_idx = next(
    split1.split(df, groups=df["branch"])
)

train = df.iloc[train_idx].copy()
temp = df.iloc[temp_idx].copy()

# Second split: divide remaining branches equally
split2 = GroupShuffleSplit(
    n_splits=1,
    train_size=0.50,
    random_state=42
)

val_idx, test_idx = next(
    split2.split(temp, groups=temp["branch"])
)

val = temp.iloc[val_idx].copy()
test = temp.iloc[test_idx].copy()

train["split"] = "train"
val["split"] = "validation"
test["split"] = "test"

manifest = pd.concat([train, val, test]).sort_values("scenario")

# Verify no branch occurs in multiple splits
branch_sets = {
    name: set(part["branch"])
    for name, part in [
        ("train", train),
        ("validation", val),
        ("test", test)
    ]
}

assert not branch_sets["train"] & branch_sets["validation"]
assert not branch_sets["train"] & branch_sets["test"]
assert not branch_sets["validation"] & branch_sets["test"]

manifest.to_csv(OUTPUT, index=False)

print("\nGROUPED SPLIT SUMMARY")
print("Total scenarios:", len(manifest))
print("Total branches:", manifest["branch"].nunique())

for name, part in [
    ("TRAIN", train),
    ("VALIDATION", val),
    ("TEST", test)
]:
    print(f"\n{name}:")
    print("Scenarios:", len(part))
    print("Branches:", sorted(part["branch"].unique()))

print("\nNo branch leakage detected.")
print("Saved:", OUTPUT)
