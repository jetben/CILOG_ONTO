import pandas as pd
import numpy as np
from owlready2 import World
from collections import defaultdict
from datetime import datetime
import torch
from torch_geometric.data import HeteroData
from sklearn.preprocessing import StandardScaler

# -------------------------------------------------------
# CONFIG
# -------------------------------------------------------
OWL_PATH = "output/cilog-ontology-populated.owl"
CSV_PATH = "output/dataset_supervised.csv"
OUT_PATH = "output/hetero_repo_month_feat.pt"

LABEL_COL = "y_degrade"

# -------------------------------------------------------
# Helper
# -------------------------------------------------------
def parse_month_key(ts: str) -> str:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return dt.strftime("%Y-%m-01")

# -------------------------------------------------------
# Load CSV (features + labels)
# -------------------------------------------------------
df = pd.read_csv(CSV_PATH)
df["month"] = pd.to_datetime(df["month"], errors="coerce")

exclude = {
    "repository_name",
    "month",
    "month_next",
    "p_fail_EB_next",
    "q_thr",
    "runs_next",
    LABEL_COL
}

feature_cols = [
    c for c in df.columns
    if c not in exclude and df[c].dtype != "object"
]

feat_lookup = {}
label_lookup = {}

for _, row in df.iterrows():
    if pd.isna(row["month"]):
        continue
    repo = row["repository_name"]
    mkey = row["month"].strftime("%Y-%m-01")
    key = (repo, mkey)
    feat_lookup[key] = row[feature_cols].astype(float).values
    label_lookup[key] = int(row[LABEL_COL])

print("CSV rows:", len(df))
print("Feature columns:", len(feature_cols))
print("Label keys:", len(label_lookup))

# -------------------------------------------------------
# Load OWL
# -------------------------------------------------------
print("Loading OWL:", OWL_PATH)
world = World()
onto = world.get_ontology(OWL_PATH).load()
print("OWL loaded.")

# -------------------------------------------------------
# Extract structure from KG
# -------------------------------------------------------
repo_month_runs = defaultdict(list)
repo_set = set()
run_nodes = []

skipped_no_repo = 0
skipped_no_time = 0
total_runs = 0

for run in onto.WorkflowRun.instances():

    total_runs += 1

    if not run.hasRepository:
        skipped_no_repo += 1
        continue

    if not run.hasRunStartedAt:
        skipped_no_time += 1
        continue

    repo = run.hasRepository[0]

    # ✅ USE EXACT REPO NAME FROM LITERAL
    if hasattr(repo, "hasRepoFullName") and repo.hasRepoFullName:
        repo_name = repo.hasRepoFullName[0]
    else:
        # fallback if literal missing
        repo_name = repo.name.replace("_", "/")

    ts = run.hasRunStartedAt[0]
    month_key = parse_month_key(ts)

    repo_month_runs[(repo_name, month_key)].append(run.name)
    repo_set.add(repo_name)
    run_nodes.append(run.name)

print("\nCollected from KG:")
print("  WorkflowRuns scanned:", total_runs)
print("  Skipped (no repo):   ", skipped_no_repo)
print("  Skipped (no time):   ", skipped_no_time)
print("  Unique repos:        ", len(repo_set))
print("  RepoMonth nodes:     ", len(repo_month_runs))
print("  WorkflowRun nodes:   ", len(set(run_nodes)))

# -------------------------------------------------------
# Build index maps
# -------------------------------------------------------
repo_list = sorted(repo_set)
repo_index = {r: i for i, r in enumerate(repo_list)}

run_list = list(dict.fromkeys(run_nodes))
run_index = {r: i for i, r in enumerate(run_list)}

repo_month_list = list(repo_month_runs.keys())
repo_month_index = {rm: i for i, rm in enumerate(repo_month_list)}

# -------------------------------------------------------
# Build HeteroData
# -------------------------------------------------------
data = HeteroData()

data["repository"].num_nodes = len(repo_index)
data["workflow_run"].num_nodes = len(run_index)
data["repo_month"].num_nodes = len(repo_month_index)

# Save keys (for debugging / visualization later)
data["repository"].keys = repo_list
data["workflow_run"].keys = run_list
data["repo_month"].keys = repo_month_list

# -------------------------------------------------------
# Edges
# -------------------------------------------------------
rm_to_run_src = []
rm_to_run_dst = []

for (repo_name, month_key), runs in repo_month_runs.items():
    rm_id = repo_month_index[(repo_name, month_key)]
    for run_name in runs:
        rm_to_run_src.append(rm_id)
        rm_to_run_dst.append(run_index[run_name])

data["repo_month", "hasRun", "workflow_run"].edge_index = torch.tensor(
    [rm_to_run_src, rm_to_run_dst],
    dtype=torch.long
)

rm_to_repo_src = []
rm_to_repo_dst = []

for (repo_name, month_key), rm_id in repo_month_index.items():
    rm_to_repo_src.append(rm_id)
    rm_to_repo_dst.append(repo_index[repo_name])

data["repo_month", "belongsTo", "repository"].edge_index = torch.tensor(
    [rm_to_repo_src, rm_to_repo_dst],
    dtype=torch.long
)

print("\nEdges built:")
print("  repo_month->workflow_run:",
      data["repo_month", "hasRun", "workflow_run"].edge_index.size(1))
print("  repo_month->repository:",
      data["repo_month", "belongsTo", "repository"].edge_index.size(1))

# -------------------------------------------------------
# Align features + labels
# -------------------------------------------------------
X = np.zeros((len(repo_month_index), len(feature_cols)), dtype=np.float32)
y = np.full((len(repo_month_index),), -1, dtype=np.int64)

missing_feat = 0
missing_label = 0

for (repo_name, month_key), idx in repo_month_index.items():

    key = (repo_name, month_key)

    if key in feat_lookup:
        X[idx] = feat_lookup[key]
    else:
        missing_feat += 1

    if key in label_lookup:
        y[idx] = label_lookup[key]
    else:
        missing_label += 1

print("\nAlignment with CSV:")
print("  Missing features:", missing_feat)
print("  Missing labels:  ", missing_label)
print("  Labeled repo_month:", int((y != -1).sum()))

# -------------------------------------------------------
# Scale features (using labeled nodes only)
# -------------------------------------------------------
mask_labeled = (y != -1)
scaler = StandardScaler()

X_scaled = X.copy()

if mask_labeled.any():
    X_scaled[mask_labeled] = scaler.fit_transform(X[mask_labeled])
    X_scaled[~mask_labeled] = scaler.transform(X[~mask_labeled])

data["repo_month"].x = torch.tensor(X_scaled, dtype=torch.float32)
data["repo_month"].y = torch.tensor(y, dtype=torch.long)

# -------------------------------------------------------
# Temporal split (quantile by labeled months)
# -------------------------------------------------------
rm_months = sorted({m for (_, m), idx in repo_month_index.items() if y[idx] != -1})

if len(rm_months) < 3:
    raise RuntimeError("Not enough labeled months for split.")

n = len(rm_months)
train_end = int(0.6 * n)
val_end = int(0.8 * n)

train_months = set(rm_months[:train_end])
val_months = set(rm_months[train_end:val_end])
test_months = set(rm_months[val_end:])

train_mask = torch.zeros(len(repo_month_index), dtype=torch.bool)
val_mask = torch.zeros(len(repo_month_index), dtype=torch.bool)
test_mask = torch.zeros(len(repo_month_index), dtype=torch.bool)

for i, (repo_name, m) in enumerate(repo_month_list):
    if y[i] == -1:
        continue
    if m in train_months:
        train_mask[i] = True
    elif m in val_months:
        val_mask[i] = True
    elif m in test_months:
        test_mask[i] = True

data["repo_month"].train_mask = train_mask
data["repo_month"].val_mask = val_mask
data["repo_month"].test_mask = test_mask

print("\nSplit sizes (labeled only):")
print("  train:", int(train_mask.sum()))
print("  val:  ", int(val_mask.sum()))
print("  test: ", int(test_mask.sum()))

# -------------------------------------------------------
# Save
# -------------------------------------------------------
torch.save(data, OUT_PATH)
print("\nSaved →", OUT_PATH)