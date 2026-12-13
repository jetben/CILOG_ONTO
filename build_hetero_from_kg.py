# build_hetero_from_kg.py
# -------------------------------------------------------
# Build PyTorch Geometric HeteroData from OWL KG (CILOG-KG) + labels from dataset_supervised.csv
# Uses a *subset OWL* to avoid RDF/XML corruption/truncation issues in the full file.
# Target node type: repo_month (repository_name, month)
# -------------------------------------------------------

import pandas as pd
from owlready2 import World
from collections import defaultdict
from datetime import datetime
import torch
from torch_geometric.data import HeteroData

# -------------------------------------------------------
# CONFIG
# -------------------------------------------------------
OWL_PATH = "output/cilog-ontology-populated_subset.owl"  # <-- IMPORTANT: subset OWL
CSV_PATH = "output/dataset_supervised.csv"
OUT_PATH = "output/hetero_repo_month.pt"

# Optional: reduce memory by limiting max WorkflowRuns processed from OWL
# (This is AFTER OWL parsing, so it does not prevent parsing errors, but helps size control.)
MAX_RUNS = None  # e.g., 200000 or None for all runs in subset


# -------------------------------------------------------
# Helpers
# -------------------------------------------------------
def repo_iri_to_name(repo_individual_name: str) -> str:
    """
    Your OWL uses repo individuals like 'PyTables_PyTables' (slashes replaced with underscores).
    Convert back to 'PyTables/PyTables'.
    """
    return repo_individual_name.replace("_", "/")


def parse_month_key(ts: str) -> str:
    """
    ts is stored as string like '2023-09-21T12:55:26Z'
    Convert to month key 'YYYY-MM-01' to match dataset_supervised.csv
    """
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return dt.strftime("%Y-%m-01")


# -------------------------------------------------------
# Load CSV labels
# -------------------------------------------------------
df = pd.read_csv(CSV_PATH)
df["month"] = pd.to_datetime(df["month"], errors="coerce")

label_lookup = {}
for _, row in df.iterrows():
    if pd.isna(row["month"]):
        continue
    key = (row["repository_name"], row["month"].strftime("%Y-%m-01"))
    label_lookup[key] = int(row["y_degrade"])

print("Loaded labels:", len(label_lookup))


# -------------------------------------------------------
# Load OWL KG
# -------------------------------------------------------
print("Loading OWL:", OWL_PATH)
world = World()
onto = world.get_ontology(OWL_PATH).load()
print("OWL loaded.")


# -------------------------------------------------------
# Collect graph structures from KG
# repo_month -> list of workflow_run
# -------------------------------------------------------
repo_month_runs = defaultdict(list)
repo_set = set()
run_nodes = []

processed_runs = 0
skipped_no_repo = 0
skipped_no_time = 0

for run in onto.WorkflowRun.instances():
    if MAX_RUNS is not None and processed_runs >= MAX_RUNS:
        break
    processed_runs += 1

    # Need repository + timestamp
    if not getattr(run, "hasRepository", None) or not run.hasRepository:
        skipped_no_repo += 1
        continue
    if not getattr(run, "hasRunStartedAt", None) or not run.hasRunStartedAt:
        skipped_no_time += 1
        continue

    repo = run.hasRepository[0]
    repo_name = repo_iri_to_name(repo.name)

    ts = run.hasRunStartedAt[0]  # string
    month_key = parse_month_key(ts)

    # run.name already like "run_<id>" from your population script
    repo_month_runs[(repo_name, month_key)].append(run.name)

    repo_set.add(repo_name)
    run_nodes.append(run.name)

print("\nCollected from KG:")
print("  WorkflowRuns scanned:", processed_runs)
print("  Skipped (no repo):   ", skipped_no_repo)
print("  Skipped (no time):   ", skipped_no_time)
print("  Unique repos:        ", len(repo_set))
print("  RepoMonth nodes:     ", len(repo_month_runs))
print("  WorkflowRun nodes:   ", len(run_nodes))


# -------------------------------------------------------
# Index mapping
# -------------------------------------------------------
repo_list = sorted(repo_set)
repo_index = {r: i for i, r in enumerate(repo_list)}

# Keep run_nodes stable order (can have duplicates if OWL has duplicates; dedupe safely)
run_list = list(dict.fromkeys(run_nodes))  # preserves order, removes duplicates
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

# -------------------------------------------------------
# Edges
# -------------------------------------------------------
# repo_month -> workflow_run (hasRun)
rm_to_run_src, rm_to_run_dst = [], []
for (repo_name, month_key), runs in repo_month_runs.items():
    rm_id = repo_month_index[(repo_name, month_key)]
    for run_name in runs:
        if run_name not in run_index:
            continue
        rm_to_run_src.append(rm_id)
        rm_to_run_dst.append(run_index[run_name])

data["repo_month", "hasRun", "workflow_run"].edge_index = torch.tensor(
    [rm_to_run_src, rm_to_run_dst], dtype=torch.long
)

# repo_month -> repository (belongsTo)
rm_to_repo_src, rm_to_repo_dst = [], []
for (repo_name, month_key), rm_id in repo_month_index.items():
    rm_to_repo_src.append(rm_id)
    rm_to_repo_dst.append(repo_index[repo_name])

data["repo_month", "belongsTo", "repository"].edge_index = torch.tensor(
    [rm_to_repo_src, rm_to_repo_dst], dtype=torch.long
)

print("\nEdges built:")
print("  repo_month->workflow_run:", data["repo_month", "hasRun", "workflow_run"].edge_index.size(1))
print("  repo_month->repository:  ", data["repo_month", "belongsTo", "repository"].edge_index.size(1))


# -------------------------------------------------------
# Labels (RepoMonth supervision)
# -------------------------------------------------------
y = torch.full((len(repo_month_index),), -1, dtype=torch.long)

for (repo_name, month_key), idx in repo_month_index.items():
    key = (repo_name, month_key)
    if key in label_lookup:
        y[idx] = label_lookup[key]

data["repo_month"].y = y

print("\nLabels:")
print("  Labeled RepoMonth nodes:", int((y != -1).sum()))
print("  Unlabeled RepoMonth:    ", int((y == -1).sum()))


# -------------------------------------------------------
# Save
# -------------------------------------------------------
torch.save(data, OUT_PATH)
print("\nSaved hetero graph →", OUT_PATH)