import json
from owlready2 import *

# -------------------------------------------------------
# CONFIG
# -------------------------------------------------------
RUNS_FILE = "data/runs.json"
BASE_ONTOLOGY = "output/cilog-ontology-base.owl"
POPULATED_ONTOLOGY = "output/cilog-ontology-populated.owl"


# -------------------------------------------------------
# Load runs.json (supports JSONL or JSON array)
# -------------------------------------------------------
def load_runs(path):
    with open(path, "r", encoding="utf8") as f:
        first = f.read(1)
        f.seek(0)

        # JSON array
        if first == "[":
            data = json.load(f)
            for item in data:
                if isinstance(item, dict):
                    yield item
            return

        # JSONL
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
            except Exception:
                continue


# -------------------------------------------------------
# Safe nested extraction helpers
# -------------------------------------------------------
def get_in(d, path, default=None):
    """Get nested value by path list: get_in(obj, ['metadata','run_started_at'])."""
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def first_non_empty(*vals):
    for v in vals:
        if v is None:
            continue
        if isinstance(v, str) and v.strip() == "":
            continue
        return v
    return None


def extract_timestamp(item):
    """
    Tries multiple common schemas.
    Returns (run_time, created_at, updated_at).
    """

    # Most common nesting possibilities in GH Actions-like dumps
    meta = (
        item.get("metadata")
        or item.get("meta")
        or item.get("run")
        or item.get("workflow_run")
        or {}
    )

    # Also try deeper nests
    # e.g., item["metadata"]["workflow_run"]["run_started_at"]
    meta_wr = get_in(item, ["metadata", "workflow_run"], {}) or get_in(item, ["meta", "workflow_run"], {}) or {}
    meta_run = get_in(item, ["metadata", "run"], {}) or get_in(item, ["meta", "run"], {}) or {}

    # Candidate locations for run_started_at/created_at/updated_at
    run_started_at = first_non_empty(
        item.get("run_started_at"),
        meta.get("run_started_at") if isinstance(meta, dict) else None,
        meta_wr.get("run_started_at") if isinstance(meta_wr, dict) else None,
        meta_run.get("run_started_at") if isinstance(meta_run, dict) else None,
    )

    created_at = first_non_empty(
        item.get("created_at"),
        meta.get("created_at") if isinstance(meta, dict) else None,
        meta_wr.get("created_at") if isinstance(meta_wr, dict) else None,
        meta_run.get("created_at") if isinstance(meta_run, dict) else None,
    )

    updated_at = first_non_empty(
        item.get("updated_at"),
        meta.get("updated_at") if isinstance(meta, dict) else None,
        meta_wr.get("updated_at") if isinstance(meta_wr, dict) else None,
        meta_run.get("updated_at") if isinstance(meta_run, dict) else None,
    )

    # Prefer run_started_at, fallback to created_at
    run_time = first_non_empty(run_started_at, created_at)

    return run_time, created_at, updated_at


# -------------------------------------------------------
# Use fresh Worlds to avoid caching issues
# -------------------------------------------------------
print("\nLoading base ontology...")
world = World()
onto = world.get_ontology(BASE_ONTOLOGY).load()
print("Base ontology loaded!")

print("\nPopulating ontology...")

repo_cache = {}
wf_cache = {}

processed = 0
timestamps_assigned = 0
printed_debug = False

with onto:
    for i, item in enumerate(load_runs(RUNS_FILE), start=1):
        processed += 1

        run_id = item.get("_id") or item.get("id") or f"unknown_{i}"
        repo_name = item.get("repository_name") or item.get("repo") or "unknown_repo"
        workflow_path = item.get("workflow_path") or item.get("path") or "unknown_path"
        run_attempt = item.get("run_attempt", None)
        total_size = item.get("total_logs_size", 0)

        # ---- timestamp extraction (robust) ----
        run_time, created_at, updated_at = extract_timestamp(item)

        # Debug print for first item only
        if not printed_debug:
            print("\nDEBUG FIRST RECORD")
            print("Top-level keys:", list(item.keys())[:40])
            # show some nested keys if present
            if isinstance(item.get("metadata"), dict):
                print("metadata keys:", list(item["metadata"].keys())[:40])
            if isinstance(item.get("meta"), dict):
                print("meta keys:", list(item["meta"].keys())[:40])
            print("Extracted run_time:", run_time)
            print("Extracted created_at:", created_at)
            print("Extracted updated_at:", updated_at)
            printed_debug = True

        # ---- create WorkflowRun ----
        wf = onto.WorkflowRun(f"run_{run_id}")

        # ✅ store as string literal (most reliable)
        if run_time:
            wf.hasRunStartedAt = [str(run_time)]
            timestamps_assigned += 1

        # ---- repo (cached) ----
        repo_label = str(repo_name).replace("/", "_")
        repo = repo_cache.get(repo_label)
        if repo is None:
            repo = onto.Repository(repo_label)
            repo_cache[repo_label] = repo
        wf.hasRepository = [repo]

        # ---- workflow file (cached) ----
        wf_label = str(workflow_path).replace("/", "_")
        wf_file = wf_cache.get(wf_label)
        if wf_file is None:
            wf_file = onto.WorkflowFile(wf_label)
            wf_cache[wf_label] = wf_file
        wf.hasWorkflowFile = [wf_file]

        # ---- attempt / metadata / logarchive ----
        attempt = onto.RunAttempt(f"attempt_{run_id}_{run_attempt}")
        wf.hasAttempt = [attempt]

        meta_ind = onto.WorkflowMetadata(f"meta_{run_id}")
        wf.hasMetadata = [meta_ind]

        log = onto.LogArchive(f"log_{run_id}")
        wf.hasLogArchive = [log]

        # log_size (functional now)
        try:
            log.log_size = int(total_size)
        except Exception:
            log.log_size = 0

        # progress
        if processed % 50000 == 0:
            print(f"Processed {processed} | timestamps_assigned={timestamps_assigned} | repos={len(repo_cache)} | wfs={len(wf_cache)}")

print("\nSaving populated ontology...")
onto.save(file=POPULATED_ONTOLOGY, format="rdfxml")
print("Ontology populated successfully →", POPULATED_ONTOLOGY)

# -------------------------------------------------------
# Verify by re-loading populated OWL in a NEW world
# -------------------------------------------------------
print("\nVerifying timestamps...")
world2 = World()
onto2 = world2.get_ontology(POPULATED_ONTOLOGY).load()

with_time = 0
example = None
for r in onto2.WorkflowRun.instances():
    if hasattr(r, "hasRunStartedAt") and r.hasRunStartedAt:
        with_time += 1
        if example is None:
            example = (r.name, r.hasRunStartedAt[0])

print("WorkflowRuns with hasRunStartedAt:", with_time)
if example:
    print("Example:", example[0], "->", example[1])