import json
from owlready2 import *

# -------------------------------------------------------
# CONFIG
# -------------------------------------------------------
RUNS_FILE = "data/runs.json"
BASE_ONTOLOGY = "output/cilog-ontology-base.owl"
POPULATED_ONTOLOGY = "output/cilog-ontology-populated.owl"


# -------------------------------------------------------
# Robust loader: supports JSONL or JSON-array
# -------------------------------------------------------
def load_runs(path):
    with open(path, "r", encoding="utf8") as f:
        first = f.read(1)
        f.seek(0)

        # JSON array file: [ {...}, {...} ]
        if first == "[":
            data = json.load(f)
            for item in data:
                yield item
            return

        # JSONL: one JSON object per line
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
# Use a fresh world (prevents ontology caching issues)
# -------------------------------------------------------
world = World()
onto = world.get_ontology(BASE_ONTOLOGY).load()

print("\nLoading base ontology...")
print("Base ontology loaded!")
print("\nPopulating ontology...")

repo_cache = {}
wf_cache = {}

processed = 0
assigned_time = 0
printed_sample = False

with onto:
    for item in load_runs(RUNS_FILE):
        processed += 1

        run_id = item.get("_id", "unknown_id")
        repo_name = item.get("repository_name", "unknown_repo")
        workflow_path = item.get("workflow_path", "unknown_path")
        run_attempt = item.get("run_attempt", None)
        total_size = item.get("total_logs_size", 0)

        # timestamps from run.json
        run_time = item.get("run_started_at") or item.get("created_at")  # e.g., "2023-09-21T12:55:26Z"

        # Create WorkflowRun
        wf = onto.WorkflowRun(f"run_{run_id}")

        # ✅ MOST RELIABLE: store as string (xsd:dateTime lexical form)
        # Owlready2 will serialize it properly as dateTime literal.
        if run_time:
            wf.hasRunStartedAt = [str(run_time)]
            assigned_time += 1
            if not printed_sample:
                print("Sample assignment (in-memory):", wf.name, "->", wf.hasRunStartedAt)
                printed_sample = True

        # Repository (cache)
        repo_label = repo_name.replace("/", "_")
        repo = repo_cache.get(repo_label)
        if repo is None:
            repo = onto.Repository(repo_label)
            repo_cache[repo_label] = repo
        wf.hasRepository = [repo]

        # WorkflowFile (cache)
        wf_label = workflow_path.replace("/", "_")
        wf_file = wf_cache.get(wf_label)
        if wf_file is None:
            wf_file = onto.WorkflowFile(wf_label)
            wf_cache[wf_label] = wf_file
        wf.hasWorkflowFile = [wf_file]

        # Attempt / Metadata / LogArchive
        attempt = onto.RunAttempt(f"attempt_{run_id}_{run_attempt}")
        wf.hasAttempt = [attempt]

        meta = onto.WorkflowMetadata(f"meta_{run_id}")
        wf.hasMetadata = [meta]

        log = onto.LogArchive(f"log_{run_id}")
        wf.hasLogArchive = [log]

        # log_size is FunctionalProperty now, so direct assignment is OK
        try:
            log.log_size = int(total_size)
        except Exception:
            log.log_size = 0

        if processed % 50000 == 0:
            print(f"Processed {processed} | timestamps_assigned={assigned_time} | repos={len(repo_cache)} | wfs={len(wf_cache)}")

print("\nSaving populated ontology...")
onto.save(file=POPULATED_ONTOLOGY, format="rdfxml")
print("Ontology populated successfully →", POPULATED_ONTOLOGY)

# -------------------------------------------------------
# VERIFY by re-loading in a NEW world (no cache)
# -------------------------------------------------------
print("\nVerifying timestamps (reload)...")
world2 = World()
onto2 = world2.get_ontology(POPULATED_ONTOLOGY).load()

total_runs = 0
with_time = 0
example = None

for r in onto2.WorkflowRun.instances():
    total_runs += 1
    if hasattr(r, "hasRunStartedAt") and r.hasRunStartedAt:
        with_time += 1
        if example is None:
            example = (r.name, r.hasRunStartedAt[0])

print("Total WorkflowRuns:", total_runs)
print("WorkflowRuns with hasRunStartedAt:", with_time)
if example:
    print("Example:", example[0], "->", example[1])