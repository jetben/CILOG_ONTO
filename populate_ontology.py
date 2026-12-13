import json
from owlready2 import *

RUNS_FILE = "data/runs.json"
BASE_ONTOLOGY = "output/cilog-ontology-base.owl"
POPULATED_ONTOLOGY = "output/cilog-ontology-populated.owl"

print("Loading base ontology...")
onto = get_ontology(BASE_ONTOLOGY).load()
print("Base ontology loaded!")

repo_cache = {}
wf_cache = {}

def load_runs():
    with open(RUNS_FILE, "r", encoding="utf8") as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except:
                    continue

print("Populating ontology...")

with onto:

    for item in load_runs():

        run_id = item.get("_id")
        repo_name = item.get("repository_name", "unknown_repo")
        workflow_path = item.get("workflow_path", "unknown_path")

        metadata = item.get("metadata", {})
        run_started = metadata.get("run_started_at")
        created_at = metadata.get("created_at")
        updated_at = metadata.get("updated_at")
        status = metadata.get("status")
        conclusion = metadata.get("conclusion")

        total_size = item.get("total_logs_size", 0)

        # -------------------
        # WorkflowRun
        # -------------------
        wf = onto.WorkflowRun(f"run_{run_id}")

        if run_started:
            wf.hasRunStartedAt = [run_started]
        if created_at:
            wf.hasCreatedAt = [created_at]
        if updated_at:
            wf.hasUpdatedAt = [updated_at]
        if status:
            wf.hasStatus = [status]
        if conclusion:
            wf.hasConclusion = [conclusion]

        # -------------------
        # Repository
        # -------------------
        repo_label = repo_name.replace("/", "_")

        repo = repo_cache.get(repo_label)
        if repo is None:
            repo = onto.Repository(repo_label)
            repo.hasRepoFullName = [repo_name]  # ✅ exact owner/repo
            repo_cache[repo_label] = repo

        wf.hasRepository.append(repo)

        # -------------------
        # WorkflowFile
        # -------------------
        wf_label = workflow_path.replace("/", "_")
        wf_file = wf_cache.get(wf_label)
        if wf_file is None:
            wf_file = onto.WorkflowFile(wf_label)
            wf_cache[wf_label] = wf_file

        wf.hasWorkflowFile.append(wf_file)

        # -------------------
        # LogArchive
        # -------------------
        log = onto.LogArchive(f"log_{run_id}")
        try:
            log.log_size = [int(total_size)]
        except:
            log.log_size = [0]

        wf.hasLogArchive.append(log)

# Save safely
onto.save(file=POPULATED_ONTOLOGY, format="rdfxml")
print("Saved →", POPULATED_ONTOLOGY)