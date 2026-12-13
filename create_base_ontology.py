from owlready2 import *

onto = get_ontology("http://cilogonto.org/ci.owl")

with onto:

    # -------------------------
    # Classes
    # -------------------------
    class WorkflowRun(Thing): pass
    class Repository(Thing): pass
    class WorkflowFile(Thing): pass
    class RunAttempt(Thing): pass
    class WorkflowMetadata(Thing): pass
    class LogArchive(Thing): pass
    class LogInsights(Thing): pass

    # -------------------------
    # Object Properties
    # -------------------------
    class hasRepository(WorkflowRun >> Repository): pass
    class hasWorkflowFile(WorkflowRun >> WorkflowFile): pass
    class hasAttempt(WorkflowRun >> RunAttempt): pass
    class hasMetadata(WorkflowRun >> WorkflowMetadata): pass
    class hasLogArchive(WorkflowRun >> LogArchive): pass
    class hasLogInsights(WorkflowRun >> LogInsights): pass

    # -------------------------
    # Datatype Properties
    # -------------------------

    # Store timestamps as STRING (safe for RDFXML)
    class hasRunStartedAt(DataProperty):
        domain = [WorkflowRun]
        range = [str]

    class hasCreatedAt(DataProperty):
        domain = [WorkflowRun]
        range = [str]

    class hasUpdatedAt(DataProperty):
        domain = [WorkflowRun]
        range = [str]

    class hasStatus(DataProperty):
        domain = [WorkflowRun]
        range = [str]

    class hasConclusion(DataProperty):
        domain = [WorkflowRun]
        range = [str]

    # ✅ CRITICAL: exact repository name
    class hasRepoFullName(DataProperty):
        domain = [Repository]
        range = [str]

    class log_size(DataProperty):
        domain = [LogArchive]
        range = [int]

onto.save(file="output/cilog-ontology-base.owl", format="rdfxml")
print("Saved → output/cilog-ontology-base.owl")