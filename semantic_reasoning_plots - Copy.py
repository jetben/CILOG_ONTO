import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use("seaborn-v0_8-whitegrid")

# =========================================================
# Load Required CSVs
# =========================================================
unstable = pd.read_csv("inferred_unstable_repositories.csv")
high_complex = pd.read_csv("inferred_high_complexity_repositories.csv")

retry = pd.read_csv("semantic_repo_retry_counts.csv")
logsize = pd.read_csv("semantic_repo_avg_logsize.csv")
workflow_counts = pd.read_csv("semantic_repo_workflow_counts.csv")
multifile = pd.read_csv("semantic_multifile_repos.csv")

# Rename first column for consistency
retry.columns = ["repository", "retryCount"]
logsize.columns = ["repository", "avgLogSize"]
workflow_counts.columns = ["repository", "workflowCount"]
multifile.columns = ["repository", "numWF"]

# =========================================================
# FIGURE 1 — Unstable Repositories Count
# =========================================================
plt.figure(figsize=(10,5))
plt.title("Count of Semantically Inferred Unstable Repositories", fontsize=16)
plt.bar(["Unstable"], [len(unstable)], color="#d9534f")
plt.ylabel("Repository Count")
plt.savefig("fig_unstable_repos.png", dpi=300, bbox_inches='tight')
plt.close()

# =========================================================
# FIGURE 2 — High Complexity Repositories
# =========================================================
plt.figure(figsize=(10,5))
plt.title("Repositories with High Workflow Complexity (≥5 Workflow Files)", fontsize=16)
plt.bar(["High Complexity"], [len(high_complex)], color="#5bc0de")
plt.ylabel("Repository Count")
plt.savefig("fig_high_complex_repos.png", dpi=300, bbox_inches='tight')
plt.close()

# =========================================================
# FIGURE 3 — Log Size vs Retry Count
# =========================================================
merged = retry.merge(logsize, on="repository", how="inner")

plt.figure(figsize=(10,6))
sns.scatterplot(data=merged, x="avgLogSize", y="retryCount", alpha=0.5)
plt.title("Relationship Between Log Size and Retry Count", fontsize=16)
plt.xlabel("Average Log Size (bytes)")
plt.ylabel("Retry Count")
plt.savefig("fig_logsize_vs_retries.png", dpi=300, bbox_inches='tight')
plt.close()

# =========================================================
# FIGURE 4 — Heatmap of Repository Metrics (Top 300 repos)
# =========================================================
heat = workflow_counts.merge(logsize, on="repository", how="inner") \
                      .merge(retry, on="repository", how="inner")

heat = heat.head(300)   # take first 300 to avoid memory/plot scaling issues
heat_data = heat[["workflowCount", "avgLogSize", "retryCount"]]

plt.figure(figsize=(8,6))
sns.heatmap(heat_data.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap of Repository Metrics", fontsize=16)
plt.savefig("fig_metrics_heatmap.png", dpi=300, bbox_inches='tight')
plt.close()

# =========================================================
# FIGURE 5 — Multi-File vs Single-File Repository Distribution
# =========================================================
multi_file_count = len(multifile)
single_file_count = len(workflow_counts) - multi_file_count

plt.figure(figsize=(8,6))
plt.bar(["Single File Repos", "Multi File Repos"],
        [single_file_count, multi_file_count],
        color=["#5cb85c", "#f0ad4e"])
plt.title("Distribution of Repositories by Workflow File Count", fontsize=16)
plt.ylabel("Repository Count")
plt.savefig("fig_multifile_dist.png", dpi=300, bbox_inches='tight')
plt.close()

print("\nAll Novelty 4 figures generated successfully (300 DPI)!")
