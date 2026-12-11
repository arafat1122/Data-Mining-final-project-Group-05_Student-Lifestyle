"""
CSE477 Final Project - Standalone reproducible pipeline
Cross-Cohort Analysis of University Student Lifestyle Habits and Academic Performance
(Global vs. Bangladesh)

Usage (from the project root):
    python src/analysis.py

Inputs : global_university_students_performance_habits_10000.csv, Student_data.csv
         (searched in ./data/original, ./data, ., /content)
Outputs: data/cleaned/*.csv, results/tables/script_*.csv, results/figures/script_*.png

Stages: cleaning -> quality audit -> normalization -> EDA -> feature selection (MI, PCA)
        -> similarity -> clustering (k-Means, Ward, DBSCAN) -> classification
        (Naive Bayes, Decision Tree, Random Forest) -> association rules -> summary
"""
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import pdist
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (adjusted_rand_score, classification_report, confusion_matrix,
                             davies_bouldin_score, silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
CORE = ["attendance_pct", "study_hours_day", "sleep_hours_day", "social_hours_day"]
CLASSES = ["Low", "Medium", "High"]
SEARCH_DIRS = ["./data/original", "./data", ".", "/content"]
TABLES, FIGURES, CLEANED = "results/tables", "results/figures", "data/cleaned"


def resolve_file(filename):
    for d in SEARCH_DIRS:
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Missing {filename}. Place the CSV files in ./data/original/")


def save_table(df, name, index=False):
    df.to_csv(f"{TABLES}/{name}", index=index)
    print(f"  saved {TABLES}/{name}")


# ----------------------------------------------------------------------------- 1. load + clean
def load_and_clean():
    gl = pd.read_csv(resolve_file("global_university_students_performance_habits_10000.csv"))
    bd = pd.read_csv(resolve_file("Student_data.csv"))
    gl["favorite_AI_tool"] = gl["favorite_AI_tool"].fillna("No_AI_Tool")  # NaN == no AI usage (hours ~ 0)

    g = pd.DataFrame({
        "student_id": gl["student_id"], "gender": gl["gender"], "major": gl["major"],
        "attendance_pct": gl["class_attendance_percent"].astype(float),
        "study_hours_day": gl["study_hours_per_day"].astype(float),
        "sleep_hours_day": gl["sleep_hours"].astype(float),
        "social_hours_day": gl["social_media_hours"].astype(float),
        "gpa": gl["GPA"].astype(float)})
    b = pd.DataFrame({
        "student_id": bd["Student_ID"], "gender": bd["Gender"], "major": bd["Major"],
        "attendance_pct": bd["Attendance_Pct"].astype(float),
        "study_hours_day": bd["Study_Hours_Per_Day"].astype(float),
        "sleep_hours_day": bd["Sleep_Hours"].astype(float),
        "social_hours_day": (bd["Social_Hours_Week"] / 7.0).round(3),  # weekly -> daily to harmonize units
        "gpa": bd["Final_CGPA"].astype(float)})

    for df in (g, b):
        # balanced tertiles avoid the class imbalance produced by fixed cut-offs
        df["GPA_Tier"] = pd.qcut(df["gpa"], q=3, labels=CLASSES)
        iso = IsolationForest(contamination=0.01, random_state=RANDOM_STATE)
        df["is_anomaly"] = (iso.fit_predict(df[CORE]) == -1).astype(int)  # flagged, not deleted
    g.to_csv(f"{CLEANED}/script_global_cleaned.csv", index=False)
    b.to_csv(f"{CLEANED}/script_bd_cleaned.csv", index=False)
    return gl, bd, g, b


# ----------------------------------------------------------------------------- 2. quality audit
def quality_audit(gl, bd, g, b):
    rules = {"attendance_pct": (0, 100), "study_hours_day": (0, 24), "sleep_hours_day": (0, 24),
             "social_hours_day": (0, 24), "gpa": (0, 4.0)}
    rows = []
    for name, raw, df in [("Global", gl, g), ("Bangladesh", bd, b)]:
        invalid = sum(int(((df[c] < lo) | (df[c] > hi)).sum()) for c, (lo, hi) in rules.items())
        over24 = int((df[["study_hours_day", "sleep_hours_day", "social_hours_day"]].sum(axis=1) > 24).sum())
        rows.append({"Cohort": name, "Rows": len(raw), "Duplicates": int(raw.duplicated().sum()),
                     "Missing_cells": int(raw.isnull().sum().sum()), "Out_of_range_values": invalid,
                     "Rows_over_24h": over24, "IsolationForest_anomalies": int(df["is_anomaly"].sum())})
    audit = pd.DataFrame(rows)
    save_table(audit, "script_01_quality_audit.csv")
    print(audit.to_string(index=False))


# ----------------------------------------------------------------------------- 3. EDA
def eda(g, b):
    num = CORE + ["gpa"]
    desc = pd.concat([g[num].describe().T[["mean", "50%", "std", "min", "max"]].add_prefix("Global_"),
                      b[num].describe().T[["mean", "50%", "std", "min", "max"]].add_prefix("BD_")], axis=1).round(3)
    save_table(desc, "script_03_descriptive_statistics.csv", index=True)
    cat_rows = []
    for name, df in [("Global", g), ("Bangladesh", b)]:
        for c in ["gender", "major"]:
            vc = df[c].value_counts(normalize=True) * 100
            cat_rows.append({"Cohort": name, "Attribute": c, "Levels": len(vc), "Dominant": vc.index[0],
                             "Dominant_pct": round(vc.iloc[0], 1), "Rarest": vc.index[-1], "Rarest_pct": round(vc.iloc[-1], 1)})
    save_table(pd.DataFrame(cat_rows), "script_03b_categorical_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (name, df) in zip(axes, [("Global", g), ("Bangladesh", b)]):
        sns.heatmap(df[num].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        ax.set_title(f"{name}: correlation matrix")
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/script_fig_correlation.png", dpi=200)
    plt.close()
    print(desc.to_string())


# ----------------------------------------------------------------------------- 4. features
def feature_selection(g, b):
    rows = []
    for name, df in [("Global", g), ("Bangladesh", b)]:
        mi = mutual_info_classif(df[CORE], df["GPA_Tier"], random_state=RANDOM_STATE)
        pca = PCA().fit(StandardScaler().fit_transform(df[CORE]))
        for f, m in zip(CORE, mi):
            rows.append({"Cohort": name, "Feature": f, "MI": round(float(m), 4),
                         "Abs_corr_with_gpa": round(abs(df[f].corr(df["gpa"])), 4)})
        print(f"  [{name}] PCA cumulative variance: {np.round(np.cumsum(pca.explained_variance_ratio_), 3)}")
    fs = pd.DataFrame(rows)
    save_table(fs, "script_04_feature_selection.csv")


# ----------------------------------------------------------------------------- 5. similarity
def similarity(scaled):
    rows = []
    for name, X in scaled.items():
        idx = np.random.RandomState(RANDOM_STATE).choice(len(X), 500, replace=False)
        Xs = X[idx]
        nn_e = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(Xs).kneighbors(Xs)[1][:, 1]
        nn_m = NearestNeighbors(n_neighbors=2, metric="cityblock").fit(Xs).kneighbors(Xs)[1][:, 1]
        rows.append({"Cohort": name, "NN_agreement_euclid_vs_manhattan": round(float(np.mean(nn_e == nn_m)), 4),
                     "Distance_corr": round(float(np.corrcoef(pdist(Xs, "euclidean"), pdist(Xs, "cityblock"))[0, 1]), 4),
                     "Mean_cosine_distance": round(float(pdist(Xs, "cosine").mean()), 4)})
    sim = pd.DataFrame(rows)
    save_table(sim, "script_05_similarity.csv")
    print(sim.to_string(index=False))


# ----------------------------------------------------------------------------- 6. clustering
def clustering(g, b, scaled):
    k_rows, cmp_rows = [], []
    for name, df in [("Global", g), ("Bangladesh", b)]:
        X = scaled[name]
        idx = np.random.RandomState(RANDOM_STATE).choice(len(X), 3000, replace=False)
        Xs, tiers = X[idx], df["GPA_Tier"].iloc[idx]
        for k in range(2, 7):
            km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(Xs)
            k_rows.append({"Cohort": name, "k": k, "Inertia": round(float(km.inertia_), 1),
                           "Silhouette": round(float(silhouette_score(Xs, km.labels_)), 4),
                           "Davies_Bouldin": round(float(davies_bouldin_score(Xs, km.labels_)), 4)})
        for alg, labels in [
            ("K-Means (k=3)", KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10).fit_predict(Xs)),
            ("Ward (k=3)", AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Xs)),
            ("DBSCAN (eps=0.85, min=8)", DBSCAN(eps=0.85, min_samples=8).fit_predict(Xs))]:
            ok = labels != -1
            multi = len(set(labels[ok])) > 1
            cmp_rows.append({"Cohort": name, "Algorithm": alg,
                             "Clusters": len(set(labels)) - (1 if -1 in labels else 0),
                             "Noise_pct": round(float((labels == -1).mean() * 100), 1),
                             "Silhouette": round(float(silhouette_score(Xs[ok], labels[ok])), 4) if multi else np.nan,
                             "ARI_vs_GPA_Tier": round(float(adjusted_rand_score(tiers, labels)), 4)})
    save_table(pd.DataFrame(k_rows), "script_06_kmeans_k_selection.csv")
    comp = pd.DataFrame(cmp_rows)
    save_table(comp, "script_07_clustering_comparison.csv")
    print(comp.to_string(index=False))


# ----------------------------------------------------------------------------- 7. classification
def classification(g, b):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = {"Dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
              "Gaussian Naive Bayes": GaussianNB(),
              "Decision Tree (depth 6)": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
              "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5,
                                                      random_state=RANDOM_STATE, n_jobs=-1)}
    cv_rows, pc_rows = [], []
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for r, (name, df) in enumerate([("Global", g), ("Bangladesh", b)]):
        X, y = df[CORE], df["GPA_Tier"].astype(str)
        for m, clf in models.items():
            s = cross_validate(clf, X, y, cv=cv, scoring=["accuracy", "f1_macro"])  # explicit scoring -> test_accuracy exists
            cv_rows.append({"Cohort": name, "Model": m, "CV_Accuracy": round(float(s["test_accuracy"].mean()), 4),
                            "CV_Macro_F1": round(float(s["test_f1_macro"].mean()), 4)})
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
        for c, m in enumerate(["Gaussian Naive Bayes", "Decision Tree (depth 6)", "Random Forest"]):
            pred = models[m].fit(Xtr, ytr).predict(Xte)
            rep = classification_report(yte, pred, labels=CLASSES, output_dict=True, zero_division=0)
            for cls in CLASSES:
                pc_rows.append({"Cohort": name, "Model": m, "Class": cls, "Precision": round(rep[cls]["precision"], 3),
                                "Recall": round(rep[cls]["recall"], 3), "F1": round(rep[cls]["f1-score"], 3)})
            sns.heatmap(confusion_matrix(yte, pred, labels=CLASSES), annot=True, fmt="d", cmap="Blues",
                        xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[r, c], cbar=False)
            axes[r, c].set_title(f"{name}: {m}")
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/script_fig_confusion_matrices.png", dpi=200)
    plt.close()
    cvdf, pcdf = pd.DataFrame(cv_rows), pd.DataFrame(pc_rows)
    save_table(cvdf, "script_08_classification_cv.csv")
    save_table(pcdf, "script_08b_per_class_metrics.csv")
    print(cvdf.to_string(index=False))
    hardest = pcdf.groupby(["Cohort", "Class"])["F1"].mean().reset_index().sort_values("F1").groupby("Cohort").first()
    print("Hardest class per cohort (lowest mean F1):")
    print(hardest.to_string())


# ----------------------------------------------------------------------------- 8. association rules
def mine_rules(df, name, min_sup=0.04, min_conf=0.45):
    t = pd.DataFrame(index=df.index)
    for col, lab in [("study_hours_day", "Study"), ("attendance_pct", "Attend"),
                     ("sleep_hours_day", "Sleep"), ("social_hours_day", "Social")]:
        t[lab] = pd.qcut(df[col], 3, labels=[f"{lab}=Low", f"{lab}=Med", f"{lab}=High"]).astype(str)
    t["Gender"] = "Gender=" + df["gender"].astype(str)
    t["Major"] = "Major=" + df["major"].astype(str)
    t["GPA_Tier"] = "GPA_Tier=" + df["GPA_Tier"].astype(str)
    tx = [set(r) for r in t.values]
    n = len(tx)
    counts = {}
    for s in tx:
        for i in s:
            counts[i] = counts.get(i, 0) + 1
    freq = {frozenset([k]): v / n for k, v in counts.items() if v / n >= min_sup}
    allf, prev = dict(freq), list(freq)
    for k in (2, 3):
        cands = {a | c for i, a in enumerate(prev) for c in prev[i + 1:] if len(a | c) == k}
        cur = {}
        for cnd in cands:
            sup = sum(1 for s in tx if cnd <= s) / n
            if sup >= min_sup:
                cur[cnd] = sup
        allf.update(cur)
        prev = list(cur)
    rules = []
    for iset, sup_ab in allf.items():
        for item in iset:
            if len(iset) < 2 or not item.startswith("GPA_Tier="):
                continue
            ante = iset - {item}
            sa, sb = allf.get(ante, 0), allf.get(frozenset([item]), 0)
            if sa == 0 or sb == 0:
                continue
            conf, lift = sup_ab / sa, (sup_ab / sa) / sb
            if conf >= min_conf and lift > 1.05:
                rules.append({"Cohort": name, "Antecedent": " + ".join(sorted(ante)), "Consequent": item,
                              "Support": round(sup_ab, 4), "Confidence": round(conf, 4), "Lift": round(lift, 4)})
    out = pd.DataFrame(rules).sort_values(["Lift", "Confidence"], ascending=False)
    save_table(out, f"script_09_{name.lower()}_association_rules.csv")
    print(out.head(5).to_string(index=False))


# ----------------------------------------------------------------------------- main
def main():
    for d in (TABLES, FIGURES, CLEANED):
        os.makedirs(d, exist_ok=True)
    print("[1/8] Loading and cleaning")
    gl, bd, g, b = load_and_clean()
    print("[2/8] Data-quality audit")
    quality_audit(gl, bd, g, b)
    scaled = {"Global": StandardScaler().fit_transform(g[CORE]), "Bangladesh": StandardScaler().fit_transform(b[CORE])}
    print("[3/8] Exploratory analysis")
    eda(g, b)
    print("[4/8] Feature selection (MI, PCA)")
    feature_selection(g, b)
    print("[5/8] Similarity / distance")
    similarity(scaled)
    print("[6/8] Clustering")
    clustering(g, b, scaled)
    print("[7/8] Classification")
    classification(g, b)
    print("[8/8] Association rules")
    mine_rules(g, "Global", min_conf=0.50)
    mine_rules(b, "Bangladesh", min_conf=0.40)
    print("Done. Tables in results/tables, figures in results/figures.")


if __name__ == "__main__":
    main()
