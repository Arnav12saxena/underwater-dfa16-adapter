# 16_summary_of_self_checks.py  (notebook cell 32). Needs the names defined by the earlier scripts in this folder, in numeric order.
S = pd.DataFrame(CHECKS, columns=["section", "item", "computed", "report", "diff", "result"])
S.to_csv(OUT / "self_checks.csv", index=False)
agg = S.groupby("section")["result"].value_counts().unstack(fill_value=0)
display(agg)
n_ok, n_diff = int((S.result == "OK ").sum()), int((S.result == "DIFF").sum())
print(f"{n_ok} values within tolerance of the report, {n_diff} outside, {int((S.result == 'info').sum())} informational")
display(S[S.result == "DIFF"])
print("all outputs are in:", OUT)
