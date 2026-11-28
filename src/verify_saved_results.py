"""Check saved aggregate metrics and schedule without data or model training."""
import csv, json, math
from pathlib import Path
root = Path(__file__).resolve().parents[1]
def rows(name):
    with (root / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-8), (a,b)
schedule = json.loads((root / "experiments/final_benchmark/Final_Benchmark_Experiment_Schedule.json").read_text())
assert len(schedule) == len({r["Experiment_ID"] for r in schedule}) == 18
for r in schedule:
    assert len(set(r["Features"])) == r["Feature_Count"]
    assert not set(r["Features"]) & {"id", "attack_cat", "label", "service"}
for k in {(r['Configuration'],r['Lambda']) for r in schedule}:
    group=[r for r in schedule if (r['Configuration'],r['Lambda'])==k]
    assert len(group)==3 and len({tuple(r['Features']) for r in group})==1
matched=rows("results/Table_34_Matched_Feature_Count_Comparisons.csv")
assert len(matched)==6
for r in matched:
    close(r["Detection_F1_Retention_Percent"],100*float(r["Exposure_Aware_Detection_F1"])/float(r["Conventional_Detection_F1"]))
    close(r["Exposure_Reduction_Percent"],100*(1-float(r["Exposure_Aware_Exposure_F1"])/float(r["Conventional_Exposure_F1"])))
assert len(rows("results/Table_33_Final_Privacy_Utility_Analysis.csv"))==18
assert len(rows("tables/Table_31_Final_Detection_Performance.csv"))==18
assert len(rows("tables/Table_32_Final_Service_Inference_Performance.csv"))==36
print("PASS: 18 scheduled final experiments; 6 matched comparisons; aggregate table dimensions and arithmetic verified.")
print("No model training performed. This is not an independent reproduction of the original experiments.")
