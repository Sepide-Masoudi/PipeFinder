"""Transformation-service discovery ground truth over the 99 composition requests.

The services a request requires are the supported operations identified by the
expressibility analysis. For requests with a coverage gap this is the subset that
does exist -- discovery asks whether retrieval finds the available services, not
whether the catalogue is complete.
"""
import pandas as pd

T = "Test Files/"
m = pd.read_csv(T + "matrix_n100.csv")
e = pd.read_csv(T + "expressibility.csv")[["question_id", "supported_ops", "unsupported_ops"]]
d = m.merge(e, on="question_id", how="left")

def ops(s):
    return [x for x in str(s).split(",") if x and x != "nan"]

d["transformations"] = d.supported_ops.apply(lambda s: str(ops(s)))
d["n_services"] = d.supported_ops.apply(lambda s: len(ops(s)))

keep = d[d.n_services > 0][["question_id", "query", "transformations",
                            "expressible", "n_services"]]
keep.to_csv(T + "transformation_retrieval_99.csv", index=False)

print("wrote", T + "transformation_retrieval_99.csv")
print("  requests:", len(keep), "of", len(d))
print("  services per request:", keep.n_services.value_counts().sort_index().to_dict())
print("  by class:", keep.expressible.value_counts().to_dict())
