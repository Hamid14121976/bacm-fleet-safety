"""Extract bus-km operated per route and financial year from TfL annual bus stats workbook."""
import re, sys
import pandas as pd
src, out = sys.argv[1], sys.argv[2]
x = pd.ExcelFile(src)
rows = []
for s in x.sheet_names:
    m = re.match(r"(\d{4})-(\d{4})", s)
    if not m:
        continue
    fy = int(m.group(1))
    d = pd.read_excel(x, s, header=None)
    hdr = d.iloc[2].astype(str).tolist()
    kmcol = next(i for i, h in enumerate(hdr) if "Km Operated" in h)   # first = full-year figure
    for r in d.iloc[3:].itertuples(index=False):
        route, km = r[0], r[kmcol]
        if pd.isna(route) or pd.isna(km):
            continue
        rid = re.sub(r"[^A-Za-z0-9]", "", str(route)).upper()
        try:
            km = float(km)
        except ValueError:
            continue
        if rid and km > 0:
            rows.append((rid, fy, km))
k = pd.DataFrame(rows, columns=["route", "fy", "km"]).groupby(["route", "fy"], as_index=False).km.sum()
k.to_csv(out, index=False)
print(k.groupby("fy").agg(routes=("route", "nunique"), km=("km", "sum")))
