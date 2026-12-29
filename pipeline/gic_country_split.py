"""Country-level estimate of GIC's geography and of its equity sleeves, 2008-2026.

Rule (user's): take GIC's published country figures where they exist; where GIC gives only a region, split it with
the last published within-region shares, scaled to that year's regional total. Equities are then allocated to
countries in proportion to the portfolio's DM-country and EM-country weights.

Buckets (stack order): DM = US, UK, EZ (Eurozone), OTHEU (other Europe, Middle East, Africa), JP, AUS;
EM = CNHK (China and Hong Kong), KR, TW, OTHASIA (India, ASEAN, other Asia), LATAM.
Unallocated = OTHAM (other Americas: Canada and Caribbean fund domiciles, to 2019), GLOBAL (2020+).
"""
import csv, json, os, sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "."

# ---- published geography, % of whole portfolio at 31 March (GIC annual reports, see docs/data_notes.md)
# Each entry: dict of published lines. Keys used: US, OTHAM_ALL (Americas others incl LatAm, 2008-10), LATAM, OTHAM,
# ROW (rest of world 2019), UK, EZ, OTHEU, JP, AUS, NASIA (China/HK+Korea+Taiwan), CNHK, KR, TW, OTHASIA, AXJ (Asia ex Japan), GLOBAL,
# AMERICAS, EMEA, APAC (2025-26 only)
PUB = {
 2008: dict(US=34, OTHAM_ALL=6, UK=8, EZ=14, OTHEU=13, JP=11, AUS=2, CNHK=4, KR=2, TW=2, OTHASIA=4),   # EZ = FR5+DE3+IE3+IT3; OTHEU = CH3 + others 10
 2009: dict(US=38, OTHAM_ALL=7, UK=6, EZ=12, OTHEU=11, JP=11, AUS=2, NASIA=10, OTHASIA=3),              # EZ = FR5+DE4+IT3
 2010: dict(US=36, OTHAM_ALL=7, UK=8, EZ=11, OTHEU=11, JP=11, AUS=3, NASIA=10, OTHASIA=3),              # EZ = FR5+DE4+IT2
 2011: dict(US=33, LATAM=4, OTHAM=5, UK=9, EZ=12, OTHEU=7, JP=11, AUS=3, NASIA=12, OTHASIA=4),
 2012: dict(US=33, LATAM=4, OTHAM=5, UK=9, EZ=11, OTHEU=6, JP=12, AUS=3, NASIA=13, OTHASIA=4),
 2013: dict(US=36, LATAM=4, OTHAM=4, UK=8, EZ=11, OTHEU=6, JP=10, AUS=3, NASIA=13, OTHASIA=5),
 2014: dict(US=34, LATAM=4, OTHAM=4, UK=8, EZ=14, OTHEU=7, JP=10, AUS=2, NASIA=14, OTHASIA=3),
 2015: dict(US=34, LATAM=3, OTHAM=6, UK=7, EZ=12, OTHEU=6, JP=10, AUS=2, NASIA=15, OTHASIA=5),
 2016: dict(US=34, LATAM=3, OTHAM=5, UK=7, EZ=12, OTHEU=6, JP=11, AUS=2, AXJ=20),
 2017: dict(US=34, LATAM=3, OTHAM=6, UK=6, EZ=12, OTHEU=6, JP=12, AUS=2, AXJ=19),
 2018: dict(US=32, LATAM=3, OTHAM=7, UK=6, EZ=13, OTHEU=6, JP=13, AUS=1, AXJ=19),
 2019: dict(US=32, LATAM=3, ROW=8, UK=6, EZ=12, OTHEU=7, JP=12, AXJ=20),
 2020: dict(US=36, LATAM=2, UK=5, EZ=10, OTHEU=5, JP=14, AXJ=20, GLOBAL=8),
 2021: dict(US=34, LATAM=3, UK=5, EZ=9, OTHEU=5, JP=8, AXJ=26, GLOBAL=10),
 2022: dict(US=37, LATAM=4, UK=4, EZ=8, OTHEU=5, JP=7, AXJ=25, GLOBAL=10),
 2023: dict(US=38, LATAM=4, UK=4, EZ=9, OTHEU=5, JP=6, AXJ=23, GLOBAL=11),
 2024: dict(US=39, LATAM=4, UK=5, EZ=10, OTHEU=5, JP=4, AXJ=22, GLOBAL=11),
 2025: dict(AMERICAS=49, EMEA=20, APAC=24, GLOBAL=7),
 2026: dict(AMERICAS=53, EMEA=19, APAC=22, GLOBAL=6),
}
for y, d in PUB.items():
    assert abs(sum(d.values()) - 100) < 1e-9, (y, sum(d.values()))

# ---- asset mix: DM and EM equities, % of portfolio (GIC as published; replica rescaled)
GIC_EQ = {2008:(34,10),2009:(28,10),2010:(41,10),2011:(34,15),2012:(30,15),2013:(36,17),2014:(29,19),2015:(29,18),
          2016:(26,19),2017:(27,17),2018:(23,17),2019:(19,18),2020:(15,15),2021:(15,17),2022:(14,16),2023:(13,17),2024:(13,17)}
REP_EQ = {2008:(43.0,12.7),2009:(37.8,13.5),2010:(52.6,12.8),2011:(44.2,19.5),2012:(39.5,19.7),2013:(41.4,19.5),
          2014:(33.3,21.8),2015:(33.3,20.7),2016:(29.9,21.8),2017:(31.0,19.5),2018:(27.1,20.0),2019:(22.6,21.4),
          2020:(18.1,18.1),2021:(18.8,21.2),2022:(18.4,21.1),2023:(17.8,23.3),2024:(18.1,23.6)}
REP_EQ[2025] = REP_EQ[2024]; REP_EQ[2026] = REP_EQ[2024]

DM = ["US", "UK", "EZ", "OTHEU", "JP", "AUS"]
EM = ["CNHK", "KR", "TW", "OTHASIA", "LATAM"]
UNALLOC = ["OTHAM", "GLOBAL"]
ALL = DM + EM + UNALLOC
NAMES = dict(US="United States", UK="United Kingdom", EZ="Eurozone", OTHEU="Other Europe, Middle East and Africa",
             JP="Japan", AUS="Australia and New Zealand", CNHK="China and Hong Kong", KR="South Korea", TW="Taiwan",
             OTHASIA="India, ASEAN and other Asia", LATAM="Latin America",
             OTHAM="Other Americas (Canada, fund domiciles)", GLOBAL="Global (funds, commodities, supranationals)")

def split(total, shares):
    s = sum(shares.values())
    return {k: total * v / s for k, v in shares.items()}

geo = {}      # year -> bucket -> value
flag = {}     # year -> bucket -> 'P' or 'E'
prev = None
for y in sorted(PUB):
    p = PUB[y]; g = {k: 0.0 for k in ALL}; f = {k: "P" for k in ALL}
    if "AMERICAS" in p:                                  # 2025-26: regions only, 2024 within-region shares
        q = geo[2024]
        a = split(p["AMERICAS"], {"US": q["US"], "LATAM": q["LATAM"]}); g.update(a)
        e = split(p["EMEA"], {k: q[k] for k in ("UK", "EZ", "OTHEU")}); g.update(e)
        ap = split(p["APAC"], {k: q[k] for k in ("JP", "AUS", "CNHK", "KR", "TW", "OTHASIA")}); g.update(ap)
        g["GLOBAL"] = p["GLOBAL"]
        f = {k: "E" for k in ALL}; f["GLOBAL"] = "P"
    else:
        for k in ("US", "UK", "EZ", "OTHEU", "JP"):
            g[k] = p[k]
        # Americas
        if "OTHAM_ALL" in p:                             # 2008-10: nearest published split (2011: LatAm 4 : other 5)
            a = split(p["OTHAM_ALL"], {"LATAM": 4, "OTHAM": 5}); g.update(a); f["LATAM"] = f["OTHAM"] = "E"
        else:
            g["LATAM"] = p["LATAM"]
            if "OTHAM" in p: g["OTHAM"] = p["OTHAM"]
        if "ROW" in p:                                   # 2019: rest of world = other Americas + Australasia, 2018 split
            a = split(p["ROW"], {"OTHAM": prev["OTHAM"], "AUS": prev["AUS"]}); g.update(a); f["OTHAM"] = f["AUS"] = "E"
        if "GLOBAL" in p: g["GLOBAL"] = p["GLOBAL"]
        if "AUS" in p: g["AUS"] = p["AUS"]
        # Asia
        if "AXJ" in p:
            if "AUS" in p or "ROW" in p:                 # 2016-19: Asia ex Japan = North Asia + other Asia, 2015 split
                a = split(p["AXJ"], {"NASIA": prev_nasia, "OTHASIA": prev["OTHASIA"]})
                nasia = a["NASIA"]; g["OTHASIA"] = a["OTHASIA"]; f["OTHASIA"] = "E"
            else:                                        # 2020-24: Australasia folded in too, 2019 shares
                a = split(p["AXJ"], {"NASIA": prev_nasia, "OTHASIA": prev["OTHASIA"], "AUS": prev["AUS"]})
                nasia = a["NASIA"]; g["OTHASIA"] = a["OTHASIA"]; g["AUS"] = a["AUS"]; f["OTHASIA"] = f["AUS"] = "E"
        elif "NASIA" in p:
            nasia = p["NASIA"]; g["OTHASIA"] = p["OTHASIA"]
        else:
            nasia = None
        if nasia is None:                                # 2008: countries published
            for k in ("CNHK", "KR", "TW", "OTHASIA"): g[k] = p[k]
        else:                                            # 2009+: 2008 split 4:2:2 carried forward
            a = split(nasia, {"CNHK": 4, "KR": 2, "TW": 2}); g.update(a)
            for k in ("CNHK", "KR", "TW"): f[k] = "E"
        prev_nasia = g["CNHK"] + g["KR"] + g["TW"]
    assert abs(sum(g.values()) - 100) < 1e-6, (y, sum(g.values()))
    geo[y] = g; flag[y] = f; prev = g

# ---- equities by country
rows_geo, rows_eq, js = [], [], []
for y in sorted(geo):
    g = geo[y]; f = flag[y]
    dm_tot = sum(g[k] for k in DM); em_tot = sum(g[k] for k in EM)
    gic = GIC_EQ.get(y); rep = REP_EQ[y]
    shares = {}
    for k in DM: shares[k] = g[k] / dm_tot
    for k in EM: shares[k] = g[k] / em_tot
    rec = {"year": y}
    for k in ALL:
        rows_geo.append([y, k, NAMES[k], round(g[k], 2), f[k]])
    eq_share = {}
    for k in DM + EM:
        is_dm = k in DM
        sh_eq_gic = None
        w_gic = (gic[0] if is_dm else gic[1]) * shares[k] if gic else None
        w_rep = (rep[0] if is_dm else rep[1]) * shares[k]
        tot_rep = rep[0] + rep[1]
        share_of_eq = w_rep / tot_rep * 100
        eq_share[k] = share_of_eq
        rows_eq.append([y, k, NAMES[k], "DM" if is_dm else "EM", round(share_of_eq, 2),
                        round(w_gic, 2) if w_gic is not None else "", round(w_rep, 2), f[k]])
    js.append({"y": y, "s": {k: round(eq_share[k], 2) for k in DM + EM}, "f": {k: f[k] for k in DM + EM},
               "g": {k: round(g[k], 2) for k in ALL},
               "gic": {k: round((gic[0] if k in DM else gic[1]) * shares[k], 2) for k in DM + EM} if gic else None,
               "rep": {k: round((rep[0] if k in DM else rep[1]) * shares[k], 2) for k in DM + EM}})

with open(os.path.join(OUT, "REF_gic_geography_country_estimate.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["as_of_31_march", "bucket", "bucket_name", "pct_of_portfolio", "published_or_estimated"]); w.writerows(rows_geo)
with open(os.path.join(OUT, "REF_gic_equity_country_estimate.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["as_of_31_march", "bucket", "bucket_name", "dm_or_em", "share_of_total_equities_pct",
                "gic_equity_pct_of_portfolio", "replica_equity_pct_of_portfolio", "geography_published_or_estimated"])
    w.writerows(rows_eq)
with open(os.path.join(OUT, "country_split.json"), "w") as fh:
    json.dump(js, fh)

# console summary
print("share of total equities, %")
print("year  " + " ".join(f"{k:>7}" for k in DM + EM))
for r in js:
    print(f"{r['y']}  " + " ".join(f"{r['s'][k]:7.1f}" for k in DM + EM))
print("\nflags 2024:", js[16]["f"])
