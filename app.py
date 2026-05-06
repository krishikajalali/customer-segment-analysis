import sys, os, io, base64
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from flask import Flask, request, jsonify, send_from_directory
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

HERE = os.path.dirname(os.path.abspath(__file__))
app  = Flask(__name__, static_folder=HERE, static_url_path="")
state = {}

# ── CORS ──────────────────────────────────────────────────────
@app.after_request
def cors(r):
    r.headers["Access-Control-Allow-Origin"]  = "*"
    r.headers["Access-Control-Allow-Headers"] = "Content-Type"
    r.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    return r

@app.before_request
def options():
    if request.method == "OPTIONS":
        from flask import make_response
        r = make_response("", 200)
        r.headers["Access-Control-Allow-Origin"]  = "*"
        r.headers["Access-Control-Allow-Headers"] = "Content-Type"
        r.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
        return r

# ── SEGMENT DEFINITIONS ───────────────────────────────────────
SEGMENTS = {
    "VIP Shoppers":        {"emoji":"👑","color":"#D4A017","tagline":"Your highest-value customers","why":"High income, high spending. They buy premium brands, respond to exclusivity, and have the most influence over others.","actions":["Create a VIP loyalty tier with early access to sales and new arrivals","Host private evening preview events before public launches","Send handwritten or personalised birthday offers","Expand premium and luxury brand range — they will buy it"],"risk":"They leave silently. If they feel unrecognised, they simply go elsewhere.","opportunity":"Highest ROI per customer. One upsell campaign to this group outperforms mass promotions."},
    "Careful Spenders":    {"emoji":"💼","color":"#4A90D9","tagline":"High income but hard to convince","why":"They earn well but spend cautiously. Research-driven buyers who need trust before they commit.","actions":["Offer extended warranties, free returns, and quality guarantees","Lead with value-for-money messaging, not discounts","Curate 'Editor's pick' or 'Best of' collections they can rely on","Share comparison guides, reviews, and trusted brand spotlights"],"risk":"Pressure selling drives them away permanently. They remember bad experiences.","opportunity":"Earn their trust once and they become your most loyal long-term regulars."},
    "Trend Chasers":       {"emoji":"🔥","color":"#E8553E","tagline":"Enthusiastic spenders on a budget","why":"Lower income but high spending enthusiasm. Impulse buyers driven by trends, deals, and FOMO.","actions":["Position trending items and seasonal drops at mall entrances","Run time-limited flash sales — urgency is their trigger","Create bold visual displays designed for social media sharing","Offer buy-now-pay-later and instalment payment options"],"risk":"One poor experience (bad stock, slow service) breaks the spell permanently.","opportunity":"Highest footfall drivers. Perfect for viral campaigns and new brand launches."},
    "Occasional Visitors": {"emoji":"🛒","color":"#27AE60","tagline":"Value-seekers who need a reason to return","why":"Lower income and spending. They come for essentials and only splurge on genuine deals.","actions":["Build a permanent value zone with everyday staples at great prices","Introduce a stamp-card loyalty scheme — small rewards matter to them","Run weekend family bundle deals and combo promotions","Minimise friction: short queues, easy parking, clear signage"],"risk":"One inconvenient visit is enough reason not to come back.","opportunity":"Largest volume group. Consistent small spends add up to significant revenue."},
    "Balanced Regulars":   {"emoji":"⚖️","color":"#8E44AD","tagline":"Your reliable middle-ground shoppers","why":"Middle income, middle spending. Broad tastes, predictable patterns, family-oriented visits.","actions":["Run seasonal campaigns tied to school terms, holidays, and events","Bundle across categories — fashion, home, food all appeal equally","Bring in weekend entertainment: live music, food markets, kids events","A mid-tier loyalty card keeps them engaged without overspending"],"risk":"Boredom is the threat. A stale mall loses them to the next one.","opportunity":"Most stable revenue base. Ideal segment for testing new concepts and stores."},
    "High-Value Regulars": {"emoji":"💎","color":"#16A085","tagline":"Mid-tier earners with premium habits","why":"Above-average income and spending — consistent, reliable, and growing in purchasing power.","actions":["Introduce a mid-tier between standard and VIP loyalty","Offer early sale access without the full VIP commitment","Cross-sell into premium categories they haven't explored yet","Personalised recommendations via email based on past visits"],"risk":"They'll switch to whichever mall makes them feel more valued.","opportunity":"Easiest group to upgrade to VIP tier — one good campaign can shift them."},
    "Emerging Spenders":   {"emoji":"🌱","color":"#E67E22","tagline":"Young, enthusiastic, growing fast","why":"Low current income but high spending eagerness. They're building habits that will last decades.","actions":["Launch student and young professional discount programmes","Host trend-driven pop-ups and experiential retail events","Design Instagrammable zones — they create free marketing for you","Offer low-cost loyalty entry: a free app membership works well"],"risk":"Brand loyalty forms young. Miss this window and they choose your competitor.","opportunity":"Lowest cost to acquire today, highest lifetime value over the next 20 years."},
}

QUADRANT_NAMES = {
    (True,  True):  ("VIP Shoppers",        "👑", "#D4A017"),
    (True,  False): ("Careful Spenders",    "💼", "#4A90D9"),
    (False, True):  ("Trend Chasers",       "🔥", "#E8553E"),
    (False, False): ("Occasional Visitors", "🛒", "#27AE60"),
}
OVERFLOW_NAMES  = ["High-Value Regulars", "Emerging Spenders", "Balanced Regulars"]
OVERFLOW_EMOJIS = ["💎", "🌱", "⚖️"]
OVERFLOW_COLORS = ["#16A085", "#E67E22", "#8E44AD"]


def assign_segments(km, scaler):
    centers  = scaler.inverse_transform(km.cluster_centers_)
    mi = centers[:, 1].mean()
    ms = centers[:, 2].mean()
    k  = km.n_clusters

    # Sort clusters high→low by income×spending so primary gets the quadrant name
    order      = sorted(range(k), key=lambda i: centers[i,1]*centers[i,2], reverse=True)
    quad_used  = {}
    overflow   = 0
    seg_map    = {}
    color_map  = {}

    for ci in order:
        c    = centers[ci]
        quad = (c[1] >= mi, c[2] >= ms)
        n    = quad_used.get(quad, 0)
        if n == 0:
            name, emoji, color = QUADRANT_NAMES[quad]
        else:
            name  = OVERFLOW_NAMES[overflow % len(OVERFLOW_NAMES)]
            emoji = OVERFLOW_EMOJIS[overflow % len(OVERFLOW_EMOJIS)]
            color = OVERFLOW_COLORS[overflow % len(OVERFLOW_COLORS)]
            overflow += 1
        quad_used[quad]  = n + 1
        seg_map[ci]      = name
        color_map[ci]    = (emoji, color)

    return seg_map, color_map, centers


def best_k(X, lo=2, hi=10):
    hi   = min(hi, len(X) - 1)
    rows = []
    for k in range(lo, hi + 1):
        km  = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl = km.fit_predict(X)
        sil = silhouette_score(X, lbl)
        rows.append({"k": k, "sil": round(sil, 4), "inertia": round(km.inertia_, 2)})
    best = max(rows, key=lambda r: r["sil"])
    return best["k"], best["sil"], rows


def L(n=62): print("─" * n, flush=True)
def P(*a):   print(*a, flush=True)


def print_pipeline(df, X, scaler, pca, km, labels, seg_map, color_map,
                   k_rows, chosen_k, chosen_sil):
    k = km.n_clusters
    L()
    P("  🏬  SHOPIQ — ML PIPELINE OUTPUT")
    L()

    P("\n  STEP 1 · DATA LOADED")
    P(f"  Rows        : {len(df)}")
    P(f"  Features    : Age | Annual Income (k$) | Spending Score (1-100)")
    P(f"\n  First 5 rows:")
    P(df.head().to_string(index=False))

    L()
    P("\n  STEP 2 · STANDARDIZATION")
    P("  Each feature scaled to mean=0, std=1 so K-Means distance is fair.\n")
    Xdf = pd.DataFrame(X, columns=df.columns)
    P(f"  {'Feature':<32} {'Mean before':>12}  {'Std before':>10}  {'Mean after':>10}  {'Std after':>9}")
    P(f"  {'─'*32} {'─'*12}  {'─'*10}  {'─'*10}  {'─'*9}")
    for col in df.columns:
        P(f"  {col:<32} {df[col].mean():>12.2f}  {df[col].std():>10.2f}  {Xdf[col].mean():>10.4f}  {Xdf[col].std():>9.4f}")

    L()
    P("\n  STEP 3 · PCA  (visualization only — clustering uses full 3D data)")
    for i, ev in enumerate(pca.explained_variance_ratio_):
        bar = "█" * int(ev * 40)
        P(f"  PC{i+1}  {ev*100:5.1f}%  {bar}")
    cum = sum(pca.explained_variance_ratio_) * 100
    P(f"\n  {cum:.1f}% of variance captured  |  {100-cum:.1f}% lost in 2D projection")
    P(f"\n  PC1 weights:")
    for feat, w in zip(df.columns, pca.components_[0]):
        bar = ("▶" if w > 0 else "◀") * max(1, int(abs(w) * 20))
        P(f"    {feat:<32} {w:+.4f}  {bar}")
    P(f"\n  PC2 weights:")
    for feat, w in zip(df.columns, pca.components_[1]):
        bar = ("▶" if w > 0 else "◀") * max(1, int(abs(w) * 20))
        P(f"    {feat:<32} {w:+.4f}  {bar}")

    L()
    P("\n  STEP 4 · AUTO K SELECTION  (silhouette method, k=2 to 10)\n")
    P(f"  {'k':>4}  {'Silhouette':>11}  {'Inertia':>10}  Bar")
    P(f"  {'─'*4}  {'─'*11}  {'─'*10}  {'─'*30}")
    for r in k_rows:
        star = "  ◀── CHOSEN" if r["k"] == chosen_k else ""
        bar  = "█" * int(r["sil"] * 40)
        P(f"  {r['k']:>4}  {r['sil']:>11.4f}  {r['inertia']:>10.2f}  {bar}{star}")
    P(f"\n  ✅  Best k = {chosen_k}  (silhouette {chosen_sil:.4f})")

    L()
    P(f"\n  STEP 5 · K-MEANS  (k={k})")
    P(f"  Inertia    : {km.inertia_:.2f}")
    P(f"  Iterations : {km.n_iter_}")
    centers = scaler.inverse_transform(km.cluster_centers_)
    mi, ms  = centers[:,1].mean(), centers[:,2].mean()
    P(f"\n  Centroids (original scale)  —  income threshold ${mi:.1f}k  |  spending {ms:.1f}")
    P(f"  {'Cluster':<10} {'Avg Age':>9} {'Avg Income':>12} {'Avg Spend':>11}   Segment")
    P(f"  {'─'*10} {'─'*9} {'─'*12} {'─'*11}   {'─'*26}")
    for i, c in enumerate(centers):
        P(f"  Cl.{i:<7} {c[0]:>9.1f} {c[1]:>10.1f}k  {c[2]:>10.1f}   → {seg_map[i]}")

    L()
    P("\n  STEP 6 · SEGMENT RULES\n")
    P("  ┌──────────────────────────────────┬────────────────────────────┐")
    P("  │ Centroid condition               │ Segment assigned           │")
    P("  ├──────────────────────────────────┼────────────────────────────┤")
    P("  │ Income ≥ mean  &  Spend ≥ mean   │ 👑  VIP Shoppers           │")
    P("  │ Income ≥ mean  &  Spend < mean   │ 💼  Careful Spenders       │")
    P("  │ Income < mean  &  Spend ≥ mean   │ 🔥  Trend Chasers          │")
    P("  │ Income < mean  &  Spend < mean   │ 🛒  Occasional Visitors    │")
    P("  │ 2nd cluster same quadrant        │ 💎  High-Value Regulars    │")
    P("  │ 3rd cluster same quadrant        │ 🌱  Emerging Spenders      │")
    P("  └──────────────────────────────────┴────────────────────────────┘")

    L()
    P("\n  STEP 7 · CLUSTER × SEGMENT MATRIX  (no ground truth — unsupervised)\n")
    all_segs = sorted(set(seg_map.values()))
    cw = 22
    P("  " + f"{'':12}" + "".join(f"{s[:cw]:<{cw}}" for s in all_segs))
    P("  " + "─" * (12 + cw * len(all_segs)))
    for ci in range(k):
        count = int((labels == ci).sum())
        row   = f"  Cluster {ci:<3} "
        for s in all_segs:
            cell = f"{count} ◀" if s == seg_map[ci] else "·"
            row += f"{cell:<{cw}}"
        P(row)

    L()
    sil = silhouette_score(X, labels)
    db  = davies_bouldin_score(X, labels)
    ch  = calinski_harabasz_score(X, labels)
    P("\n  STEP 8 · QUALITY METRICS\n")
    P("  ┌──────────────────────────┬────────────┬──────────────────────────────┐")
    P("  │ Metric                   │   Score    │ Guide                        │")
    P("  ├──────────────────────────┼────────────┼──────────────────────────────┤")
    P(f"  │ Silhouette               │  {sil:>7.4f}   │ Higher → better separation   │")
    P(f"  │ Davies-Bouldin           │  {db:>7.4f}   │ Lower  → tighter clusters    │")
    P(f"  │ Calinski-Harabasz        │  {ch:>7.2f}   │ Higher → denser clusters     │")
    P("  └──────────────────────────┴────────────┴──────────────────────────────┘")

    L()
    total = len(labels)
    P("\n  STEP 9 · FINAL SEGMENT SUMMARY\n")
    P(f"  {'Segment':<26} {'N':>5}  {'%':>5}  {'Age':>5}  {'Income':>8}  {'Spend':>7}")
    P(f"  {'─'*26} {'─'*5}  {'─'*5}  {'─'*5}  {'─'*8}  {'─'*7}")
    for ci in range(k):
        mask = labels == ci
        sub  = df[mask]
        P(f"  {seg_map[ci]:<26} {mask.sum():>5}  {mask.sum()/total*100:>4.1f}%"
          f"  {sub['Age'].mean():>5.1f}  {sub['Annual Income (k$)'].mean():>7.1f}k"
          f"  {sub['Spending Score (1-100)'].mean():>7.1f}")

    L()
    P("  ✅  DONE — results sent to browser\n")


# ── ROUTES ────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(HERE, "index.html")

@app.route("/health")
def health():
    return jsonify({"ok": True})

@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        f    = request.files["file"]
        name = f.filename.lower()
        df   = pd.read_excel(f) if name.endswith((".xlsx",".xls")) else pd.read_csv(f)
        df.columns = df.columns.str.strip()

        COLS    = ["Age","Annual Income (k$)","Spending Score (1-100)"]
        col_map = {c.lower(): c for c in df.columns}
        missing = [c for c in COLS if c.lower() not in col_map]
        if missing:
            return jsonify({"error": f"Missing columns: {missing}. Got: {df.columns.tolist()}"}), 400

        df = df[[col_map[c.lower()] for c in COLS]].copy()
        df.columns = COLS
        df = df.dropna()
        if len(df) < 6:
            return jsonify({"error": "Need at least 6 rows"}), 400

        scaler   = StandardScaler()
        X        = scaler.fit_transform(df)
        pca      = PCA(n_components=2)
        coords   = pca.fit_transform(X)
        ck, csil, k_rows = best_k(X)
        km       = KMeans(n_clusters=ck, random_state=42, n_init=10)
        labels   = km.fit_predict(X)
        seg_map, color_map, centers = assign_segments(km, scaler)

        print_pipeline(df, X, scaler, pca, km, labels,
                       seg_map, color_map, k_rows, ck, csil)

        state.update(dict(scaler=scaler, pca=pca, km=km,
                          seg_map=seg_map, color_map=color_map,
                          df=df, labels=labels))

        total    = len(df)
        segments = []
        for ci in range(ck):
            mask  = labels == ci
            sub   = df[mask]
            sname = seg_map[ci]
            emoji, color = color_map[ci]
            meta  = SEGMENTS.get(sname, SEGMENTS["Balanced Regulars"])
            segments.append({
                "id":ci, "name":sname, "emoji":emoji, "color":color,
                "tagline":meta["tagline"], "why":meta["why"],
                "actions":meta["actions"], "risk":meta["risk"],
                "opportunity":meta["opportunity"],
                "count":int(mask.sum()),
                "pct":round(float(mask.sum())/total*100, 1),
                "avg_age":round(float(sub["Age"].mean()), 1),
                "avg_income":round(float(sub["Annual Income (k$)"].mean()), 1),
                "avg_spending":round(float(sub["Spending Score (1-100)"].mean()), 1),
            })
        segments.sort(key=lambda s: s["count"], reverse=True)

        top  = max(segments, key=lambda s: s["count"])
        rev  = max(segments, key=lambda s: s["avg_income"]*s["avg_spending"])
        grow = next((s for s in segments if s["name"]=="Careful Spenders"), segments[-1])

        age_buckets = {"Under 25":0,"25–35":0,"36–45":0,"46–55":0,"55+":0}
        for a in df["Age"]:
            if   a<25: age_buckets["Under 25"]+=1
            elif a<36: age_buckets["25–35"]+=1
            elif a<46: age_buckets["36–45"]+=1
            elif a<56: age_buckets["46–55"]+=1
            else:      age_buckets["55+"]+=1

        scatter = [{"x":float(r[0]),"y":float(r[1]),"s":int(l)}
                   for r,l in zip(df[["Annual Income (k$)","Spending Score (1-100)"]].values, labels)]

        return jsonify({
            "segments":segments, "total":total,
            "best_k":ck, "best_sil":csil, "k_rows":k_rows,
            "seg_map":{str(k):v for k,v in seg_map.items()},
            "scatter":scatter, "age_buckets":age_buckets,
            "insights":[
                f"**{top['name']}** is your largest group at {top['pct']}% of shoppers — build your core mall experience around them.",
                f"**{rev['name']}** generate the most revenue per visit — their satisfaction should be your top priority.",
                f"**{grow['name']}** are your biggest untapped opportunity — the right campaign could significantly grow their spend.",
                f"The data naturally splits into **{ck} distinct customer groups** — that's the statistically optimal number for your dataset.",
            ],
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/predict", methods=["POST"])
def predict():
    if not state:
        return jsonify({"error":"Run analysis first"}), 400
    d     = request.json
    X     = state["scaler"].transform([[d["age"], d["income"], d["spending"]]])
    ci    = int(state["km"].predict(X)[0])
    sname = state["seg_map"][ci]
    emoji, color = state["color_map"][ci]
    meta  = SEGMENTS.get(sname, SEGMENTS["Balanced Regulars"])
    P(f"\n  🔍  PREDICT  age={d['age']}  income={d['income']}  spending={d['spending']}")
    P(f"      → Cluster {ci} → {sname}\n")
    return jsonify({"name":sname,"emoji":emoji,"color":color,
                    "tagline":meta["tagline"],"why":meta["why"],
                    "actions":meta["actions"],"opportunity":meta["opportunity"]})


@app.route("/export")
def export():
    if not state:
        return jsonify({"error":"No data"}), 400
    df = state["df"].copy()
    df["Segment"] = [state["seg_map"][l] for l in state["labels"]]
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    b64 = base64.b64encode(buf.getvalue().encode()).decode()
    return jsonify({"data":b64,"filename":"customer_segments.csv"})


if __name__ == "__main__":
    P("\n  🏬  ShopIQ — Mall Customer Intelligence")
    P(f"  Open → http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)