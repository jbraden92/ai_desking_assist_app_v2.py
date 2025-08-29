import streamlit as st
import pandas as pd
import numpy as np
import re

st.set_page_config(page_title="AI Desking Assistant", layout="wide")

# ---------- helpers ----------
def _norm(s): return re.sub(r'[^a-z0-9]+','',str(s).lower())

def _map_cols(df):
    colmap = { _norm(c): c for c in df.columns }
    def pick(*names):
        for n in names:
            k=_norm(n)
            if k in colmap: return colmap[k]
            for kk,orig in colmap.items():
                if k in kk or kk in k: return orig
        return None
    m = {
        "StockNumber": pick("StockNumber","Stock #","Stock","stk","vin"),
        "Year": pick("Year","yr","model year"),
        "Make": pick("Make"),
        "Model": pick("Model"),
        "Style": pick("Style","Trim","Series","Body"),
        "Mileage": pick("Mileage","Miles","Odometer"),
        "Total Cost": pick("Total Cost","Cost","Dealer Cost","acq cost"),
        "NADATSimInv": pick("NADATSimInv","nada trade","nada trade-in"),
        "KBBLSimInv": pick("KBBLSimInv","kbb lending","kbb (lending)","kbb lend"),
        "BBWhSaleClean": pick("BBWhSaleClean","black book","bb wholesale clean")
    }
    out = pd.DataFrame()
    for std,src in m.items():
        out[std] = df[src] if src in df.columns else pd.NA
    return out

def _book(row):
    for c in ("KBBLSimInv","NADATSimInv","BBWhSaleClean"):
        try:
            v = float(row[c])
            if np.isfinite(v) and v>0: return v
        except: pass
    return np.nan

def _lender(score, income, job_mo, repos, has_dl, gig):
    has_dl = (has_dl=="Yes")
    gig = (gig=="Yes")
    if gig:
        if not has_dl: return "Westlake Financial"
        if score>=560 and income>=1800: return "Santander Consumer"
        if score>=540 and income>=1600: return "United Auto Credit"
        if score>=540 and income>=1600: return "Exeter"
        return "CAC"
    if repos>1: return "Westlake Financial"
    if score>=700 and repos==0: return "Ally"
    if score>=680 and repos==0: return "Truist"
    if score>=660 and repos==0: return "Kemba CU"
    if score>=620 and income>=2000 and repos==0: return "GLS"
    if score>=600 and repos==0: return "AmeriCredit/GMF"
    if not has_dl: return "Gateway (Select+)" if score>=520 else "Westlake Financial"
    if score>=590 and income>=1800 and job_mo>=3 and repos<=1: return "Gateway (Select)"
    if score>=540 and income>=1700 and job_mo>=6: return "Flagship Credit (Nickel/Core)"
    if score>=540 and income>=1800 and job_mo>=12 and repos==0: return "CPS (Alpha/Super Alpha)"
    if score>=520 and income>=1500: return "Exeter"
    return "CAC"

def _params(l):
    l=l.lower()
    if "ally" in l: return 9.99,1.20,72
    if "truist" in l: return 9.49,1.20,72
    if "kemba" in l: return 8.99,1.40,72
    if "gls" in l: return 19.95,1.30,72
    if "americredit" in l or "gmf" in l: return 18.99,1.25,72
    if "select+" in l: return 22.95,1.35,72
    if "gateway" in l: return 22.95,1.35,72
    if "flagship" in l: return 24.99,1.38,72
    if "cps" in l: return 21.99,1.25,72
    if "exeter" in l: return 23.99,1.30,72
    if "cac" in l: return 24.99,1.20,72
    if "westlake" in l: return 24.99,1.50,72
    if "santander" in l: return 22.99,1.30,72
    if "united auto" in l: return 23.99,1.35,72
    return 24.99,1.30,72

def _pmt(apr, n, pv):
    r=(apr/100)/12
    if r<=0 or n<=0 or pv<=0: return 0.0
    return -(pv*r)/(1-(1+r)**(-n))

def _desk(inv_df, lender, down, doc, trade, add_warr, add_gap, others, min_year):
    inv = inv_df.copy()
    for c in ["Year","Total Cost","KBBLSimInv","NADATSimInv","BBWhSaleClean"]:
        inv[c] = pd.to_numeric(inv[c], errors="coerce")
    inv = inv[inv["Year"].fillna(0) >= min_year].copy()
    inv["Book"] = inv.apply(_book, axis=1)
    inv["Spread"] = inv["Book"] - inv["Total Cost"]
    inv = inv.replace([np.inf,-np.inf],np.nan).dropna(subset=["Spread","Book","Total Cost"])
    if inv.empty: return None, None

    best = inv.sort_values("Spread", ascending=False).iloc[0].to_dict()
    apr, ltv, term = _params(lender)
    book = float(best["Book"]); cost = float(best["Total Cost"])
    target_gross = max(1000.0, 0.6*(book - cost))
    price = min(book*ltv, cost + target_gross)
    warr = 895.0 if add_warr=="Yes" else 0.0
    gap = 707.0 if add_gap=="Yes" else 0.0
    af = price - (trade or 0) - (down or 0) + (doc or 0) + warr + gap + (others or 0)
    pmt = _pmt(apr, term, af)

    result = {
        "Lender": lender,
        "Stock": best.get("StockNumber",""),
        "Vehicle": f"{int(best['Year']) if pd.notnull(best['Year']) else ''} {best.get('Make','')} {best.get('Model','')} {best.get('Style','')}".strip(),
        "Book": round(book,0),
        "Cost": round(cost,0),
        "Sale Price": round(price,0),
        "Trade Allow": round(trade or 0,0),
        "Down": round(down or 0,0),
        "Doc": round(doc or 0,0),
        "Warranty": round(warr,0),
        "GAP": round(gap,0),
        "Other": round(others or 0,0),
        "AF": round(af,0),
        "APR": apr,
        "Term": term,
        "Est Payment": round(pmt,0),
    }
    return result, inv.sort_values("Spread", ascending=False)

def _parse_snippet(text):
    f = {"score":560,"income":2000,"job_mo":6,"repos":0,"dl":"Yes","down":0,"gig":"No","trade":0}
    m=re.search(r'(score|fico)\D{0,6}(\d{3})',text,re.I);   f["score"]=int(m.group(2)) if m else f["score"]
    m=re.search(r'(income|makes|bring).{0,6}\$?([\d,]+)',text,re.I);  f["income"]=int(m.group(2).replace(',','')) if m else f["income"]
    m=re.search(r'(job|employment).{0,10}?(\d+)\s*(year|yr|years|yrs)',text,re.I)
    if m: f["job_mo"]=int(m.group(2))*12
    else:
        m=re.search(r'(job|employment).{0,10}?(\d+)\s*(month|mo|months)',text,re.I)
        if m: f["job_mo"]=int(m.group(2))
    m=re.search(r'(\d+)\s*repo',text,re.I);  f["repos"]=int(m.group(1)) if m else f["repos"]
    if re.search(r'no repo',text,re.I): f["repos"]=0
    m=re.search(r'(down|dp|cash down).{0,6}\$?([\d,]+)',text,re.I);  f["down"]=int(m.group(2).replace(',','')) if m else f["down"]
    f["dl"]="No" if re.search(r'no dl|no driver',text,re.I) else ("Yes" if re.search(r'dl|driver',text,re.I) else f["dl"])
    f["gig"]="Yes" if re.search(r'gig|doordash|uber|lyft',text,re.I) else f["gig"]
    m=re.search(r'(trade|equity).{0,10}?(-?\$?\s*[\d,]+)',text,re.I)
    if m:
        num=re.sub(r'[^\d\-]','',m.group(2))
        try: f["trade"]=int(num)
        except: pass
    return f

# ---------- UI ----------
st.title("🚗 AI Desking Assistant")

st.sidebar.header("Inventory Upload")
inv_file = st.sidebar.file_uploader("Upload XLS/XLSX/CSV", type=["xls","xlsx","csv"])

# example inventory fallback
if inv_file:
    try:
        if inv_file.name.lower().endswith(".csv"):
            df_raw = pd.read_csv(inv_file)
        else:
            df_raw = pd.read_excel(inv_file)
    except Exception as e:
        st.sidebar.error(f"Could not read file: {e}")
        df_raw = None
else:
    st.sidebar.caption("No file uploaded — using example inventory.")
    df_raw = pd.DataFrame([
        {"StockNumber":"STK1021","Year":2018,"Make":"Ford","Model":"Fusion","Style":"SE","Mileage":72000,"Total Cost":9300,"NADATSimInv":10250,"KBBLSimInv":10600,"BBWhSaleClean":9900},
        {"StockNumber":"STK1032","Year":2017,"Make":"Chevrolet","Model":"Equinox","Style":"LT","Mileage":86500,"Total Cost":8400,"NADATSimInv":9500,"KBBLSimInv":9800,"BBWhSaleClean":9000},
        {"StockNumber":"STK1044","Year":2019,"Make":"Nissan","Model":"Sentra","Style":"SV","Mileage":58500,"Total Cost":8700,"NADATSimInv":9900,"KBBLSimInv":10300,"BBWhSaleClean":9500},
        {"StockNumber":"STK1066","Year":2018,"Make":"Hyundai","Model":"Sonata","Style":"SE","Mileage":69000,"Total Cost":9100,"NADATSimInv":10200,"KBBLSimInv":10500,"BBWhSaleClean":9800},
        {"StockNumber":"STK1088","Year":2019,"Make":"Chevrolet","Model":"Trax","Style":"LT AWD","Mileage":73500,"Total Cost":9800,"NADATSimInv":11200,"KBBLSimInv":11600,"BBWhSaleClean":11000},
    ])

df = _map_cols(df_raw) if df_raw is not None else None

tabs = st.tabs(["🧠 AI Assistant","✍️ Manual Inputs","📊 Results","📦 Inventory"])
# ---- AI
with tabs[0]:
    st.subheader("Paste a deal snippet")
    st.caption("Example: 'score 585, income 2800/mo, 8 months on job, 1 repo, $800 down, has DL, trade 500, no gig'")
    txt = st.text_area("Deal snippet", height=140)
    doc = st.number_input("Doc Fee", min_value=0, value=387, step=1)
    min_year = st.number_input("Min Model Year", 2000, 2025, 2015, 1)
    if st.button("Analyze & Desk"):
        if df is None or df.empty:
            st.error("Upload inventory first.")
        else:
            f=_parse_snippet(txt or "")
            lender=_lender(f["score"],f["income"],f["job_mo"],f["repos"],f["dl"],f["gig"])
            res, inv_sorted = _desk(df, lender, f["down"], doc, f["trade"], "No", "No", 0, min_year)
            if not res:
                st.error("No qualifying units with current filters.")
            else:
                st.session_state["res"]=res; st.session_state["inv"]=inv_sorted
                st.success("Desk built – see below.")
                st.write(f"**Parsed:** score {f['score']}, income ${f['income']}, job {f['job_mo']} mo, repos {f['repos']}, DL {f['dl']}, down ${f['down']}, gig {f['gig']}, trade ${f['trade']}")
                st.write(f"**Lender:** {res['Lender']}  |  **Vehicle:** {res['Vehicle']} (Book ${res['Book']:,.0f})")
                st.table(pd.DataFrame([
                    ("Selling Price",res["Sale Price"]),("Trade Allow",res["Trade Allow"]),
                    ("Down",res["Down"]),("Doc",res["Doc"]),("Warranty",res["Warranty"]),
                    ("GAP",res["GAP"]),("Other",res["Other"]),("Amount Financed",res["AF"]),
                    ("Term (mo)",res["Term"]),("APR %",res["APR"]),("Est Payment",res["Est Payment"])
                ], columns=["Line Item","Amount"]))

# ---- Manual
with tabs[1]:
    c1,c2,c3=st.columns(3)
    with c1:
        score=st.number_input("Credit Score",300,850,572,1)
        job=st.number_input("Job Time (Months)",0,240,132,1)
        repos=st.number_input("Repos",0,5,0,1)
    with c2:
        income=st.number_input("Monthly Income",0,20000,2300,50)
        dl=st.selectbox("Driver's License",["Yes","No"],0)
        gig=st.selectbox("Gig Income",["No","Yes"],0)
    with c3:
        down=st.number_input("Down Payment",0,20000,500,100)
        trade=st.number_input("Trade Allowance",min_value=0,value=0,step=100)
        min_year2=st.number_input("Min Model Year ",2000,2025,2015,1)

    st.subheader("Add-ons & Fees")
    d1,d2,d3,d4=st.columns(4)
    with d1: warr=st.selectbox("Add Warranty?",["No","Yes"],0)
    with d2: gap=st.selectbox("Add GAP?",["No","Yes"],0)
    with d3: other=st.number_input("Other Products",0,20000,0,50)
    with d4: doc2=st.number_input("Doc Fee",0,2000,387,1)

    if st.button("Build Desk (Manual)"):
        if df is None or df.empty: st.error("Upload inventory first.")
        else:
            lender=_lender(score,income,job,repos,dl,gig)
            res, inv_sorted = _desk(df,lender,down,doc2,trade,warr,gap,other,min_year2)
            if not res: st.error("No qualifying units.")
            else:
                st.session_state["res"]=res; st.session_state["inv"]=inv_sorted
                st.success("Desk built – see Results tab.")

# ---- Results
with tabs[2]:
    st.subheader("Results")
    res=st.session_state.get("res"); inv_sorted=st.session_state.get("inv")
    if not res: st.info("Run AI Assistant or Manual first.")
    else:
        left,right = st.columns([1.1,1])
        with left:
            st.markdown("### 📌 Recommended")
            st.write(f"**Lender:** {res['Lender']}")
            st.write(f"**Vehicle:** {res['Vehicle']}  (Book ${res['Book']:,.0f})")
            st.markdown("### 🧾 Promax-style structure")
            st.table(pd.DataFrame([
                ("Selling Price",res["Sale Price"]),("Trade Allow",res["Trade Allow"]),
                ("Down",res["Down"]),("Doc",res["Doc"]),("Warranty",res["Warranty"]),
                ("GAP",res["GAP"]),("Other",res["Other"]),("Amount Financed",res["AF"]),
                ("Term (mo)",res["Term"]),("APR %",res["APR"]),("Est Payment",res["Est Payment"])
            ], columns=["Line Item","Amount"]))
        with right:
            st.markdown("### 🔝 Top Spread Units (Book−Cost)")
            if inv_sorted is not None:
                show=inv_sorted.copy()
                show["Spread"]=show["Book"].astype(float)-show["Total Cost"].astype(float)
                cols=["Year","Make","Model","Style","KBBLSimInv","NADATSimInv","Total Cost","Spread","StockNumber"]
                st.dataframe(show[cols].head(20), use_container_width=True)
            else:
                st.info("No inventory table yet.")

# ---- Inventory
with tabs[3]:
    st.subheader("Inventory Preview")
    if df is None or df.empty: st.info("Upload inventory in sidebar.")
    else: st.dataframe(df.head(100), use_container_width=True)
