"""
FDIA Detection — Full Custom Data Predictor  (EE-327)
Supports: Voltage · Current · Phase Angle · P / Q
Modes: --manual  |  --csv <file>  |  --template  |  interactive menu
"""
import os, sys, argparse
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib, warnings
warnings.filterwarnings("ignore")

MODELS_DIR="models"; RESULTS_DIR="results"
os.makedirs(RESULTS_DIR, exist_ok=True)

G="\033[92m"; R="\033[91m"; Y="\033[93m"; C="\033[96m"; B="\033[1m"; RST="\033[0m"
BANNER=f"\n{C}{B}╔══════════════════════════════════════════════════════════╗\n║   FDIA Detector — Smart Grid Cyber Attack Checker        ║\n║   Supports: Voltage · Current · Phase Angle · P / Q      ║\n║   EE-327  |  3rd Year Electrical Engineering             ║\n╚══════════════════════════════════════════════════════════╝{RST}\n"

MEAS_PROMPTS={"V":("Voltage magnitude","pu",1.00),"Ang":("Phase angle","degrees",0.00),
              "I":("Current magnitude","pu",None),"P":("Active power","MW/pu",None),
              "Q":("Reactive power","MVAR/pu",None)}

PLACEHOLDER = "__FDIA_PLACEHOLDER__"

# ─── load model ──────────────────────────────────────────────
def load_artifacts():
    for p in [f"{MODELS_DIR}/best_model.pkl",f"{MODELS_DIR}/scaler.pkl"]:
        if not os.path.exists(p):
            sys.exit(f"\n{R}[ERROR]{RST} '{p}' not found. Run python train.py first.\n")
    model=joblib.load(f"{MODELS_DIR}/best_model.pkl")
    scaler=joblib.load(f"{MODELS_DIR}/scaler.pkl")
    info=joblib.load(f"{MODELS_DIR}/best_model_info.pkl") if os.path.exists(f"{MODELS_DIR}/best_model_info.pkl") else {}
    print(f"  {G}✓{RST} Model : {B}{info.get('name','Model')}{RST}  |  Train accuracy: {B}{info.get('accuracy',0)*100:.2f}%{RST}\n")
    return model, scaler, info.get("name","Model")

# ─── feature alignment ───────────────────────────────────────
def _dv(P,Q,I=None):
    if I is not None and I!=0: return float(np.clip(np.sqrt(P**2+Q**2)/(I+1e-9),0.80,1.20))
    return float(np.clip(1.0+0.1*P-0.1*Q,0.80,1.20))

def _da(P,Q): return float(np.clip(np.degrees(np.arctan2(Q,P+1e-9))*15/180,-15,15))

def align_to_65(user_df):
    n=len(user_df)
    cols={c.lower():c for c in user_df.columns}
    def get(pfx,bus): return cols.get(f"{pfx}_bus_{bus}")
    bus_ids=set()
    for lc in cols:
        for pfx in ("v","ang","i","p","q"):
            if lc.startswith(f"{pfx}_bus_"):
                try: bus_ids.add(int(lc.split("_")[-1]))
                except: pass
    bus_ids=sorted(bus_ids) if bus_ids else [1]
    V=np.ones((n,30)); ANG=np.zeros((n,30))
    for slot in range(1,31):
        ub=bus_ids[(slot-1)%len(bus_ids)]
        cv=get("v",ub); ci=get("i",ub); cp=get("p",ub); cq=get("q",ub); ca=get("ang",ub)
        P_=user_df[cp].values.astype(float) if cp else np.zeros(n)
        Q_=user_df[cq].values.astype(float) if cq else np.zeros(n)
        I_=user_df[ci].values.astype(float) if ci else None
        if cv:   V[:,slot-1]=user_df[cv].values.astype(float)
        elif ci and (cp or cq): V[:,slot-1]=[_dv(p,q,i) for p,q,i in zip(P_,Q_,I_)]
        elif cp or cq: V[:,slot-1]=[_dv(p,q) for p,q in zip(P_,Q_)]
        if ca:   ANG[:,slot-1]=user_df[ca].values.astype(float)
        elif cp or cq: ANG[:,slot-1]=[_da(p,q) for p,q in zip(P_,Q_)]
    mv=V.mean(1,keepdims=True); sv=V.std(1,keepdims=True)
    xv=V.max(1,keepdims=True);  nv=V.min(1,keepdims=True)
    return np.hstack([V,ANG,mv,sv,xv,nv,xv-nv]).astype(float)

def predict_from_df(model,scaler,df):
    Xs=scaler.transform(align_to_65(df))
    return model.predict(Xs), model.predict_proba(Xs)[:,1]

def result_label(pred,prob):
    if pred==0: return f"{G}{B}✅  NORMAL OPERATION{RST}  (confidence {(1-prob)*100:.1f}%)"
    sev="HIGH" if prob>0.85 else "MEDIUM" if prob>0.60 else "LOW"
    col=R if prob>0.85 else Y
    return f"{col}{B}⚠  FDIA ATTACK DETECTED{RST}  (confidence {prob*100:.1f}%  |  severity {sev})"

# ─── manual mode ─────────────────────────────────────────────
def manual_entry_mode(model,scaler):
    print(f"\n{C}{B}── MANUAL ENTRY MODE ──{RST}")
    print("Select which measurements you have:\n")
    meas=[]
    for key,(name,unit,_) in MEAS_PROMPTS.items():
        if input(f"  {B}{name}{RST} ({unit})? [y/N]: ").strip().lower() in ("y","yes"):
            meas.append(key)
    if not meas: print(f"\n{Y}Nothing selected.{RST}\n"); return
    n_str=input(f"\nHow many buses? [default 5]: ").strip()
    n_buses=int(n_str) if n_str.isdigit() else 5
    samples=[]; s=1
    while True:
        print(f"\n{B}{'═'*46}  Sample {s}  {'═'*5}{RST}")
        row={}
        for b in range(1,n_buses+1):
            print(f"  {C}Bus {b}{RST}")
            for key in meas:
                name,unit,default=MEAS_PROMPTS[key]
                hint=f"default {default}" if default is not None else "optional — Enter to skip"
                raw=input(f"    {name} ({unit}) [{hint}]: ").strip()
                if raw:
                    try: row[f"{key}_bus_{b}"]=float(raw)
                    except: row[f"{key}_bus_{b}"]=default if default is not None else 0.0
                elif default is not None:
                    row[f"{key}_bus_{b}"]=default
        samples.append(row)
        if input(f"\n{Y}Add another sample? [y/N]: {RST}").strip().lower() not in ("y","yes"): break
        s+=1
    df=pd.DataFrame(samples).fillna(0.0)
    y_pred,y_prob=predict_from_df(model,scaler,df)
    print(f"\n{'═'*60}\n{B}  RESULTS{RST}\n{'═'*60}")
    for i,(pred,prob) in enumerate(zip(y_pred,y_prob)):
        print(f"\n  Sample {i+1}:  {result_label(pred,prob)}")
        print(f"  Attack probability: {prob*100:.2f}%")
        _bus_table(df.iloc[i],meas,n_buses)
    _save_and_plot(df,y_pred,y_prob,"manual_entry")

def _bus_table(row,meas,n_buses):
    hdr="  "+f"{'Bus':<5}"+"".join(f"  {MEAS_PROMPTS[k][0][:9]:<11}" for k in meas)
    print(hdr); print("  "+"─"*(5+13*len(meas)))
    for b in range(1,n_buses+1):
        line=f"  {b:<5}"
        for key in meas:
            val=row.get(f"{key}_bus_{b}","—")
            line+=f"  {f'{val:.4f}' if isinstance(val,float) else str(val):<11}"
        print(line)

# ─── CSV mode ────────────────────────────────────────────────
def csv_prediction_mode(model,scaler,csv_path):
    print(f"\n{C}{B}── CSV PREDICTION MODE ──{RST}")
    if not os.path.exists(csv_path): sys.exit(f"\n{R}[ERROR]{RST} Not found: {csv_path}\n")
    df=pd.read_csv(csv_path)
    print(f"  File  : {csv_path}  |  Shape: {df.shape[0]} × {df.shape[1]}")
    found=[lbl for pfx,lbl in [("v_bus_","Voltage"),("ang_bus_","Angle"),("i_bus_","Current"),
                                ("p_bus_","Active Power"),("q_bus_","Reactive Power")]
           if any(c.lower().startswith(pfx) for c in df.columns)]
    print(f"  Types : {G}{', '.join(found) or 'none — defaults used'}{RST}\n")
    has_lbl="label" in df.columns
    y_true=df["label"].values.astype(int) if has_lbl else None
    df_feat=df.drop(columns=["label"]) if has_lbl else df.copy()
    y_pred,y_prob=predict_from_df(model,scaler,df_feat)
    print(f"{'═'*72}\n{B}  PREDICTIONS — {os.path.basename(csv_path)}{RST}\n{'═'*72}")
    print(f"  {'#':<5} {'Result':<50} {'Atk%':>6}  {'':>4}")
    print(f"  {'─'*70}")
    for i,(pred,prob) in enumerate(zip(y_pred,y_prob)):
        st=f"{G}✅ NORMAL{RST}        " if pred==0 else f"{R}⚠  FDIA ATTACK{RST}"
        chk=f"  {G}✓{RST}" if (y_true is not None and pred==y_true[i]) else (f"  {R}✗{RST}" if y_true is not None else "")
        print(f"  {i+1:<5} {st:<60} {prob*100:>5.1f}%{chk}")
    na=(y_pred==1).sum(); nn=(y_pred==0).sum()
    print(f"\n{'─'*72}")
    print(f"  Total: {len(y_pred)}  |  {G}Normal: {nn} ({nn/len(y_pred)*100:.1f}%){RST}  |  {R}Attack: {na} ({na/len(y_pred)*100:.1f}%){RST}")
    if y_true is not None:
        from sklearn.metrics import accuracy_score,classification_report
        acc=accuracy_score(y_true,y_pred)
        print(f"\n  {B}✅ Accuracy: {acc*100:.2f}%{RST}")
        print(classification_report(y_true,y_pred,target_names=["Normal","Attack"]))
    _save_and_plot(df_feat,y_pred,y_prob,os.path.splitext(os.path.basename(csv_path))[0],y_true)

# ─── save + dashboard ─────────────────────────────────────────
def _save_and_plot(df_feat,y_pred,y_prob,tag,y_true=None):
    out=pd.DataFrame({"predicted_label":y_pred,
                      "prediction":["Normal" if p==0 else "FDIA Attack" for p in y_pred],
                      "attack_prob_%":np.round(y_prob*100,2)})
    if y_true is not None:
        out["true_label"]=y_true; out["correct"]=(y_pred==y_true)
    csv_out=os.path.join(RESULTS_DIR,f"predictions_{tag}.csv")
    out.to_csv(csv_out,index=False)
    print(f"\n  {G}Predictions CSV →{RST} {csv_out}")
    _dashboard(df_feat,y_pred,y_prob,tag,y_true)

def _dashboard(df_feat,y_pred,y_prob,tag,y_true=None):
    n=len(y_pred); colors=["#e74c3c" if p==1 else "#3498db" for p in y_pred]
    fig=plt.figure(figsize=(18,11))
    fig.suptitle("FDIA Detection Dashboard — Custom Data\nEE-327 Smart Grid Cyber Security",
                 fontsize=14,fontweight="bold",y=0.99)

    # Panel 1 — probability bar
    ax1=fig.add_subplot(2,3,(1,2))
    bars=ax1.bar(range(n),y_prob*100,color=colors,edgecolor="white",linewidth=0.5)
    ax1.axhline(50,color="orange",linestyle="--",lw=1.5,label="Decision boundary (50%)")
    ax1.set_xlabel("Sample Index",fontsize=11); ax1.set_ylabel("Attack Probability (%)",fontsize=11)
    ax1.set_title("Attack Probability per Sample\nBlue=Normal  |  Red=FDIA Attack",fontsize=11,fontweight="bold")
    ax1.set_ylim(0,120); ax1.legend(fontsize=9); ax1.grid(axis="y",alpha=0.3)
    fs=max(6,min(9,70//n))
    for bar,prob in zip(bars,y_prob):
        ax1.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1.5,
                 f"{prob*100:.0f}%",ha="center",va="bottom",fontsize=fs,fontweight="bold",
                 color="#c0392b" if prob>0.5 else "#2980b9")

    # Panel 2 — pie
    ax2=fig.add_subplot(2,3,3)
    na=(y_pred==1).sum(); nn=(y_pred==0).sum()
    if na>0 and nn>0:
        ax2.pie([nn,na],labels=["Normal","FDIA Attack"],colors=["#3498db","#e74c3c"],
                autopct="%1.1f%%",startangle=140,textprops={"fontsize":11})
    else:
        msg,col=("All Normal ✅","#3498db") if na==0 else ("All Attacks! ⚠","#e74c3c")
        ax2.text(0.5,0.5,msg,ha="center",va="center",fontsize=14,color=col,
                 fontweight="bold",transform=ax2.transAxes)
    ax2.set_title("Classification Split",fontsize=11,fontweight="bold")

    # Panel 3 — voltage profile
    ax3=fig.add_subplot(2,3,4)
    vc=sorted([c for c in df_feat.columns if c.lower().startswith("v_bus_")],key=lambda x:int(x.split("_")[-1]))
    if vc:
        for i,pred in enumerate(y_pred):
            ax3.plot(range(1,len(vc)+1),df_feat[vc].iloc[i].values.astype(float),"o-",
                     color="#e74c3c" if pred==1 else "#3498db",alpha=0.65,lw=1.4,ms=4)
        ax3.axhline(0.95,color="#e67e22",linestyle="--",lw=1,label="0.95 pu")
        ax3.axhline(1.05,color="#e67e22",linestyle="--",lw=1,label="1.05 pu")
        ax3.set_xlabel("Bus #",fontsize=10); ax3.set_ylabel("Voltage (pu)",fontsize=10)
        ax3.set_title("Voltage Profile\nBlue=Normal  Red=Attack",fontsize=11,fontweight="bold")
        ax3.legend(fontsize=8); ax3.grid(alpha=0.3)
    else:
        ax3.text(0.5,0.5,"No V_bus columns\nin data",ha="center",va="center",
                 fontsize=12,color="gray",transform=ax3.transAxes)
        ax3.set_title("Voltage Profile",fontsize=11)

    # Panel 4 — current / P profile
    ax4=fig.add_subplot(2,3,5)
    ic=sorted([c for c in df_feat.columns if c.lower().startswith("i_bus_")],key=lambda x:int(x.split("_")[-1]))
    pc=sorted([c for c in df_feat.columns if c.lower().startswith("p_bus_")],key=lambda x:int(x.split("_")[-1]))
    uc,yl=(ic,"Current (pu)") if ic else (pc,"Active Power (pu/MW)") if pc else ([],None)
    if uc:
        for i,pred in enumerate(y_pred):
            ax4.plot(range(1,len(uc)+1),df_feat[uc].iloc[i].values.astype(float),"s-",
                     color="#e74c3c" if pred==1 else "#2ecc71",alpha=0.65,lw=1.4,ms=4)
        ax4.set_xlabel("Bus #",fontsize=10); ax4.set_ylabel(yl,fontsize=10)
        ax4.set_title(f"{yl} Profile\nGreen=Normal  Red=Attack",fontsize=11,fontweight="bold")
        ax4.grid(alpha=0.3)
    else:
        ax4.text(0.5,0.5,"No I_bus / P_bus\ncolumns in data",ha="center",va="center",
                 fontsize=12,color="gray",transform=ax4.transAxes)
        ax4.set_title("Current / Power Profile",fontsize=11)

    # Panel 5 — metrics or hint
    ax5=fig.add_subplot(2,3,6)
    if y_true is not None:
        from sklearn.metrics import accuracy_score,confusion_matrix
        acc=accuracy_score(y_true,y_pred)
        cm=confusion_matrix(y_true,y_pred)
        tn,fp,fn,tp=cm.ravel() if cm.size==4 else (0,0,0,0)
        prec=tp/(tp+fp) if (tp+fp)>0 else 0
        rec =tp/(tp+fn) if (tp+fn)>0 else 0
        f1  =2*prec*rec/(prec+rec) if (prec+rec)>0 else 0
        mb=ax5.bar(["Accuracy","Precision","Recall","F1-Score"],
                   [v*100 for v in [acc,prec,rec,f1]],
                   color=["#3498db","#2ecc71","#e67e22","#9b59b6"],edgecolor="white")
        for bar,v in zip(mb,[acc,prec,rec,f1]):
            ax5.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.5,
                     f"{v*100:.1f}%",ha="center",va="bottom",fontsize=11,fontweight="bold")
        ax5.set_ylim(0,120); ax5.set_ylabel("Score (%)",fontsize=10)
        ax5.set_title("Performance Metrics",fontsize=11,fontweight="bold")
        ax5.grid(axis="y",alpha=0.3); ax5.tick_params(axis="x",labelsize=9)
    else:
        ax5.axis("off")
        ax5.text(0.5,0.5,"Add a 'label' column\nto your CSV to see\nAccuracy · Precision\nRecall · F1-Score\nhere",
                 ha="center",va="center",fontsize=12,transform=ax5.transAxes,
                 color="#7f8c8d",style="italic",linespacing=1.8)
        ax5.set_title("Performance Metrics",fontsize=11,fontweight="bold")

    plt.tight_layout(rect=[0,0,1,0.97])
    out=os.path.join(RESULTS_DIR,f"dashboard_{tag}.png")
    plt.savefig(out,dpi=150,bbox_inches="tight"); plt.close()
    print(f"  {G}Dashboard saved →{RST} {out}\n")

# ─── template ─────────────────────────────────────────────────
def generate_template(path="data/my_readings_template.csv"):
    os.makedirs("data",exist_ok=True); np.random.seed(7)
    rows=[]
    for lbl,sign in [(0,0),(1,1)]:
        for _ in range(6):
            row={}
            for b in range(1,6):
                row[f"V_bus_{b}"]  =round(float(np.random.normal(1.00,0.01))+sign*np.random.uniform(0.06,0.15),4)
                row[f"Ang_bus_{b}"]=round(float(np.random.normal(0.0,0.4))  +sign*np.random.uniform(3.0,8.0),  3)
                row[f"I_bus_{b}"]  =round(float(np.random.normal(0.88,0.04))+sign*np.random.uniform(0.20,0.50),4)
                row[f"P_bus_{b}"]  =round(float(np.random.normal(0.90,0.05))+sign*np.random.uniform(0.15,0.40),4)
                row[f"Q_bus_{b}"]  =round(float(np.random.normal(0.30,0.03))+sign*np.random.uniform(0.10,0.25),4)
            row["label"]=lbl; rows.append(row)
    pd.DataFrame(rows).to_csv(path,index=False)
    print(f"\n  {G}✓{RST} Template → {B}{path}{RST}")
    print(f"""
  {B}Column Guide:{RST}
  ┌──────────────────┬─────────────────────┬──────────────┐
  │ Column name      │ Measurement         │ Unit         │
  ├──────────────────┼─────────────────────┼──────────────┤
  │ V_bus_1 … N      │ Voltage magnitude   │ per-unit     │
  │ Ang_bus_1 … N    │ Phase angle         │ degrees      │
  │ I_bus_1 … N      │ Current magnitude   │ per-unit     │
  │ P_bus_1 … N      │ Active power        │ MW or pu     │
  │ Q_bus_1 … N      │ Reactive power      │ MVAR or pu   │
  │ label            │ 0=Normal 1=Attack   │ optional     │
  └──────────────────┴─────────────────────┴──────────────┘

  {Y}Tips:{RST}
  • Only include columns for measurements you actually have
  • Mix and match — e.g. V + I only, or P + Q only
  • If no Ang columns, angles are auto-derived from P & Q
  • If no V columns, voltages are auto-derived from P, Q, I
  • Remove 'label' column for unlabelled predictions
""")
    return path

# ─── menu ─────────────────────────────────────────────────────
def interactive_menu(model,scaler):
    print(BANNER)
    print(f"{B}  Choose an option:{RST}\n")
    print(f"  {C}[1]{RST}  Manual entry  — type values bus-by-bus")
    print(f"  {C}[2]{RST}  CSV file      — bulk predict from .csv")
    print(f"  {C}[3]{RST}  Generate template CSV")
    print(f"  {C}[4]{RST}  Exit\n")
    ch=input("  Choice: ").strip()
    if ch=="1":   manual_entry_mode(model,scaler)
    elif ch=="2": csv_prediction_mode(model,scaler,input("  CSV path: ").strip())
    elif ch=="3": generate_template()
    else:         print("  Bye!\n")

# ─── main ─────────────────────────────────────────────────────
def main():
    parser=argparse.ArgumentParser(description="FDIA Full Custom Predictor")
    parser.add_argument("--csv",type=str,default=None,help="Path to CSV file")
    parser.add_argument("--manual",action="store_true",help="Interactive bus-by-bus entry")
    parser.add_argument("--template",action="store_true",help="Generate template CSV")
    args=parser.parse_args()
    print(BANNER)
    model,scaler,_=load_artifacts()
    if args.template:   generate_template()
    elif args.manual:   manual_entry_mode(model,scaler)
    elif args.csv:      csv_prediction_mode(model,scaler,args.csv)
    else:               interactive_menu(model,scaler)

if __name__=="__main__":
    main()
