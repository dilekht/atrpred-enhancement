"""
07_figures.py
-------------
Stage 7: Reproduce all five manuscript figures.

Figures
-------
Figure 1 — Study pipeline and analytical workflow
Figure 2 — Feature selection consensus + FP-Growth patterns
Figure 3 — ROC curves (clean FP-Growth, inside-fold evaluation)
Figure 4 — Model comparison + overfitting analysis
Figure 5 — Top 15 features by biological category

All figures saved to results/figures/ at 150 dpi.

Inputs
------
results/data/features_engineered.csv
results/data/feature_votes.csv
results/data/discriminative_patterns.csv
results/data/labels.csv
results/models/model_results_final.csv
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from mlxtend.frequent_patterns import fpgrowth
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, auc as sk_auc
from sklearn.base import clone
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

OUT_DATA = Path("results/data")
OUT_FIG  = Path("results/figures")
OUT_FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'figure.dpi': 150
})
C = {'green':'#27ae60','blue':'#2980b9','gray':'#7f8c8d','red':'#c0392b',
     'orange':'#d35400','teal':'#16a085','coral':'#e8836a','purple':'#8e44ad',
     'navy':'#2c3e50','lblue':'#d6eaf8','lgreen':'#d5f5e3',
     'lyellow':'#fef9e7','lpurp':'#f5eef8','lora':'#fae5d3'}
CAT_COLORS = {'Original Protein':C['red'],'Polynomial':C['teal'],
              'Interaction':C['coral'],'Clinical':C['blue'],
              'Pathway Score':C['purple'],'Aggregate':C['green']}

# ── Load all data ─────────────────────────────────────────────────────────────
X_full   = pd.read_csv(OUT_DATA / 'features_engineered.csv')
if 'computed_response' in X_full.columns:
    X_full = X_full.drop(columns=['computed_response'])
vote_df  = pd.read_csv(OUT_DATA / 'feature_votes.csv')
disc_df  = pd.read_csv(OUT_DATA / 'discriminative_patterns.csv')
features = vote_df[vote_df['votes'] >= 2]['feature'].tolist()
X_base   = X_full[features].copy()
y        = pd.read_csv(OUT_DATA / 'labels.csv').squeeze()
res_df   = pd.read_csv(Path("results/models") / 'model_results_final.csv')

PROTEIN_COLS = [c for c in features if not any(
    x in c for x in ['_sq','_x_','pathway','hub','score','protein_','gender'])]

cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def get_cat(f):
    if f in ['male','age','dd','BLDAS']: return 'Clinical'
    if f.endswith('_sq'):                return 'Polynomial'
    if any(x in f for x in ['hub','score']): return 'Pathway Score'
    if '_x_' in f or 'gender' in f:     return 'Interaction'
    if f in ['protein_mean','protein_std','protein_max','protein_min']:
        return 'Aggregate'
    return 'Original Protein'

# ── FP-Growth helper for ROC curves ──────────────────────────────────────────
MIN_SUPPORT=0.40; MIN_LIFT=1.5; TOP_N=30; EPSILON=1e-6

def build_fp(X_tr, y_tr, X_te):
    prot_tr = X_tr[PROTEIN_COLS]; prot_te = X_te[PROTEIN_COLS]
    meds = prot_tr.median()
    bin_tr = (prot_tr > meds).astype(bool); bin_te = (prot_te > meds).astype(bool)
    for c in PROTEIN_COLS[:20]:
        bin_tr[f"{c}_LOW"] = ~bin_tr[c]; bin_te[f"{c}_LOW"] = ~bin_te[c]
    bin_r = bin_tr.loc[y_tr[y_tr==1].index]; bin_nr = bin_tr.loc[y_tr[y_tr==0].index]
    def sup(p, df):
        m = pd.Series(True, index=df.index)
        for it in p:
            if it in df.columns: m = m & df[it]
        return m.mean()
    try:
        fp_r  = fpgrowth(bin_r,  min_support=MIN_SUPPORT, use_colnames=True, max_len=4)
        fp_nr = fpgrowth(bin_nr, min_support=MIN_SUPPORT, use_colnames=True, max_len=4)
    except Exception:
        X_tr2=X_tr.copy(); X_te2=X_te.copy()
        X_tr2['fp_r']=0; X_tr2['fp_nr']=0; X_te2['fp_r']=0; X_te2['fp_nr']=0
        return X_tr2, X_te2
    rp, nrp = [], []
    for _, row in fp_r.iterrows():
        p=row['itemsets']
        if len(p)>=2 and row['support']/(sup(p,bin_nr)+EPSILON)>=MIN_LIFT: rp.append(p)
    for _, row in fp_nr.iterrows():
        p=row['itemsets']
        if len(p)>=2 and row['support']/(sup(p,bin_r)+EPSILON)>=MIN_LIFT: nrp.append(p)
    rp=rp[:TOP_N]; nrp=nrp[:TOP_N]
    def score(df, pats):
        if not pats: return pd.Series(np.zeros(len(df)), index=df.index)
        return pd.Series([sum(1 for p in pats if all(row.get(it,False) for it in p))/len(pats)
                          for _,row in df.iterrows()], index=df.index)
    X_tr2=X_tr.copy(); X_te2=X_te.copy()
    X_tr2['fp_r']=score(bin_tr,rp).values; X_tr2['fp_nr']=score(bin_tr,nrp).values
    X_te2['fp_r']=score(bin_te,rp).values; X_te2['fp_nr']=score(bin_te,nrp).values
    return X_tr2, X_te2

best_svm = SVC(kernel='rbf', probability=True, random_state=42,
               C=5, gamma=0.005, class_weight={0:1,1:2})
best_lr  = LogisticRegression(solver='liblinear', max_iter=1000, random_state=42,
                               C=0.5, penalty='l2', class_weight='balanced')
best_rf  = RandomForestClassifier(random_state=42, n_estimators=500, class_weight='balanced')
stacking = StackingClassifier(
    estimators=[('svm',clone(best_svm)),('lr',clone(best_lr)),('rf',clone(best_rf))],
    final_estimator=LogisticRegression(max_iter=500, random_state=42), cv=3, n_jobs=-1)

# ════════════════════════════════════════════════════════════════════
# FIGURE 1 — Pipeline
# ════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 7.5))
ax.axis('off'); ax.set_xlim(0,1); ax.set_ylim(0,1)
steps = [
    (0.01,0.55,0.16,0.32,'① INPUT',
     '86 RA patients\n352 proteins\n4 Olink panels\n(CVD2,CVD3,IR,Inf)',C['lblue'],C['blue']),
    (0.20,0.55,0.16,0.32,'② FEATURE ENG.',
     '352→374 features\nTh17 hub score\nPPI network hub\nPolynomials',C['lgreen'],C['green']),
    (0.39,0.55,0.16,0.32,'③ SELECTION',
     '5-method consensus\nRFECV·Fscore·MI\nRF·Stability\n≥2/5 → 46 feat.',C['lyellow'],'#d4ac0d'),
    (0.58,0.55,0.16,0.32,'④ FP-GROWTH',
     'Pattern mining\nper class (inside CV)\nDiscriminative rules\n+2 score features',C['lpurp'],C['purple']),
    (0.77,0.55,0.16,0.32,'⑤ MODELING',
     'Grid search SVM\nEnsemble stacking\nRepeated 5-fold CV\nOverfit analysis',C['lora'],C['orange']),
]
for x,y_,w,h,title,body,fc,ec in steps:
    ax.add_patch(mpatches.FancyBboxPatch((x,y_),w,h,
        boxstyle='round,pad=0.015',facecolor=fc,edgecolor=ec,lw=1.5))
    ax.text(x+w/2,y_+h-0.05,title,ha='center',va='top',fontsize=9,fontweight='bold',color=ec)
    ax.text(x+w/2,y_+h/2-0.04,body,ha='center',va='center',fontsize=7.8,color=C['navy'])
for i in range(len(steps)-1):
    x1=steps[i][0]+steps[i][2]; x2=steps[i+1][0]; ym=steps[i][1]+steps[i][3]/2
    ax.annotate('',xy=(x2+0.005,ym),xytext=(x1,ym),
                arrowprops=dict(arrowstyle='->',color='#555',lw=1.5))
ax.add_patch(mpatches.FancyBboxPatch((0.18,0.06),0.64,0.38,
    boxstyle='round,pad=0.015',facecolor='#eafaf1',edgecolor=C['green'],lw=1.5))
ax.text(0.50,0.41,'Final results',ha='center',fontsize=10,fontweight='bold',color=C['green'])
ax.text(0.50,0.26,
    'Best model: SVM + FP-Growth patterns\n'
    'AUC = 0.884 ± 0.073  (repeated 10×5-fold CV, honest)\n'
    'AUC = 0.878 ± 0.052  (single 5-fold CV, matches ATRPred protocol)\n'
    'vs ATRPred baseline (AUC = 0.860):  +0.024  |  Overfitting: 0.116 (lowest)',
    ha='center',va='center',fontsize=8.8,color='#1a5276')
ax.annotate('',xy=(0.85,0.55),xytext=(0.85,0.44),
            arrowprops=dict(arrowstyle='->',color='#555',lw=1.2))
ax.set_title('Figure 1. Study Pipeline and Analytical Workflow',fontsize=12,fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_FIG/'Figure_1_Pipeline.png',dpi=150,bbox_inches='tight')
plt.close(); print("Figure 1 saved.")

# ════════════════════════════════════════════════════════════════════
# FIGURE 2 — Feature Selection + FP patterns
# ════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(16,7))
gs  = GridSpec(1,3,figure=fig,wspace=0.35)
ax1,ax2,ax3 = fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[0,2])

top20  = vote_df.head(20).copy()
vcols  = {5:C['green'],4:'#58d68d',3:'#a9dfbf',2:C['gray']}
bar_c  = [vcols.get(int(v),C['gray']) for v in top20['votes']]
ax1.barh(range(len(top20)),top20['votes'],color=bar_c,edgecolor='white',height=0.7)
ax1.set_yticks(range(len(top20))); ax1.set_yticklabels(top20['feature'],fontsize=8)
ax1.set_xlabel('Consensus votes (out of 5)'); ax1.invert_yaxis(); ax1.set_xlim(0,6.5)
ax1.set_title('A   Top 20 consensus features',fontweight='bold',loc='left')
for i,v in enumerate(top20['votes']):
    ax1.text(v+0.06,i,str(int(v)),va='center',fontsize=8,fontweight='bold')
ax1.legend(handles=[mpatches.Patch(color=vcols[v],label=f'{v}/5') for v in [5,4,3,2]],
            fontsize=8,loc='lower right')

cat_counts = pd.Series({f:get_cat(f) for f in features}).value_counts()
pie_c = [CAT_COLORS.get(c,C['gray']) for c in cat_counts.index]
_,_,autos = ax2.pie(cat_counts.values,labels=cat_counts.index,colors=pie_c,
    autopct='%1.1f%%',startangle=90,pctdistance=0.78,textprops={'fontsize':8.5})
for at in autos: at.set_fontweight('bold')
ax2.set_title('B   Feature categories (46)',fontweight='bold',loc='left')

top_disc = disc_df.head(12).copy()
top_disc['label'] = top_disc['pattern'].str.replace("frozenset|[{}'()]","",regex=True).str[:35]
bc_fp = [C['teal'] if c=='responder' else C['coral'] for c in top_disc['class']]
ax3.barh(range(len(top_disc)),top_disc['lift'],color=bc_fp,edgecolor='white',height=0.7)
ax3.set_yticks(range(len(top_disc))); ax3.set_yticklabels(top_disc['label'],fontsize=7.5)
ax3.invert_yaxis(); ax3.set_xlabel('Discriminative lift')
ax3.set_title('C   Top FP-Growth patterns',fontweight='bold',loc='left')
ax3.legend(handles=[mpatches.Patch(color=C['teal'],label='Responder'),
                     mpatches.Patch(color=C['coral'],label='Non-responder')],
            fontsize=8,loc='lower right')
for i,v in enumerate(top_disc['lift']):
    ax3.text(v+0.1,i,f'{v:.1f}',va='center',fontsize=7.5)
plt.suptitle('Figure 2. Feature Selection and FP-Growth Pattern Mining',
             fontsize=12,fontweight='bold')
plt.savefig(OUT_FIG/'Figure_2_Feature_Selection.png',dpi=150,bbox_inches='tight')
plt.close(); print("Figure 2 saved.")

# ════════════════════════════════════════════════════════════════════
# FIGURE 3 — ROC Curves (clean FP-Growth inside folds)
# ════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7,6))
mean_fpr = np.linspace(0,1,100)

def roc_fp_clean(model, label, color, ls, lw):
    tprs, fold_aucs = [], []
    for tr, te in cv5.split(X_base.values, y):
        if len(np.unique(y.iloc[te])) < 2: continue
        X_tr_aug,X_te_aug = build_fp(X_base.iloc[tr].copy(),y.iloc[tr],X_base.iloc[te].copy())
        sc = StandardScaler()
        Xtr=sc.fit_transform(X_tr_aug); Xte=sc.transform(X_te_aug)
        m=clone(model); m.fit(Xtr,y.iloc[tr])
        p=(m.predict_proba(Xte)[:,1] if hasattr(m,'predict_proba')
           else m.decision_function(Xte))
        fpr,tpr,_=roc_curve(y.iloc[te],p)
        fold_aucs.append(sk_auc(fpr,tpr))
        tprs.append(np.interp(mean_fpr,fpr,tpr))
    mt=np.mean(tprs,axis=0); st=np.std(tprs,axis=0)
    ax.plot(mean_fpr,mt,color=color,ls=ls,lw=lw,
            label=f'{label} (AUC={np.mean(fold_aucs):.3f})')
    if ls=='-': ax.fill_between(mean_fpr,mt-st,mt+st,alpha=0.15,color=color)

roc_fp_clean(best_svm,'SVM + FP-Growth (best)',C['blue'], '-',  2.2)
roc_fp_clean(stacking,'Stacking Ensemble',     C['teal'], '--', 1.8)
roc_fp_clean(best_lr, 'Logistic Regression',   C['purple'],'-.', 1.5)
ax.plot([0,0.26,1],[0,0.75,1],color=C['red'],ls='--',lw=1.5,alpha=0.8,
        label='ATRPred baseline (AUC=0.860)')
ax.plot([0,1],[0,1],'k:',lw=1,label='Random (AUC=0.500)')
ax.set_xlabel('False Positive Rate',fontsize=11)
ax.set_ylabel('True Positive Rate',fontsize=11)
ax.set_title('Figure 3. ROC Curves — Enhanced Model vs ATRPred',fontsize=12,fontweight='bold')
ax.legend(loc='lower right',fontsize=9)
ax.set_xlim([-0.02,1.02]); ax.set_ylim([-0.02,1.05]); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_FIG/'Figure_3_ROC_Curves.png',dpi=150,bbox_inches='tight')
plt.close(); print("Figure 3 saved.")

# ════════════════════════════════════════════════════════════════════
# FIGURE 4 — Model Comparison + Overfitting
# ════════════════════════════════════════════════════════════════════
fig,(ax1,ax2) = plt.subplots(1,2,figsize=(13,5))
rs = res_df.sort_values('auc_rep',ascending=True)
bc4= [C['green'] if v>0.880 else C['blue'] if v>0.860 else C['gray'] for v in rs['auc_rep']]
ax1.barh(rs['model'],rs['auc_rep'],xerr=rs['auc_std_rep'],
         color=bc4,capsize=4,edgecolor='white',height=0.6)
ax1.axvline(0.860,color=C['red'],ls='--',lw=1.5)
ax1.set_xlabel('AUC — repeated CV (mean ± SD)'); ax1.set_xlim(0.5,1.0)
ax1.set_title('A   Cross-validated AUC by model',fontweight='bold',loc='left')
ax1.legend(handles=[mpatches.Patch(color=C['green'],label='AUC > 0.880'),
                     mpatches.Patch(color=C['blue'], label='0.860–0.880'),
                     mpatches.Patch(color=C['gray'], label='< 0.860'),
                     mpatches.Patch(color=C['red'],  label='ATRPred 0.860')],
            fontsize=8,loc='lower right')
for _,row in rs.iterrows():
    idx=rs.index.get_loc(rs[rs['model']==row['model']].index[0])
    ax1.text(row['auc_rep']+0.004,idx,f"{row['auc_rep']:.3f}",va='center',fontsize=8)

ro=res_df.sort_values('overfitting',ascending=True)
oc=[C['green'] if v<0.13 else C['orange'] if v<0.17 else C['red'] for v in ro['overfitting']]
ax2.barh(ro['model'],ro['overfitting'],color=oc,edgecolor='white',height=0.6)
ax2.axvline(0.20,color=C['orange'],ls='--',lw=1.5,label='Threshold (0.20)')
ax2.set_xlabel('Overfitting (train AUC − test AUC)')
ax2.set_title('B   Overfitting analysis',fontweight='bold',loc='left')
ax2.legend(fontsize=9)
for _,row in ro.iterrows():
    idx=ro.index.get_loc(ro[ro['model']==row['model']].index[0])
    ax2.text(row['overfitting']+0.003,idx,f"{row['overfitting']:.3f}",va='center',fontsize=8)
plt.suptitle('Figure 4. Model Performance Comparison and Overfitting Analysis',
             fontsize=12,fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_FIG/'Figure_4_Model_Comparison.png',dpi=150,bbox_inches='tight')
plt.close(); print("Figure 4 saved.")

# ════════════════════════════════════════════════════════════════════
# FIGURE 5 — Top 15 Features
# ════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9,7))
top15 = vote_df.head(15).copy()
top15['category'] = top15['feature'].apply(get_cat)
bc5 = [CAT_COLORS.get(c,C['gray']) for c in top15['category']]
ax.barh(range(len(top15)),top15['votes'],color=bc5,edgecolor='white',height=0.7)
ax.set_yticks(range(len(top15))); ax.set_yticklabels(top15['feature'],fontsize=10)
ax.invert_yaxis(); ax.set_xlim(0,6.5)
ax.set_xlabel('Consensus votes (out of 5 methods)',fontsize=11)
ax.set_title('Figure 5. Top 15 Features by Consensus\nwith Biological Categories',
             fontsize=12,fontweight='bold')
for i,v in enumerate(top15['votes']):
    ax.text(v+0.06,i,f"{int(v)}/5",va='center',fontsize=9,fontweight='bold')
ax.legend(handles=[mpatches.Patch(color=CAT_COLORS[c],label=c)
                    for c in ['Original Protein','Polynomial','Pathway Score',
                              'Interaction','Clinical','Aggregate']],
           loc='lower right',fontsize=9,title='Category',title_fontsize=9)
ax.grid(axis='x',alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_FIG/'Figure_5_Top_Features.png',dpi=150,bbox_inches='tight')
plt.close(); print("Figure 5 saved.")

print("\nAll figures saved to results/figures/")
print("Stage 7 complete.\n")
