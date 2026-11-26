import argparse, json, platform, sys, time
from pathlib import Path
import joblib, numpy as np, pandas as pd, sklearn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

p=argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--out', default='results')
p.add_argument('--seed', type=int, default=42)
p.add_argument('--external', help='Optional independent labeled CSV (same required columns)')
p.add_argument('--challenge', help='Optional obfuscated held-out CSV with the same test group IDs, labels and per-group row counts')
a=p.parse_args()
out=Path(a.out); out.mkdir(parents=True, exist_ok=True)

def load(path):
    d=pd.read_csv(path, dtype={'text':str,'group_id':str}, keep_default_na=False)
    required={'text','label','group_id'}
    if not required.issubset(d.columns): raise ValueError('Required columns: text,label,group_id')
    if not d.label.isin([0,1]).all() or set(d.label)!={0,1}: raise ValueError('Both integer labels 0 and 1 required')
    if d.text.str.strip().eq('').any() or d.group_id.str.strip().eq('').any(): raise ValueError('Blank message or group ID')
    if d.groupby('group_id').label.nunique().max()>1: raise ValueError('Each source-message group must have one label')
    d['canonical']=d.text.str.strip().str.replace(r'\s+',' ',regex=True).str.casefold()
    if d.groupby('canonical').group_id.nunique().max()>1: raise ValueError('Duplicate texts across groups; reconcile group IDs')
    return d.drop_duplicates(subset='canonical').copy()

def split(d):
    g=d[['group_id','label']].drop_duplicates()
    tr, rem=train_test_split(g,test_size=.30,random_state=a.seed,stratify=g.label)
    va, te=train_test_split(rem,test_size=.50,random_state=a.seed,stratify=rem.label)
    return [d[d.group_id.isin(x.group_id)].copy() for x in (tr,va,te)]

def stats(d):
    return {'rows':len(d),'groups':int(d.group_id.nunique()),'label_counts':{str(k):int(v) for k,v in d.label.value_counts().items()}}

def evaluate(name,d,model):
    t=time.perf_counter(); pred=model.predict(d.text); elapsed=time.perf_counter()-t
    pr,re,f1,_=precision_recall_fscore_support(d.label,pred,average='binary',pos_label=1,zero_division=0)
    tn,fp,fn,tp=confusion_matrix(d.label,pred,labels=[0,1]).ravel()
    r={**stats(d),'accuracy':accuracy_score(d.label,pred),'precision':pr,'recall':re,'f1':f1,'false_positive_rate':float(fp/(fp+tn)) if fp+tn else None,'confusion_matrix':[[int(tn),int(fp)],[int(fn),int(tp)]],'batch_inference_seconds':elapsed}
    d.drop(columns='canonical').assign(predicted=pred).to_csv(out/f'{name}_predictions.csv',index=False)
    if 'pattern' in d.columns:
        rows=[]
        for pattern, ix in d.groupby('pattern').indices.items():
            yy=d.label.iloc[ix]; pp=pred[ix]
            pv,rv,fv,_=precision_recall_fscore_support(yy,pp,average='binary',zero_division=0)
            rows.append({'pattern':pattern,'rows':len(ix),'phishing_count':int(yy.sum()),'precision':pv,'recall':rv,'f1':fv})
        pd.DataFrame(rows).to_csv(out/f'{name}_patterns.csv',index=False)
    print(name,json.dumps(r)); return r

d=load(a.data); tr,va,te=split(d)
assert not (set(tr.group_id)&set(va.group_id) or set(tr.group_id)&set(te.group_id) or set(va.group_id)&set(te.group_id))
for name,part in [('train',tr),('validation',va),('test',te)]:
    print(name,stats(part)); part.drop(columns='canonical').to_csv(out/f'{name}_split.csv',index=False)
model=Pipeline([('tfidf',TfidfVectorizer(analyzer='char',ngram_range=(2,5),max_features=30000)),('classifier',LogisticRegression(solver='liblinear',C=1.0,max_iter=1000,class_weight='balanced',random_state=a.seed))])
t=time.perf_counter(); model.fit(tr.text,tr.label); fit=time.perf_counter()-t
results={'environment':{'python':sys.version.split()[0],'os':platform.platform(),'scikit_learn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__,'joblib':joblib.__version__},'seed':a.seed,'dataset':stats(d),'train':stats(tr),'fit_seconds':fit,'validation':evaluate('validation',va,model),'test':evaluate('test',te,model)}
if a.external:
    ext=load(a.external)
    if set(ext.canonical)&set(d.canonical) or set(ext.group_id)&set(d.group_id): raise ValueError('External overlap detected; check globally unique groups')
    results['external']=evaluate('external',ext,model)
if a.challenge:
    ch=load(a.challenge)
    if not ch.groupby(['group_id','label']).size().sort_index().equals(te.groupby(['group_id','label']).size().sort_index()): raise ValueError('Challenge must match test group IDs, labels and group sizes')
    if set(ch.canonical)&set(pd.concat([tr,va]).canonical): raise ValueError('Challenge overlaps training or validation text')
    results['challenge']=evaluate('challenge',ch,model)
    results['f1_degradation']=results['test']['f1']-results['challenge']['f1']
(out/'metrics.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
joblib.dump(model,out/'model.joblib')
print('SUCCESS: metrics, predictions, split manifests, and model saved.')
