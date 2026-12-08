"""Prespecified paired precision study; no tuning on the test partitions."""
import json,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score,f1_score
from threadpoolctl import threadpool_limits
from model import simulate,SEEDS,WIDTHS

ROOT=Path(__file__).resolve().parent

def score(y,p,g):
    yy=[];pp=[]
    for group in np.unique(g):
        idx=g==group;assert len(np.unique(y[idx]))==1
        yy.append(y[idx][0]);pp.append(np.bincount(p[idx],minlength=5).argmax())
    return {'window_accuracy':float(accuracy_score(y,p)), 'window_macro_f1':float(f1_score(y,p,average='macro')),
            'sweep_accuracy':float(accuracy_score(yy,pp)), 'sweep_macro_f1':float(f1_score(yy,pp,average='macro'))}

def main():
    out=ROOT/'results';out.mkdir(exist_ok=True);(out/'models').mkdir(exist_ok=True)
    protocol={'seeds':SEEDS,'widths':WIDTHS,'neurons':300,'beta':.9,'threshold':1.,'warmup':10,
       'primary_topology':'sparse','secondary_topology':'legacy_dense','readouts':['membrane','spikes'],
       'ridge_alpha':1.,'fitting':'one full sweep per class; training-only standardisation imported from audited source',
       'validation':'retained and reported; not used for configuration selection','test':'one whole sweep per class, rotated over three folds',
       'precision':'Q3.(B-4) for B=6,8,12,16; common real input/current bounds [-8,7] and pre-reset membrane bounds [-1,7]',
       'rounding':'nearest-even parameter/input export, floor for arithmetic right shifts',
       'retraining':'separate host floating-point Ridge per precision; additional frozen float readout comparison',
       'scope':'RTL implements input weighting, recurrent accumulation and neuron states; preprocessing, averaging, readout and voting on host',
       'not_new_data':'all measurements previously available; this is a new hardware/numerical analysis, not independent external validation'}
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    rows=[];predictions=[];start=time.time()
    for topology in ['sparse','legacy_dense']:
      for fold in range(3):
        d=np.load(ROOT/f'inputs/fold{fold}.npz',allow_pickle=False)
        x=np.concatenate([d['x_train'],d['x_val'],d['x_test']]).astype(np.float64)
        for seed in SEEDS:
          w=np.load(ROOT/f'inputs/{topology}_seed{seed}.npz');params=tuple(w[k] for k in ['W_in','W_res','bias'])
          cache=out/f'features_{topology}_f{fold}_s{seed}.npz'
          if cache.exists(): saved=dict(np.load(cache,allow_pickle=False))
          else: saved={}
          models={}
          conditions=[('float_original',None,'original'),('float_matched',None,'matched')]+[(str(b),b,'matched') for b in WIDTHS]
          for label,bits,bounds in conditions:
            if label+'_membrane' not in saved:
                result=simulate(x,params,bits=bits,bounds=bounds)
                for mode in ['membrane','spikes']:saved[label+'_'+mode]=result[mode]
                saved[label+'_clipping']=np.array([result['clipped_current'],result['clipped_membrane']])
                np.savez_compressed(cache,**saved)
            for mode in ['membrane','spikes']:
              h=saved[label+'_'+mode];clf=RidgeClassifier(alpha=1.).fit(h[:230],d['y_train'])
              if label=='float_matched':models[mode]=clf
              variants=[('retrained',clf)]
              if bits is not None: variants.append(('frozen_float_readout',models[mode]))
              for readout,est in variants:
                for split,sl in [('val',slice(230,460)),('test',slice(460,690))]:
                  p=est.predict(h[sl]);y=d['y_'+split];g=d[split+'_groups']
                  base={'topology':topology,'fold':fold,'seed':seed,'precision':label,'mode':mode,'readout':readout,'split':split}
                  rows.append({**base,**score(y,p,g)})
                  if split=='test':
                    predictions.extend([{**base,'window':int(i),'group':str(g[i]),'truth':int(y[i]),'prediction':int(p[i])} for i in range(len(y))])
              if topology=='sparse' and seed==42 and label in ['6','8','12','16','float_matched']:
                np.savez_compressed(out/f'models/f{fold}_s{seed}_{label}_{mode}.npz',coef=clf.coef_,intercept=clf.intercept_,classes=clf.classes_)
          pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
          pd.DataFrame(predictions).to_csv(out/'predictions.csv',index=False)
          print(f'{topology} fold={fold} seed={seed} complete ({time.time()-start:.1f}s)',flush=True)
    frame=pd.DataFrame(rows)
    frame.groupby(['topology','precision','mode','readout','split'])[['window_accuracy','sweep_accuracy','window_macro_f1','sweep_macro_f1']].agg(['mean','std']).to_csv(out/'summary.csv')
    print('Study complete',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
