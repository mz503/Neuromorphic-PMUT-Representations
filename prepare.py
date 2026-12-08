"""Import a read-only, pinned source snapshot; create a new standalone study."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from model import weights,SEEDS

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parent;(root/'inputs').mkdir(exist_ok=True)
    manifest={'source_url':'https://github.com/mz503/Neuromorphic-PMUT-Representations',
              'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.source,text=True).strip(),
              'files':{},'topology_audit':[]}
    for fold in range(3):
        p=a.source/f'data/processed/windows/fold{fold}.npz'
        with np.load(p,allow_pickle=False) as d:
            out={k:d[k] for k in d.files}
            groups=[set(out[k+'_groups']) for k in ['train','val','test']]
            assert not (groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
            assert [len(z) for z in groups]==[5,5,5]
            np.savez_compressed(root/f'inputs/fold{fold}.npz',**out)
        manifest['files'][str(p.relative_to(a.source))]=hashlib.sha256(p.read_bytes()).hexdigest()
    for seed in SEEDS:
        p=a.source/f'models/reservoir/LSM_membrane/fold0_seed{seed}/fitted_parameters.npz'
        d=np.load(p,allow_pickle=False);legacy=weights(seed,topology='legacy_dense')
        for key,z in zip(['W_in','W_res','bias'],legacy):assert np.allclose(d[key],z,rtol=1e-11,atol=1e-12)
        for topology in ['legacy_dense','sparse']:
            win,wr,b=legacy if topology=='legacy_dense' else weights(seed,topology=topology)
            np.savez_compressed(root/f'inputs/{topology}_seed{seed}.npz',W_in=win,W_res=wr,bias=b)
            manifest['topology_audit'].append({'seed':seed,'topology':topology,'density':float(np.count_nonzero(wr)/wr.size),
               'connections':int(np.count_nonzero(wr)),'max_fanin':int((wr!=0).sum(1).max()),
               'mixed_sign_columns':int(((wr>0).any(0)&(wr<0).any(0)).sum())})
    (root/'inputs/source_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({'commit':manifest['source_commit'],'audit':manifest['topology_audit']},indent=2))
if __name__=='__main__': main()
