"""Reproducible ECP5 synthesis and unconstrained-pin core timing evaluation."""
import argparse,json,os,shutil,subprocess,time
from pathlib import Path
import numpy as np
from verify import export_rom
from model import Format
ROOT=Path(__file__).resolve().parent

def tool(name):
    return shutil.which(name) or str(Path.home()/'.local/bin'/name)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--bits',type=int,nargs='+',default=[6,8,12,16]);ap.add_argument('--pnr-seeds',type=int,nargs='+',default=[1,2,3]);ap.add_argument('--dense',action='store_true');ap.add_argument('--device',choices=['25k','45k','85k'],default='25k');a=ap.parse_args()
    w=np.load(ROOT/'inputs/sparse_seed42.npz');params=tuple(w[k] for k in ['W_in','W_res','bias'])
    records=[]
    for b in a.bits:
        suffix=('_dense' if a.dense else '')+('' if a.device=='25k' else '_'+a.device)
        f=Format(b);d=ROOT/f'results/synthesis/b{b}{suffix}';d.mkdir(parents=True,exist_ok=True)
        meta=export_rom(d,params,b,dense=a.dense)
        top=f'''module top(input wire clk,rst_n,i_valid,i_start_window,input wire[{4*b-1}:0] i_channels,
 output wire o_ready,input wire i_out_ready,output wire o_valid,output wire[8:0] o_neuron,
 output wire signed[{b-1}:0] o_membrane,output wire o_spike,o_step_done);
 reservoir_core #(.B({b}),.F({f.frac}),.BETA({f.beta}),.N(300),.EDGES({meta['edges']}),.DENSE({int(a.dense)})) core(
 clk,rst_n,i_valid,i_start_window,i_channels,o_ready,i_out_ready,o_valid,o_neuron,o_membrane,o_spike,o_step_done);
 endmodule\n'''
        (d/'top.v').write_text(top)
        # Relative paths preserve portability after unpacking.
        ys='read_verilog -sv ../../../rtl/lif_math.v ../../../rtl/reservoir_core.v top.v\n'
        ys+='synth_ecp5 -top top -json netlist.json\ntee -o stat.json stat -json\ncheck -assert\n'
        (d/'synth.ys').write_text(ys)
        # Paths: directory is ROOT/results/synthesis/bN, so ../../../rtl reaches ROOT/rtl.
        cmd=[tool('yowasp-yosys'),'-s','synth.ys']
        start=time.time()
        with (d/'synthesis.log').open('w') as fp:r=subprocess.run(cmd,cwd=d,stdout=fp,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError(f'Synthesis failed: {d}/synthesis.log')
        print(f'b{b} synthesis complete {time.time()-start:.1f}s',flush=True)
        for seed in a.pnr_seeds:
            cmd=[tool('yowasp-nextpnr-ecp5'),'--'+a.device,'--package','CABGA381','--speed','6',
                 '--json','netlist.json','--freq','50','--seed',str(seed),'--lpf-allow-unconstrained',
                 '--timing-allow-fail','--report',f'pnr_seed{seed}.json']
            with (d/f'pnr_seed{seed}.log').open('w') as fp:r=subprocess.run(cmd,cwd=d,stdout=fp,stderr=subprocess.STDOUT)
            if r.returncode:raise RuntimeError(f'PnR failed: {d}/pnr_seed{seed}.log')
            rep=json.loads((d/f'pnr_seed{seed}.json').read_text())
            records.append({'bits':b,'seed':seed,'storage':'dense' if a.dense else 'csr','device':f'LFE5U-{a.device[:2]}F-6CABGA381','target_mhz':50,
                            'physical_board_measurement':False,'pin_constraints':'automatic; board IO timing uncharacterised',
                            'report':rep})
            (d/'results.json').write_text(json.dumps([r for r in records if r['bits']==b],indent=2))
            print(f'b{b} place/route seed={seed} complete',flush=True)
    (ROOT/f'results/synthesis/run_summary{suffix}.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':main()
