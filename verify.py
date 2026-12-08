import argparse,json,os,shutil,subprocess,time
from pathlib import Path
import numpy as np
from model import Format,scalar_trace,simulate

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/verification'
IVERILOG_ROOT=None

def compiler():
    configured=IVERILOG_ROOT or os.environ.get('IVERILOG_ROOT')
    if configured:
        p=Path(configured).expanduser().resolve()
        iv=p/'bin/iverilog';vvp=p/'bin/vvp'
        if not iv.is_file() or not vvp.is_file():
            raise RuntimeError(f'Expected bin/iverilog and bin/vvp under {p}')
        bases=[p/'lib/x86_64-linux-gnu/ivl',p/'lib/ivl',p/'lib64/ivl']
        lib=next((q for q in bases if q.is_dir()),None)
        return [str(iv)]+(['-B',str(lib)] if lib else []),str(vvp)
    iv=shutil.which('iverilog');vvp=shutil.which('vvp')
    if iv and vvp:return [iv],vvp
    raise RuntimeError('Install Icarus Verilog (iverilog and vvp on PATH), or set IVERILOG_ROOT to an extracted installation.')

def run_tb(directory,sources):
    iv,vvp=compiler();cmd=iv+['-g2012','-s','tb','-o','sim.vvp']+[str(s) for s in sources]
    r=subprocess.run(cmd,cwd=directory,text=True,capture_output=True)
    (directory/'compile.log').write_text(r.stdout+r.stderr)
    if r.returncode:raise RuntimeError(r.stderr)
    start=time.time();r=subprocess.run([vvp,'sim.vvp'],cwd=directory,text=True,capture_output=True)
    (directory/'simulation.log').write_text(r.stdout+r.stderr)
    if r.returncode or 'PASS' not in r.stdout:raise RuntimeError(r.stdout+r.stderr)
    print(directory.name,r.stdout.strip(),f'wall={time.time()-start:.2f}s',flush=True)
    return r.stdout

def writehex(path,values,bits):
    mask=(1<<bits)-1;digits=(bits+3)//4
    path.write_text(''.join(f'{int(v)&mask:0{digits}x}\n' for v in values))

def export_rom(directory,params,bits,dense=False):
    f=Format(bits);win,wr,bias=params;n=len(bias);nw=(n-1).bit_length()
    coords=[np.arange(n) if dense else np.flatnonzero(row) for row in wr]
    edges=sum(len(r) for r in coords);ew=edges.bit_length()
    wi,wq,bq=[f.encode(z) for z in params]
    coeff=np.column_stack([wi,bq]).ravel();syn=[];rows=[];start=0
    for i,js in enumerate(coords):
        end=start+len(js);rows.append((end<<ew)|start)
        syn.extend([((0 if dense else int(j))<<bits)|(int(wq[i,j])&((1<<bits)-1)) for j in js]);start=end
    writehex(directory/'coeff.hex',coeff,bits);writehex(directory/'rows.hex',rows,2*ew)
    writehex(directory/'syn.hex',syn,bits+(0 if dense else nw))
    meta={'bits':bits,'frac':f.frac,'beta_code':f.beta,'neurons':n,'edges':edges,'edge_addr_width':ew,
          'weight_storage_bits':(n*5+edges)*bits,'index_storage_bits':(0 if dense else edges*nw)+n*2*ew,
          'storage':'dense' if dense else 'csr',
          'dense_weight_storage_bits':(n*5+n*n)*bits}
    (directory/'rom_metadata.json').write_text(json.dumps(meta,indent=2))
    return meta

def math_test(bits):
    f=Format(bits);d=OUT/f'math_b{bits}';d.mkdir(parents=True,exist_ok=True)
    lo=-(1<<(bits-1));hi=(1<<(bits-1))-1
    if bits<=8:
        a=np.arange(lo,hi+1);v,c=np.meshgrid(a,a,indexing='ij');v=v.ravel();c=c.ravel()
    else:
        rng=np.random.default_rng(4893+bits);v=rng.integers(lo,hi+1,20000);c=rng.integers(lo,hi+1,20000)
        boundary=np.array([lo,-f.scale,-1,0,1,f.scale-1,f.scale,f.scale+1,hi])
        vv,cc=np.meshgrid(boundary,boundary);v=np.r_[v,vv.ravel()];c=np.r_[c,cc.ravel()]
    pre=np.clip((f.beta*v)//f.scale+c,-f.scale,7*f.scale);sp=pre>=f.scale;out=pre-sp*f.scale
    with (d/'vectors.txt').open('w') as fp:
        for a,b,z,s in zip(v,c,out,sp):fp.write(f'{a} {b} {z} {int(s)}\n')
    tb=f'''module tb;
 localparam B={bits};reg signed[B-1:0] v,c;wire signed[B-1:0] o;wire sp;
 lif_math #(.B(B),.F({f.frac}),.BETA({f.beta})) dut(v,c,o,sp);
 integer fd,r,a,b,z,s,count=0;
 initial begin fd=$fopen("vectors.txt","r");if(!fd)$fatal(1,"missing vectors");
 while(!$feof(fd))begin r=$fscanf(fd,"%d %d %d %d\\n",a,b,z,s);
 if(r==4)begin v=a;c=b;#1;if($signed(o)!==z || sp!==s[0])$fatal(1,"math mismatch v=%d c=%d got=%d expected=%d",a,b,$signed(o),z);count=count+1;end end
 $display("PASS math cases=%0d",count);$finish;end endmodule
'''
    (d/'tb.sv').write_text(tb);run_tb(d,[ROOT/'rtl/lif_math.v',d/'tb.sv'])
    return {'bits':bits,'cases':len(v),'mismatches':0}

def neuron_test(bits):
    f=Format(bits);d=OUT/f'neuron_b{bits}';d.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(630+bits);curr=rng.integers(-8*f.scale,8*f.scale,4000)
    # First transactions exercise immediate threshold crossing and inhibitory recovery.
    curr[:8]=[f.scale,0,-f.scale,2*f.scale,7*f.scale,-8*f.scale,0,f.scale]
    v=0;rows=[]
    for i,c in enumerate(curr):
        reset=int(i%997==0)
        if reset:v=0
        pre=max(-f.scale,min(7*f.scale,(f.beta*int(v))//f.scale+int(c)))
        sp=int(pre>=f.scale);v=pre-sp*f.scale;rows.append((reset,int(c),v,sp))
    (d/'vectors.txt').write_text(''.join(' '.join(map(str,r))+'\n' for r in rows))
    tb=f'''module tb;
 localparam B={bits};reg clk=0,rst_n=0,valid=0;reg signed[B-1:0] current=0;
 wire ready,ov,sp;wire signed[B-1:0] v;
 lif_neuron #(.B(B),.F({f.frac}),.BETA({f.beta})) dut(clk,rst_n,valid,current,ready,ov,sp,v);
 always #5 clk=~clk;
 integer fd,r,reset,c,z,s,count=0;
 initial begin repeat(2)@(negedge clk);rst_n=1;fd=$fopen("vectors.txt","r");
 while(!$feof(fd))begin r=$fscanf(fd,"%d %d %d %d\\n",reset,c,z,s);
 if(r==4)begin
 if(reset)begin @(negedge clk);rst_n=0;@(negedge clk);rst_n=1;if(ov||v!==0)$fatal(1,"reset");end
 @(negedge clk);if(!ready)$fatal(1,"ready missing");valid=1;current=c;
 @(negedge clk);if(ready||ov)$fatal(1,"accept timing");current=~c;valid=1;
 @(negedge clk);valid=0;if(!ov||!ready||$signed(v)!==z||sp!==s[0])$fatal(1,"sequential mismatch count=%d got=%d expected=%d",count,$signed(v),z);
 @(negedge clk);if(ov)$fatal(1,"output pulse");count=count+1;
 end end
 $display("PASS neuron transactions=%0d",count);$finish;end endmodule
'''
    (d/'tb.sv').write_text(tb);run_tb(d,[ROOT/'rtl/lif_math.v',d/'tb.sv'])
    return {'bits':bits,'transactions':len(rows),'mismatches':0,'input_changes_while_busy':True,'periodic_reset':True}

def reservoir_test(bits,quick=False):
    f=Format(bits);d=OUT/f'reservoir_b{bits}';d.mkdir(parents=True,exist_ok=True)
    w=np.load(ROOT/'inputs/sparse_seed42.npz');params=tuple(w[k] for k in ['W_in','W_res','bias'])
    meta=export_rom(d,params,bits);xs=[];labels=[]
    folds=range(3) if bits in [12,16] and not quick else [0]
    for fold in folds:
        data=np.load(ROOT/f'inputs/fold{fold}.npz')
        classes=range(5) if not quick else [0]
        for cl in classes:
            ids=np.flatnonzero(data['y_test']==cl);idx=ids[len(ids)//2]
            xs.append(data['x_test'][idx]);labels.append({'fold':fold,'class':cl,'window_index':int(idx),'group':str(data['test_groups'][idx])})
    x=np.stack(xs).astype(float);fast=simulate(x,params,bits=bits,trace=True)
    for i,z in enumerate(x):
        v,s,c=scalar_trace(z,params,bits)
        assert np.array_equal(v,fast['v'][i]) and np.array_equal(s,fast['s'][i]) and np.array_equal(c,fast['i'][i])
    packed=[]
    for row in f.encode(x).reshape(-1,4):packed.append(sum((int(v)&((1<<bits)-1))<<(j*bits) for j,v in enumerate(row)))
    expected=(fast['v'].reshape(-1)&((1<<bits)-1))|(fast['s'].reshape(-1)<<bits)
    writehex(d/'inputs.hex',packed,4*bits);writehex(d/'expected.hex',expected,bits+1)
    np.savez_compressed(d/'expected_traces.npz',v=fast['v'],s=fast['s'],i=fast['i'],x=x)
    (d/'replay_manifest.json').write_text(json.dumps(labels,indent=2))
    count=len(x);edges=meta['edges']
    tb=f'''module tb;
 localparam B={bits},N=300,NW=9,STEPS={count*128},EXPECTED={count*128*300};
 reg clk=0,rst_n=0,valid=0,start_window=0,out_ready=1;reg [4*B-1:0] channels=0;
 wire ready,ov,sp,done;wire[NW-1:0] neuron;wire signed[B-1:0] membrane;
 reservoir_core #(.B(B),.F({f.frac}),.N(N),.BETA({f.beta}),.EDGES({edges})) dut(
 clk,rst_n,valid,start_window,channels,ready,out_ready,ov,neuron,membrane,sp,done);
 reg[4*B-1:0] inputs[0:STEPS-1];reg[B:0] expected[0:EXPECTED-1];
 integer step=0,count=0,cycles=0,stalls=0;reg held=0;reg[B+NW:0] saved;
 always #5 clk=~clk;
 // Data and valid must remain stable under output backpressure.
 always @(posedge clk) begin
  if(rst_n)begin
   cycles=cycles+1;
   if(held && (!ov || {{neuron,sp,membrane}}!==saved))$fatal(1,"backpressure changed output");
   held=ov&&!out_ready;saved={{neuron,sp,membrane}};
   if(ov&&!out_ready)stalls=stalls+1;
   if(ov&&out_ready)begin
    if(neuron!==(count%N)||{{sp,membrane}}!==expected[count])$fatal(1,"reservoir mismatch count=%0d neuron=%0d got=%h expected=%h",count,neuron,{{sp,membrane}},expected[count]);
    count=count+1;
   end
   if(cycles>STEPS*50000)$fatal(1,"timeout");
  end
 end
 always @(negedge clk) if(rst_n)out_ready=(cycles%17!=3 && cycles%17!=4);
 initial begin
 $readmemh("inputs.hex",inputs);$readmemh("expected.hex",expected);
 repeat(3)@(negedge clk);rst_n=1;
 for(step=0;step<STEPS;step=step+1)begin
   while(!ready)@(negedge clk);
   @(negedge clk);valid=1;channels=inputs[step];start_window=(step%128==0);
   @(negedge clk);valid=0;channels=~inputs[step];start_window=0;
   wait(done);@(negedge clk);
 end
 if(count!=EXPECTED)$fatal(1,"count mismatch");
 $display("PASS reservoir windows=%0d steps=%0d states=%0d cycles=%0d stalled_cycles=%0d",{count},STEPS,count,cycles,stalls);
 $finish;end endmodule
'''
    (d/'tb.sv').write_text(tb);log=run_tb(d,[ROOT/'rtl/lif_math.v',ROOT/'rtl/reservoir_core.v',d/'tb.sv'])
    result={'bits':bits,'windows':count,'spectral_steps':count*128,'state_and_spike_pairs':count*128*300,
            'mismatches':0,'pure_integer_oracle':True,'backpressure_checked':True,'log':log.strip()}
    (d/'result.json').write_text(json.dumps(result,indent=2));return result

def main():
    global OUT,IVERILOG_ROOT
    ap=argparse.ArgumentParser();ap.add_argument('--bits',type=int,nargs='+',choices=[6,8,12,16],default=[6,8,12,16]);ap.add_argument('--quick',action='store_true');ap.add_argument('--math-only',action='store_true')
    ap.add_argument('--output-dir',type=Path,help='Directory for this verification run')
    ap.add_argument('--iverilog-root',type=Path,help='Extracted installation containing bin/iverilog and bin/vvp')
    a=ap.parse_args();IVERILOG_ROOT=a.iverilog_root
    OUT=(a.output_dir.resolve() if a.output_dir else ROOT/('results/quick_check' if a.quick or a.math_only else 'results/verification'))
    OUT.mkdir(parents=True,exist_ok=True)
    results=[]
    for b in a.bits:
        result={'math':math_test(b),'neuron':neuron_test(b)}
        if not a.math_only:result['reservoir']=reservoir_test(b,a.quick)
        results.append(result)
        (OUT/f'summary_b{b}.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
