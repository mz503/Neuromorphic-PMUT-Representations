"""Same weights, two storage schedules: verify states and measure cycle counts."""
from pathlib import Path
import json,numpy as np
from model import Format,scalar_trace
from verify import ROOT,export_rom,writehex,run_tb

def main():
    bits=12;f=Format(bits);n=300;steps=16
    w=np.load(ROOT/'inputs/sparse_seed42.npz');params=tuple(w[k] for k in ['W_in','W_res','bias'])
    data=np.load(ROOT/'inputs/fold0.npz');x=data['x_test'][[23,207],:steps].astype(float)
    traces=[scalar_trace(z,params,bits) for z in x]
    v=np.stack([z[0] for z in traces]);s=np.stack([z[1] for z in traces])
    expected=(v.reshape(-1)&((1<<bits)-1))|(s.reshape(-1)<<bits)
    packed=[sum((int(z)&((1<<bits)-1))<<(c*bits) for c,z in enumerate(row)) for row in f.encode(x).reshape(-1,4)]
    results=[]
    for dense in [False,True]:
        name='dense' if dense else 'csr';d=ROOT/f'results/verification/storage_{name}';d.mkdir(parents=True,exist_ok=True)
        meta=export_rom(d,params,bits,dense=dense)
        writehex(d/'inputs.hex',packed,4*bits);writehex(d/'expected.hex',expected,bits+1)
        latency=13*n+2*meta['edges']+1
        tb=f'''module tb;
 localparam B=12,N=300,STEPS=32;reg clk=0,rst_n=0,valid=0,new_window=0;reg[47:0] channels=0;
 wire ready,ov,sp,done;wire[8:0] idx;wire signed[11:0] v;
 reservoir_core #(.B(B),.F(8),.BETA(230),.N(N),.EDGES({meta['edges']}),.DENSE({int(dense)})) dut(
 clk,rst_n,valid,new_window,channels,ready,1'b1,ov,idx,v,sp,done);
 reg[47:0] inputs[0:31];reg[12:0] expected[0:9599];
 integer cycle=0,count=0,i,accepted,latency,minlat=1000000,maxlat=0;
 always #5 clk=~clk;
 always @(posedge clk)begin
 cycle=cycle+1;
 if(rst_n&&ov)begin
 if(idx!==(count%300)||{{sp,v}}!==expected[count])$fatal(1,"storage state mismatch");
 count=count+1;end
 if(cycle>8000000)$fatal(1,"timeout");end
 initial begin
 $readmemh("inputs.hex",inputs);$readmemh("expected.hex",expected);
 repeat(3)@(negedge clk);rst_n=1;
 // Abort a transaction mid-computation; the next window must start from zero.
 @(negedge clk);valid=1;new_window=1;channels=inputs[0];
 @(negedge clk);valid=0;repeat(5)@(negedge clk);rst_n=0;
 @(negedge clk);if(ov||!ready)$fatal(1,"abort reset failed");rst_n=1;
 for(i=0;i<STEPS;i=i+1)begin
 @(negedge clk);valid=1;channels=inputs[i];new_window=(i%16==0);
 @(posedge clk);#1;accepted=cycle;
 @(negedge clk);valid=0;channels=~inputs[i];
 wait(done);#1;latency=cycle-accepted;
 if(latency!={latency})$fatal(1,"latency got=%0d expected={latency}",latency);
 if(latency<minlat)minlat=latency;if(latency>maxlat)maxlat=latency;
 @(negedge clk);
 end
 if(count!=9600)$fatal(1,"output count");
 $display("PASS storage={name} states=%0d min_cycles=%0d max_cycles=%0d reset_abort=PASS",count,minlat,maxlat);$finish;end endmodule
'''
        (d/'tb.sv').write_text(tb);log=run_tb(d,[ROOT/'rtl/lif_math.v',ROOT/'rtl/reservoir_core.v',d/'tb.sv'])
        results.append({'storage':name,'bits':bits,'states_checked':len(expected),'mismatches':0,
                        'cycles_per_spectral_step':latency,'windows':2,'steps_per_window':16,'log':log.strip()})
        (ROOT/'results/verification/storage_comparison.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
