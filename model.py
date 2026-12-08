"""Integer arithmetic contract for the PMUT conference study (no learned recurrence)."""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix

SEEDS = [7, 42, 123, 999, 2024]
WIDTHS = [6, 8, 12, 16]

@dataclass(frozen=True)
class Format:
    bits: int
    @property
    def frac(self): return self.bits - 4
    @property
    def scale(self): return 1 << self.frac
    @property
    def beta(self): return int(np.rint(0.9 * self.scale))
    def encode(self, x):
        # Export/preprocessing use nearest-even. Runtime products use floor shifts.
        return np.clip(np.rint(np.asarray(x) * self.scale), -8*self.scale, 7*self.scale).astype(np.int64)

def lif_step(v, current, fmt):
    pre = np.clip((fmt.beta * v) // fmt.scale + current, -fmt.scale, 7*fmt.scale)
    spike = (pre >= fmt.scale).astype(np.int64)
    return pre - spike * fmt.scale, spike

def weights(seed, neurons=300, topology="sparse"):
    rng = np.random.RandomState(seed)
    win = rng.uniform(-1., 1., (neurons, 4))
    wr = rng.randn(neurons, neurons)
    draw = rng.rand(neurons, neurons)
    # Legacy code zeroes 10%; sparse variant zeroes 90%. No Dale-law claim.
    wr[draw < (0.1 if topology == "legacy_dense" else 0.9)] = 0
    signs = np.ones(neurons); signs[int(neurons*.8):] = -1; rng.shuffle(signs)
    wr *= signs[None, :]
    rho = float(np.max(np.abs(np.linalg.eigvals(wr))))
    if rho > 1e-10: wr *= .95/rho
    bias = rng.uniform(0, .3, neurons)
    return win, wr, bias

def simulate(x, params, bits=None, trace=False, bounds="matched"):
    """Independent windows; returns post-warmup means and optional integer traces.

    Dense integer recurrence uses float64 BLAS ONLY as exact integer summation:
    Boolean spikes times <=16-bit integer coefficients, sum <300*2**15<2**53.
    A scalar all-integer oracle separately verifies the RTL replay sequences.
    """
    win, wr, bias = params
    batch, steps, _ = x.shape; neurons = len(bias)
    sums = np.zeros((batch, neurons), dtype=np.float64)
    spike_sums = np.zeros_like(sums)
    if bits is None:
        v = np.zeros_like(sums); spikes = np.zeros_like(sums)
        xx = np.clip(x, -8, 7) if bounds == "matched" else x
        mat = csr_matrix(wr) if np.count_nonzero(wr)/wr.size < .3 else wr
    else:
        f = Format(bits); win, wr, bias = f.encode(win), f.encode(wr), f.encode(bias)
        xx = f.encode(x); v = np.zeros((batch,neurons),np.int64); spikes = v.copy()
        mat = csr_matrix(wr) if np.count_nonzero(wr)/wr.size < .3 else wr.astype(np.float64)
    vv=[]; ss=[]; ii=[]
    clipped_current=0; clipped_membrane=0
    for t in range(steps):
        if bits is None:
            rec = (mat @ spikes.T).T
            current = xx[:,t] @ win.T + rec + bias
            if bounds == "matched":
                clipped_current += int(((current < -8)|(current > 7)).sum())
                current = np.clip(current, -8, 7)
            pre = .9*v + current
            if bounds == "matched":
                clipped_membrane += int(((pre < -1)|(pre > 7)).sum())
                pre = np.clip(pre, -1, 7)
            spikes = (pre >= 1).astype(float); v = np.maximum(pre-spikes, -1)
        else:
            rec = (mat @ spikes.T).T.astype(np.int64)
            acc = xx[:,t] @ win.T + (rec + bias)*f.scale
            current = np.clip(acc // f.scale, -8*f.scale, 7*f.scale)
            clipped_current += int(((acc//f.scale < -8*f.scale)|(acc//f.scale > 7*f.scale)).sum())
            pre=(f.beta*v)//f.scale+current
            clipped_membrane += int(((pre < -f.scale)|(pre > 7*f.scale)).sum())
            v,spikes=lif_step(v,current,f)
        if t>=10:
            sums+=v; spike_sums+=spikes
        if trace: vv.append(v.copy());ss.append(spikes.copy());ii.append(current.copy())
    features=sums/(steps-10)/(1 if bits is None else f.scale)
    result={"membrane":features,"spikes":spike_sums/(steps-10),
            "clipped_current":clipped_current,"clipped_membrane":clipped_membrane}
    if trace:
        result.update(v=np.stack(vv,axis=1),s=np.stack(ss,axis=1),i=np.stack(ii,axis=1))
    return result

def scalar_trace(x, params, bits):
    """Slow pure Python integer oracle: every multiply, add and shift is integer."""
    f=Format(bits); win,wr,bias=[f.encode(a).tolist() for a in params]
    xx=f.encode(x).tolist(); n=len(bias); v=[0]*n;s=[0]*n; vv=[];ss=[];ii=[]
    fanin=[[(j,w) for j,w in enumerate(row) if w] for row in wr]
    for row in xx:
        nv=[];ns=[];ni=[]
        for j in range(n):
            acc=sum(win[j][c]*row[c] for c in range(4))
            acc+=(sum(w*s[k] for k,w in fanin[j])+bias[j])*f.scale
            cur=max(-8*f.scale,min(7*f.scale,acc>>f.frac))
            pre=max(-f.scale,min(7*f.scale,((f.beta*v[j])>>f.frac)+cur))
            sp=int(pre>=f.scale);nv.append(pre-sp*f.scale);ns.append(sp);ni.append(cur)
        v,s=nv,ns;vv.append(nv);ss.append(ns);ii.append(ni)
    return np.array(vv),np.array(ss),np.array(ii)
