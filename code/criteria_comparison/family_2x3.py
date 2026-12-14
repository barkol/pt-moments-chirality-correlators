"""Qubit-qutrit family rho = q|psi_th><psi_th| + (1-q) 1/6, psi_th = cos th|0,0> + sin th|1,1>: thresholds in q of
ENT, P3PPT, OPPT3, C3, C4, OPPT4, D4 -> data/criteria_comparison/family23.json.
Usage: python code/criteria_comparison/family_2x3.py"""
import json
import numpy as np
from multiprocessing import Pool
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_paths import inp, out  # noqa: E402
import criteria as K  # noqa: E402
TOL=1e-10; B3=1/36+1e-6; B4=1/27
qs=np.linspace(0,1,1001)
def states(th):
    psi=np.zeros(6); psi[0]=np.cos(th); psi[4]=np.sin(th)
    return qs[:,None,None]*np.outer(psi,psi)[None]+(1-qs[:,None,None])*np.eye(6)/6
def o4(a):
    p2,p3,p4=a; return K.oppt4_detects(p2,p3,p4,6,TOL)
if __name__ == "__main__":
    res={}
    with Pool(12) as P:
        for th in [0.2,0.3,0.39,0.5,0.6,np.pi/4]:
            mu,lam=K.spectra(states(th),2,3); m=K.moments(mu,lam,4)
            k3=K.criteria_k3(m,TOL); e=K.e_sym(m,6)
            f={'ENT':lam[:,-1]<-TOL,'P3PPT':k3['P3PPT'],'OPPT3':k3['OPPT3'],'C3':np.abs(m['p3']-m['I3'])>B3,
               'D4':(e[2]<-TOL)|(e[3]<-TOL),'C4':np.abs(m['p4']-m['I4'])>B4}
            f['OPPT4']=np.array(P.map(o4,list(zip(m['p2'],m['p3'],m['p4']))))
            r={k:(float(qs[np.argmax(v)]) if v.any() else None) for k,v in f.items()}
            res[f"{th:.3f}"]=r; print(f"th={th:.3f} sin2th={np.sin(2*th):.3f}",r,flush=True)
    json.dump(res,open(out("criteria_comparison","family23.json"),'w'),indent=1)
