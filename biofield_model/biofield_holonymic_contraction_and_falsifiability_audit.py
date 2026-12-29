#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BIOFIELD — HCT/EHC, volumétrie et falsifiabilité.

Révision candidate autonome. Elle ne modifie aucun autre fichier.
Les résultats sont des résultats opérationnels du code; ils ne constituent
pas une validation biologique, clinique, neuronale ou ontologique.
"""
from __future__ import annotations

import hashlib, json, math, unittest
from dataclasses import dataclass
from typing import Sequence

EPS = 1e-12


def _finite(x: float, name: str) -> None:
    if not math.isfinite(x): raise ValueError(f"{name} doit être fini")
def _nonneg(x: float, name: str) -> None:
    _finite(x, name)
    if x < 0: raise ValueError(f"{name} doit être positif ou nul")
def _pos(x: float, name: str) -> None:
    _finite(x, name)
    if x <= 0: raise ValueError(f"{name} doit être strictement positif")


# ---------------- HCT/EHC historique ----------------
@dataclass(frozen=True)
class PiecewiseLogGradient:
    segments: tuple[tuple[float, float], ...]
    def __post_init__(self):
        if not self.segments: raise ValueError("segments vide")
        for length, gradient in self.segments:
            _pos(length, "longueur")
            _finite(gradient, "gradient")
    @property
    def total_length(self): return sum(x for x, _ in self.segments)
    def integral(self, distance_m: float) -> float:
        _nonneg(distance_m, "distance")
        if distance_m > self.total_length + EPS: raise ValueError("distance hors domaine")
        left, out = distance_m, 0.0
        for length, gradient in self.segments:
            covered = min(left, length); out += covered * gradient; left -= covered
            if left <= EPS: break
        return out
    def scale(self, distance_m: float) -> float: return math.exp(self.integral(distance_m))


def telemetry_resolution(initial: Sequence[float], gradients: Sequence[PiecewiseLogGradient], d: float):
    if len(initial) != len(gradients): raise ValueError("dimensions incompatibles")
    return tuple((_pos(v, "résolution") or v) * g.scale(d) for v, g in zip(initial, gradients))

def telemetry_cell_volume(resolution: Sequence[float]) -> float:
    if not resolution: raise ValueError("résolution vide")
    out = 1.0
    for v in resolution: _pos(v, "résolution"); out *= v
    return out

def contracted_scales(initial: Sequence[float], rates: Sequence[float], d: float):
    _nonneg(d, "distance")
    if len(initial) != len(rates): raise ValueError("dimensions incompatibles")
    out=[]
    for x, r in zip(initial, rates): _pos(x, "étendue"); _finite(r, "taux"); out.append(x*math.exp(-r*d))
    return tuple(out)

@dataclass(frozen=True)
class HolonymicGraph:
    nodes: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    labels: tuple[tuple[str, str], ...]
    coordinates: tuple[tuple[float, ...], ...] = ()
    def __post_init__(self):
        if len(set(self.nodes)) != len(self.nodes): raise ValueError("nœuds dupliqués")
        ns=set(self.nodes)
        if any(a not in ns or b not in ns for a,b in self.edges): raise ValueError("arête invalide")
        if len({a for a,_ in self.labels}) != len(self.labels): raise ValueError("labels dupliqués")
        if any(a not in ns for a,_ in self.labels): raise ValueError("label invalide")
        if self.coordinates:
            if len(self.coordinates) != len(self.nodes): raise ValueError("coordonnées incompatibles")
            dim=len(self.coordinates[0])
            if dim == 0 or any(len(p)!=dim for p in self.coordinates): raise ValueError("dimensions incohérentes")
            for p in self.coordinates:
                for x in p: _finite(x, "coordonnée")
    def canonical_payload(self):
        return {"nodes":sorted(self.nodes), "edges":sorted(map(list,self.edges)), "labels":sorted(map(list,self.labels))}
    def signature(self):
        raw=json.dumps(self.canonical_payload(), sort_keys=True, separators=(",",":"), ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()

def contract_graph_barycentric(g: HolonymicGraph, rates: Sequence[float], d: float):
    _nonneg(d,"distance")
    if not g.coordinates: return g
    dim=len(g.coordinates[0])
    if len(rates)!=dim: raise ValueError("taux incompatibles")
    bar=[sum(p[k] for p in g.coordinates)/len(g.coordinates) for k in range(dim)]
    f=[math.exp(-r*d) for r in rates]
    coords=tuple(tuple(bar[k]+(p[k]-bar[k])*f[k] for k in range(dim)) for p in g.coordinates)
    return HolonymicGraph(g.nodes,g.edges,g.labels,coords)

@dataclass(frozen=True)
class RadialDomain:
    start_m: float; end_m: float
    def __post_init__(self):
        _nonneg(self.start_m,"début"); _nonneg(self.end_m,"fin")
        if self.end_m < self.start_m: raise ValueError("domaine inversé")

def radial_overlap_length(a: RadialDomain,b: RadialDomain): return max(0.0,min(a.end_m,b.end_m)-max(a.start_m,b.start_m))
def latent_availability(depth_m, decay_rate_per_m): _nonneg(depth_m,"profondeur"); _nonneg(decay_rate_per_m,"taux"); return math.exp(-decay_rate_per_m*depth_m)
def formation_energy(depth_m, base_energy_j, cost_j_per_m): _nonneg(depth_m,"profondeur"); _nonneg(base_energy_j,"énergie"); _nonneg(cost_j_per_m,"coût"); return base_energy_j+cost_j_per_m*depth_m
def reactivation_energy(depth_m, base, reconstruction, learning_rate, repetitions):
    for x,n in [(depth_m,"profondeur"),(base,"base"),(reconstruction,"reconstruction"),(learning_rate,"apprentissage")]: _nonneg(x,n)
    if repetitions<0: raise ValueError("répétitions négatives")
    return base+reconstruction/(1+learning_rate*repetitions)

# ---------------- Volumétrie intermodale ----------------
@dataclass(frozen=True)
class IntermodalVolumetryResult:
    support_volume_m3: float; effective_volume_m3: float; overlap_volume_m3: float
    delta_v_kick_m3: float; spatial_overlap_l1: float; mutual_information_bits: float

def _same(a,b,name):
    if len(a)!=len(b) or not a: raise ValueError(f"{name}: dimensions incompatibles ou vide")

def effective_volume(amplitudes: Sequence[float], voxel_volume_m3: float) -> float:
    _pos(voxel_volume_m3,"volume voxel")
    s=sum(abs(x) for x in amplitudes)
    return 0.0 if s<=EPS else voxel_volume_m3/(sum((abs(x)/s)**2 for x in amplitudes))

def _support(a, threshold): return [x > threshold for x in a]
def _volume(mask, voxel): return sum(mask)*voxel

def audit_intermodal_volumetry(visual, auditory, voxel_volume_m3, theta_vis=0.0, theta_aud=0.0, pre_kickback=None, post_kickback=None):
    _same(visual,auditory,"modalités"); _pos(voxel_volume_m3,"volume voxel")
    if pre_kickback is not None or post_kickback is not None:
        if pre_kickback is None or post_kickback is None: raise ValueError("cartes pré/post requises ensemble")
        _same(pre_kickback,post_kickback,"kickback")
    vm=_support(visual,theta_vis); am=_support(auditory,theta_aud)
    union=[v or a for v,a in zip(vm,am)]; overlap=[v and a for v,a in zip(vm,am)]
    s=sum(abs(x) for x in visual)+sum(abs(x) for x in auditory)
    l1=sum(min(abs(v),abs(a)) for v,a in zip(visual,auditory))/s if s>EPS else 0.0
    # MI discrète 2x2, descriptif et non causal
    tab=[[0,0],[0,0]]
    for v,a in zip(vm,am): tab[int(v)][int(a)]+=1
    n=len(vm); mi=0.0
    for i in range(2):
        for j in range(2):
            p=tab[i][j]/n; pi=sum(tab[i])/n; pj=sum(tab[k][j] for k in range(2))/n
            if p>0 and pi>0 and pj>0: mi += p*math.log2(p/(pi*pj))
    pre= _volume([x>0 for x in pre_kickback],voxel_volume_m3) if pre_kickback is not None else None
    post= _volume([x>0 for x in post_kickback],voxel_volume_m3) if post_kickback is not None else None
    return IntermodalVolumetryResult(_volume(union,voxel_volume_m3), (effective_volume(visual,voxel_volume_m3)+effective_volume(auditory,voxel_volume_m3))/2, _volume(overlap,voxel_volume_m3), None if pre is None else post-pre, l1, mi)

# ---------------- Q1/Q2/Q3 ----------------
@dataclass(frozen=True)
class Q1Result:
    v_measured_m3: float; null_mean_m3: float; null_std_m3: float; z_score: float; empirical_p_value: float
    icc: float|None; is_inconclusive: bool; is_falsified: bool; verdict: str

def q1_audit(signal, voxel_volume_m3, labels, surrogates, replicates=None, min_icc=.70, z_threshold=2.0):
    _same(signal,labels,"signal/labels")
    if len(surrogates)<2 or any(len(s)!=len(signal) for s in surrogates): raise ValueError("substituts de dimensions incohérentes")
    real=effective_volume(signal,voxel_volume_m3); null=[effective_volume(s,voxel_volume_m3) for s in surrogates]
    mean=sum(null)/len(null); sd=math.sqrt(sum((x-mean)**2 for x in null)/(len(null)-1)); z=(real-mean)/(sd if sd>EPS else EPS)
    p=(1+sum(x>=real for x in null))/(len(null)+1)
    informative=len(set(labels))>1
    if replicates is not None:
        if len(replicates)<2 or any(len(row)!=len(signal) for row in replicates): raise ValueError("réplicats incompatibles avec les cibles")
        icc=compute_icc_2_1(replicates); inconclusive=False; falsified=not(abs(z)>=z_threshold and informative and icc>=min_icc)
        verdict="PERTINENCE_OPERATIONNELLE" if not falsified else "REFUTE_CRITERE_Q1"
    else: icc=None; inconclusive=True; falsified=False; verdict="INDETERMINE_REPLICATS_ABSENTS"
    return Q1Result(real,mean,sd,z,p,icc,inconclusive,falsified,verdict)

def compute_icc_2_1(data):
    k=len(data); n=len(data[0]) if data else 0
    if k<2 or n<2 or any(len(x)!=n for x in data): raise ValueError("matrice ICC invalide")
    gm=sum(map(sum,data))/(k*n); tm=[sum(data[j][i] for j in range(k))/k for i in range(n)]; sm=[sum(r)/n for r in data]
    ssb=k*sum((x-gm)**2 for x in tm); ssj=n*sum((x-gm)**2 for x in sm); sst=sum((data[j][i]-gm)**2 for j in range(k) for i in range(n)); mse=max(0,sst-ssb-ssj)/((n-1)*(k-1))
    msb=ssb/(n-1); msj=ssj/(k-1); den=msb+(k-1)*mse+(k/n)*(msj-mse)
    return 0.0 if abs(den)<EPS else (msb-mse)/den

@dataclass(frozen=True)
class Q2Result:
    radius_m: float; u_dispersion_m: float; u_gradient_m: float; u_instrument_m: float; u_total_m: float; is_falsified: bool; verdict: str

def q2_audit(radii, threshold_t, noise_t, gradient_t_per_m, nominal_resolution_m, cross_session):
    if len(radii)<2 or len(cross_session)<2: raise ValueError("mesures insuffisantes")
    for r in list(radii)+list(cross_session): _pos(r,"rayon")
    for x,n in [(threshold_t,"seuil"),(noise_t,"bruit"),(gradient_t_per_m,"gradient"),(nominal_resolution_m,"résolution")]: _pos(x,n)
    mean=sum(radii)/len(radii); sd=math.sqrt(sum((x-mean)**2 for x in radii)/(len(radii)-1)); ug=noise_t/gradient_t_per_m; ui=nominal_resolution_m/math.sqrt(12); ut=math.sqrt(sd*sd+ug*ug+ui*ui); err=abs(mean-sum(cross_session)/len(cross_session))/mean
    ok=20*math.log10(threshold_t/noise_t)>=9.54 and ut<.25*mean and err<=.2
    return Q2Result(mean,sd,ug,ui,ut,not ok,"MESURABLE_METROLOGIQUEMENT" if ok else "REFUTE_RESOLUTION_INSUFFISANTE")

@dataclass(frozen=True)
class Q3Result:
    r: float; p_value: float; delta_aicc: float; is_inconclusive: bool; is_falsified: bool; verdict: str

def q3_audit(vp,reports):
    _same(vp,reports,"Q3"); n=len(vp)
    if n<6: raise ValueError("au moins 6 observations")
    mv=sum(vp)/n; mr=sum(reports)/n; cv=sum((x-mv)*(y-mr) for x,y in zip(vp,reports)); vv=sum((x-mv)**2 for x in vp); vr=sum((y-mr)**2 for y in reports); r=cv/math.sqrt(vv*vr) if vv>0 and vr>0 else 0.0
    # AICc comparatif; p-value volontairement descriptive via seuil de protocole absent
    pred=[mr+(cv/vv)*(x-mv) if vv else mr for x in vp]; s0=sum((y-mr)**2 for y in reports)/n; s1=sum((y-p)**2 for y,p in zip(reports,pred))/n
    a0=n*math.log(max(s0,EPS))+4+12/(n-3); a1=n*math.log(max(s1,EPS))+6+24/(n-4)
    return Q3Result(r,float("nan"),a0-a1,True,False,"ASSOCIATION_COMPORTEMENTALE_NON_CONCLUSIVE_SANS_NEURONAL")

# ---------------- attention et persistance H0/H1 ----------------
def audit_attention(state, weights, gains, threshold_actualized=.05, threshold_latent=.05):
    _same(state,weights,"attention"); _same(state,gains,"attention")
    _nonneg(threshold_actualized,"seuil actualisé"); _nonneg(threshold_latent,"seuil latent")
    for w in weights:
        if not math.isfinite(w) or not 0<=w<=1: raise ValueError("poids hors [0,1]")
    for x in state: _finite(x,"état")
    for g in gains: _nonneg(g,"gain")
    act=[w*x for w,x in zip(weights,state)]; lat=[(1-w)*x for w,x in zip(weights,state)]; ea=sum(x*x for x in act); el=sum(x*x for x in lat); maint=sum(g*x*x for g,x in zip(gains,lat))
    return {"norm_actualized_sq":ea,"norm_latent_sq":el,"maintenance_model_energy":maint,"coexisting":ea>threshold_actualized and maint>threshold_latent}

def persistence_h0_h1(points):
    if not points: return {0:[],1:[]}
    dim=len(points[0])
    if dim==0 or any(len(p)!=dim for p in points): raise ValueError("coordonnées incohérentes")
    n=len(points); d=lambda a,b: math.sqrt(sum((a[k]-b[k])**2 for k in range(dim)))
    sims=[((i,),0.0) for i in range(n)]
    for i in range(n):
        for j in range(i+1,n): sims.append(((i,j),d(points[i],points[j])))
    for i in range(n):
        for j in range(i+1,n):
            for k in range(j+1,n): sims.append(((i,j,k),max(d(points[i],points[j]),d(points[i],points[k]),d(points[j],points[k]))))
    sims.sort(key=lambda x:(x[1],len(x[0]))); idx={s:i for i,(s,_) in enumerate(sims)}; boundaries=[]
    for s,_ in sims:
        if len(s)==1: boundaries.append(set())
        elif len(s)==2: boundaries.append({idx[(s[0],)],idx[(s[1],)]})
        else: boundaries.append({idx[tuple(x)] for x in ((s[0],s[1]),(s[0],s[2]),(s[1],s[2]))})
    reduced={}; pivot={}; intervals={0:[],1:[]}; births=set()
    for j,col0 in enumerate(boundaries):
        col=set(col0)
        while col:
            p=max(col)
            if p not in pivot: pivot[p]=j; reduced[j]=col; break
            col ^= reduced[pivot[p]]
        if not col: births.add(j)
    for p,j in pivot.items():
        dim=len(sims[p][0])-1
        if dim in intervals and sims[j][1] > sims[p][1] + EPS: intervals[dim].append((sims[p][1],sims[j][1]))
    for b in births:
        dim=len(sims[b][0])-1
        if dim in intervals and b not in pivot: intervals[dim].append((sims[b][1],math.inf))
    return intervals

# ---------------- tests ----------------
class TestAudit(unittest.TestCase):
    def test_volumetry(self):
        r=audit_intermodal_volumetry([1,0,1],[1,1,0],1.0); self.assertEqual(r.overlap_volume_m3,1.0); self.assertGreaterEqual(r.spatial_overlap_l1,0)
    def test_q1_dimensions_and_indeterminate(self):
        r=q1_audit([1,2],1,[1,0],[[1,1],[2,2]]); self.assertTrue(r.is_inconclusive); self.assertFalse(r.is_falsified)
        with self.assertRaises(ValueError): q1_audit([1,2],1,[1,0],[[1,1,1],[2,2,2]])
    def test_q2_validation(self):
        with self.assertRaises(ValueError): q2_audit([0,1],1,1,1,1,[1,1])
    def test_q3_not_falsified(self): self.assertFalse(q3_audit([1,2,3,4,5,6],[1,2,3,4,5,6]).is_falsified)
    def test_h1_square(self):
        p=persistence_h0_h1([(0,0),(1,0),(1,1),(0,1)]); self.assertEqual(len(p[0]),4); self.assertEqual(len(p[1]),1)
    def test_attention_bounds(self):
        with self.assertRaises(ValueError): audit_attention([1],[1.1],[1])
    def test_translation(self):
        a=HolonymicGraph(("a","b"),(("a","b"),),(),((0,0),(2,0))); b=HolonymicGraph(("a","b"),(("a","b"),),(),((100,0),(102,0)))
        x=contract_graph_barycentric(a,(.5,.5),1).coordinates; y=contract_graph_barycentric(b,(.5,.5),1).coordinates; self.assertAlmostEqual(x[1][0]-x[0][0],y[1][0]-y[0][0])

if __name__ == "__main__":
    result=unittest.main(verbosity=2, exit=False)
    raise SystemExit(0 if result.result.wasSuccessful() else 1)
