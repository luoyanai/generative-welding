"""Volume-constrained, quasi-static capillary sections of a connected weld.

This minimizes surface + gravitational potential energy in a small smooth
curve family. Fusion-front limits come from the thermal phase model. It is not
Navier–Stokes, MHD or a model of arc-pressure/keyhole dynamics. SI throughout.
"""
from functools import lru_cache
import math
import numpy as np


def area_centroid(points):
    q=np.asarray(points,float);r=np.roll(q,-1,axis=0)
    c=q[:,0]*r[:,1]-q[:,1]*r[:,0];signed=.5*c.sum()
    if abs(signed)<1e-20:return 0.,np.zeros(2)
    centroid=((q+r)*c[:,None]).sum(0)/(6*signed)
    return abs(float(signed)),centroid


def _bezier(P0,P1,P2,P3,t):
    t=t[:,None];return (1-t)**3*P0+3*(1-t)**2*t*P1+3*(1-t)*t*t*P2+t**3*P3


def _fillet_candidate(A,L1,L2,handle1,handle2,gamma,rho,g):
    t=np.linspace(0,1,25);a=np.array([-1,1])/math.sqrt(2);b=np.array([1,1])/math.sqrt(2)
    top=_bezier(a*L1,a*L1*(1-handle1),b*L2*(1-handle2),b*L2,t)
    polygon=np.r_[top,[[0,0]]];A0,_=area_centroid(polygon)
    bubble=16*t*t*(1-t)*(1-t)
    test=top.copy();test[:,1]+=bubble*.001
    A1,_=area_centroid(np.r_[test,[[0,0]]])
    gain=(A1-A0)/.001
    if gain<=0:return None
    crown=(A-A0)/gain;top[:,1]+=bubble*crown
    # The free surface must stay in the air wedge; root penetration is
    # supplied separately inside the actually molten parent metal.
    if np.min(top[:,1]-abs(top[:,0])) < -2e-8:return None
    actual,C=area_centroid(np.r_[top,[[0,0]]])
    length=np.linalg.norm(np.diff(top,axis=0),axis=1).sum()
    energy=gamma*(length-L1-L2)-rho*actual*np.dot(g,C)
    return top,float(energy),actual,C


@lru_cache(maxsize=32768)
def _fillet_cached(Aq,L1q,L2q,gxq,gzq):
    A=Aq*2e-8;L1max=L1q*.00005;L2max=L2q*.00005;g=np.array([gxq,gzq])*.5
    best=None;gamma=1.5;rho=7000.
    # Toe positions remain within the connected melted-parent footprint.
    for f in (.20,.40,.60,.80,1.):
        L1=max(.0001,L1max*f);L2=max(.0001,L2max*f)
        for h1 in (.16,.38,.62,.84):
            for h2 in (.16,.38,.62,.84):
                candidate=_fillet_candidate(A,L1,L2,h1,h2,gamma,rho,g)
                if candidate is not None and (best is None or candidate[1]<best[1]):best=(candidate[0],candidate[1],candidate[2],candidate[3],L1,L2,h1,h2)
    if best is None:
        L=max(math.sqrt(A/.30),.0001)
        candidate=_fillet_candidate(A,L,L,.38,.38,gamma,rho,g)
        if candidate is None:
            candidate=_fillet_candidate(A,L,L,.16,.16,gamma,rho,g)
        if candidate is None:raise RuntimeError('No nonintersecting fillet section')
        best=(*candidate,L,L,.38,.38)
    return best


def solve_section(wire_area,mode='cap',left_wet_m=.003,right_wet_m=.003,
                  fusion_depth_m=.001,plate_thickness_m=.003,gap_m=0.,
                  gravity_cross=(0,-9.81),centroid_m=0.,sigma=1.5,root_fill_area=None):
    """Return C1 top surface, buried root, and explicit wire-volume accounts.

    For a butt gap, molten wire first fills the penetrated gap. Root volume
    already occupied by parent metal is never charged as extra filler volume.
    For a fillet, the exterior curve's area is exactly retained wire area.
    """
    A=max(float(wire_area),0.);g=np.asarray(gravity_cross,float)
    if A<1e-12:
        n=25;return dict(top=np.zeros((n,2)),root=np.zeros((3,2)),exterior_area=0.,root_gap_area=0.,wire_area=A,energy_J_m=0.,toe_widths=(0.,0.))
    depth=max(0.,min(float(fusion_depth_m),float(plate_thickness_m)))
    if mode=='cap':
        gap=max(0,float(gap_m));root_area=min(A,gap*depth) if root_fill_area is None else min(A,max(0.,float(root_fill_area)),gap*plate_thickness_m)
        depth=root_area/gap if gap>1e-9 else depth
        above=max(0,A-root_area)
        wl=max(gap*.55,min(float(left_wet_m),.012));wr=max(gap*.55,min(float(right_wet_m),.012))
        # Full mass cannot occupy a zero wetting footprint; a wire drop may
        # initially be convex before the computed parent melt front expands.
        minimum=.00020
        wl=max(wl,minimum);wr=max(wr,minimum)
        u=np.linspace(-1,1,25);x=np.where(u<0,u*wl,u*wr)
        best=None
        for beta in (-.4,0.,.6,1.2):
            for skew in (-.18,0.,.18):
                shape=(1-u*u)**2*(1+beta*u*u)*(1+skew*u)
                integral=float(np.trapz(shape,x));h=above/max(integral,1e-15)
                top=np.c_[x,shape*h]
                actual,C=area_centroid(np.r_[top,[[wr,0],[-wl,0]]])
                E=sigma*(np.linalg.norm(np.diff(top,axis=0),axis=1).sum()-wl-wr)-7000*actual*np.dot(g,C)
                if best is None or E<best[0]:best=(E,top,actual)
        E,top,actual=best
        # Ends are tangent to both mother faces; buried root enters only the
        # measured molten depth. UNION removes overlap inside either plate.
        root=np.array([[gap*.5,-depth],[0.,-depth],[-gap*.5,-depth]])
        return dict(top=top,root=root,exterior_area=actual,root_gap_area=root_area,wire_area=A,energy_J_m=E,toe_widths=(wl,wr))
    # Fillet legs are determined by actual connected melt-front reach. The
    # bounded curve family minimizes sigma*surface - wetting + gravity.
    scale=max(math.sqrt(A/.30),.0002)
    L1=max(float(left_wet_m),.0002);L2=max(float(right_wet_m),.0002)
    key=(max(1,round(A/2e-8)),max(2,round(L1/.00005)),max(2,round(L2/.00005)),round(g[0]/.5),round(g[1]/.5))
    top,E,_,_,toe1,toe2,h1,h2=_fillet_cached(*key)
    # Re-solve crown at the exact, unquantized wire area. This eliminates
    # lookup quantization from mass balance while retaining smooth toe slopes.
    candidate=_fillet_candidate(A,toe1,toe2,h1,h2,1.5,7000.,g)
    if candidate is not None:top,E,actual,_=candidate
    else:
        actual,_=area_centroid(np.r_[top,[[0,0]]]);factor=math.sqrt(A/actual);top=top*factor;actual=A
    # Buried root points are inside both parent bodies, below the initial
    # corner. They are not exposed as a floating lower face or counted twice.
    d=max(.000035,min(depth,.0015));root=np.array([[d*.25,-d],[0.,-d],[-d*.25,-d]])
    return dict(top=top,root=root,exterior_area=actual,root_gap_area=0.,wire_area=A,energy_J_m=E,toe_widths=(toe1,toe2))
