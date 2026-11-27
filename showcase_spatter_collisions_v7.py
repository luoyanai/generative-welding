"""Actual-CAD CCD contacts for the bounded welding particle pools."""
import math
import numpy as np

_TABLE_BVH=None

class SpatterCollisionMixin:
    def set_spatter_workpieces(self,parts):
        from mathutils.bvhtree import BVHTree
        vertices=[];faces=[]
        for obj in parts:
            base=len(vertices);vertices.extend([tuple(v.co) for v in obj.data.vertices])
            faces.extend([tuple(base+i for i in p.vertices) for p in obj.data.polygons])
        self._particle_parent_bvh=BVHTree.FromPolygons(vertices,faces,epsilon=1e-7) if faces else None
        self._particle_deposit_bvh=None;self._particle_surface_dirty=True
        return self

    def _particle_frame(self,time):
        world=self.part_matrix.copy();world[:3,3]+=self.offset
        previous=getattr(self,'_particle_previous_world',None);dt=time-getattr(self,'_particle_previous_time',time)
        self._particle_omega=np.zeros(3);self._particle_linear=np.zeros(3)
        if previous is not None and 1e-7<dt<.2:
            delta=world[:3,:3]@previous[:3,:3].T;theta=math.acos(float(np.clip((np.trace(delta)-1)/2,-1,1)))
            if theta>1e-8:
                axis=np.array([delta[2,1]-delta[1,2],delta[0,2]-delta[2,0],delta[1,0]-delta[0,1]])/(2*math.sin(theta))
                self._particle_omega=axis*theta/dt
            self._particle_linear=(world[:3,3]-previous[:3,3])/dt
        self._particle_world=world;self._particle_previous_world=world.copy();self._particle_previous_time=time

    def _trace_particle(self,start,end,radius,time):
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree
        import bpy
        global _TABLE_BVH
        start=np.asarray(start,float);end=np.asarray(end,float);delta=end-start;length=float(np.linalg.norm(delta))
        if length<1e-12:return None
        direction=delta/length;world=self._particle_world;R=world[:3,:3];translation=world[:3,3]
        if getattr(self,'_particle_surface_dirty',False):
            mesh=self.deposit.data
            self._particle_deposit_bvh=BVHTree.FromPolygons([tuple(v.co) for v in mesh.vertices],[tuple(p.vertices) for p in mesh.polygons],epsilon=1e-7) if len(mesh.polygons) else None
            self._particle_surface_dirty=False
        candidates=[]
        def query(bvh,rotation,origin,kind):
            if bvh is None:return
            local_start=rotation.T@(start-origin);local_direction=rotation.T@direction
            hit,normal,face,distance=bvh.ray_cast(Vector(local_start.tolist()),Vector(local_direction.tolist()),length+radius)
            if hit is None:return
            n=rotation@np.asarray(normal,float);n/=max(np.linalg.norm(n),1e-12)
            if n@direction>0:n=-n
            cosine=max(1e-5,-float(n@direction));fraction=(float(distance)-radius/cosine)/length
            if fraction<-.05 or fraction>1+1e-6:return
            fraction=float(np.clip(fraction,0,1));center=start+delta*fraction
            point=rotation@np.asarray(hit,float)+origin
            center+=(radius-float((center-point)@n))*n
            velocity=np.zeros(3);T=293.15;local=None
            if kind=='part':
                velocity=self._particle_linear+np.cross(self._particle_omega,point-translation)
                p=R.T@(point-translation);i=int(np.argmin(np.sum((self.points-p)**2,axis=1)))
                u=float((p-self.points[i])@self.bases[i,1])*(1 if self.cap else math.sqrt(2))
                T=float(self.field.sample(time,self.s[i],u));local=R.T@(center-translation)
            candidates.append(dict(point=center,normal=n,fraction=fraction,velocity=velocity,temperature_K=T,local_point=local,kind=kind))
        query(getattr(self,'_particle_parent_bvh',None),R,translation,'part')
        query(getattr(self,'_particle_deposit_bvh',None),R,translation,'part')
        if _TABLE_BVH is None:
            mesh=bpy.data.meshes.get('V5SharedPerforatedSteelTable')
            if mesh is not None:_TABLE_BVH=BVHTree.FromPolygons([tuple(v.co) for v in mesh.vertices],[tuple(p.vertices) for p in mesh.polygons],epsilon=1e-7)
        if _TABLE_BVH is not None:query(_TABLE_BVH,np.eye(3),self.offset,'table')
        elif start[2]>=self.offset[2]+radius and end[2]<self.offset[2]+radius:
            f=(start[2]-self.offset[2]-radius)/max(start[2]-end[2],1e-12);p=start+delta*f
            if abs(p[0]-self.offset[0])<=.9 and abs(p[1]-self.offset[1])<=.8:
                candidates.append(dict(point=p,normal=np.array([0,0,1.]),fraction=f,kind='table'))
        floor=self.offset[2]-.82
        if start[2]>=floor+radius and end[2]<floor+radius:
            f=(start[2]-floor-radius)/max(start[2]-end[2],1e-12)
            candidates.append(dict(point=start+delta*f,normal=np.array([0,0,1.]),fraction=f,kind='floor'))
        return min(candidates,key=lambda q:q['fraction']) if candidates else None
