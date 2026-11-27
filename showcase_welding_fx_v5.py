"""Blender weld appearance driven by coupled electrical/mass/enthalpy fields.

The same continuous closed deposit becomes liquid, freezes and cools according
to the computed temperature/melt fraction. No separate glowing tube or cosmetic
exponential cooling. Cross-section comes from integrated retained wire volume.
Hero stations use the actual-CAD 3D enthalpy field with mass-conserving
quasistatic capillary reconstruction; backgrounds use the documented reduced
thermal model. Neither model claims free-surface CFD/MHD.

Constructor seam/outward are PART LOCAL. update contact/tip/normal are CELL
LOCAL WORLD coordinates; offset places the cell. Optional part_transform maps
part coordinates to cell coordinates (rotates attached deposit/HAZ only).
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from thermal_process_v5 import MAGProcess,ThermalField,build_field,steel_enthalpy
from showcase_fusion_surface_v7 import FusionSurfaceMixin
from showcase_spatter_collisions_v7 import SpatterCollisionMixin
from weld_spatter_v7 import advance as advance_spatter,shutter_positions
from showcase_welding_fx import _unit,_sample_path,_surface_basis,_link_object,_unit_sphere_mesh


def _attribute(mesh,name,kind,values):
    item=mesh.attributes.get(name) or mesh.attributes.new(name,kind,'POINT')
    values=np.asarray(values,np.float32)
    item.data.foreach_set('color' if kind=='FLOAT_COLOR' else 'value',values.ravel())


def _visible_rgb(temp):
    # Planck radiance at RGB representative wavelengths, relative to 2000 K
    # red. Intensity, not just a blackbody hue lookup, falls with temperature.
    T=np.maximum(np.asarray(temp,float),293.15)[...,None]
    w=np.array([650e-9,550e-9,450e-9])
    rgb=1/(w**5*np.expm1(np.minimum(1.4387769e-2/(w*T),150)))
    reference=1/(650e-9**5*np.expm1(1.4387769e-2/(650e-9*2000)))
    return np.minimum(rgb/reference*.85,150).astype(np.float32)


def _thermal_material(name,overlay=False):
    import bpy
    cache_name=('V5 shared thermal deposit' if name.endswith('_TemperatureDrivenDeposit') else 'V5 shared thermal base surface' if name.endswith('_ThermalBaseMetal') else name)
    if bpy.data.materials.get(cache_name):return bpy.data.materials[cache_name]
    m=bpy.data.materials.new(cache_name);m.use_nodes=True
    n,l=m.node_tree.nodes,m.node_tree.links;n.clear()
    out=n.new('ShaderNodeOutputMaterial');surface=n.new('ShaderNodeBsdfPrincipled')
    surface.inputs['Metallic'].default_value=.84
    surface.inputs['Base Color'].default_value=(.24,.25,.27,1)
    def attr(name):
        a=n.new('ShaderNodeAttribute');a.attribute_name=name;return a
    melt=attr('liquid_fraction');temp=attr('temperature_K');emission=attr('thermal_emission')
    l.new(emission.outputs['Color'],surface.inputs['Emission Color'])
    valid=n.new('ShaderNodeMath');valid.operation='GREATER_THAN';valid.inputs[1].default_value=250.
    l.new(temp.outputs['Fac'],valid.inputs[0]);l.new(valid.outputs[0],surface.inputs['Emission Strength'])
    rough=n.new('ShaderNodeMapRange');rough.inputs['To Min'].default_value=.48 if overlay else .60;rough.inputs['To Max'].default_value=.14
    l.new(melt.outputs['Fac'],rough.inputs['Value']);l.new(rough.outputs[0],surface.inputs['Roughness'])
    coords=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value=2100;noise.inputs['Detail'].default_value=2.;noise.inputs['Roughness'].default_value=.62
    l.new(coords.outputs['Object'],noise.inputs['Vector'])
    strength=n.new('ShaderNodeMath');strength.operation='SUBTRACT';strength.inputs[0].default_value=.09 if overlay else .34
    mult=n.new('ShaderNodeMath');mult.operation='MULTIPLY';mult.inputs[1].default_value=.09 if overlay else .34
    l.new(melt.outputs['Fac'],mult.inputs[0]);l.new(mult.outputs[0],strength.inputs[1])
    bump=n.new('ShaderNodeBump');bump.inputs['Distance'].default_value=.000012 if overlay else .00018
    height=noise.outputs['Fac'];normal_strength=strength.outputs[0]
    if not overlay:
        # Sub-grid normal relief, fixed to PART s/u coordinates after freezing.
        # Weak disordered flow lines are an appearance approximation, not CFD
        # or a fabricated millimetre pitch derived from the 150 Hz pulse.
        frame=attr('weld_surface_coordinates');split=n.new('ShaderNodeSeparateXYZ');l.new(frame.outputs['Vector'],split.inputs[0])
        def math_node(operation,a,b=None):
            node=n.new('ShaderNodeMath');node.operation=operation
            l.new(a,node.inputs[0]) if hasattr(a,'node') else setattr(node.inputs[0],'default_value',a)
            if b is not None:l.new(b,node.inputs[1]) if hasattr(b,'node') else setattr(node.inputs[1],'default_value',b)
            return node.outputs[0]
        coarse=n.new('ShaderNodeTexNoise');coarse.inputs['Scale'].default_value=330.;coarse.inputs['Detail'].default_value=2.
        l.new(coords.outputs['Object'],coarse.inputs['Vector'])
        phase=math_node('MULTIPLY',split.outputs['X'],2*math.pi/.00065)
        curved=math_node('MULTIPLY',math_node('MULTIPLY',split.outputs['Y'],split.outputs['Y']),6e5)
        phase=math_node('ADD',phase,curved)
        phase=math_node('ADD',phase,math_node('MULTIPLY',coarse.outputs['Fac'],5.))
        wave=math_node('ADD',math_node('MULTIPLY',math_node('SINE',phase),.5),.5)
        height=math_node('ADD',math_node('MULTIPLY',noise.outputs['Fac'],.40),math_node('MULTIPLY',wave,.60))
        normal_strength=math_node('MULTIPLY',strength.outputs[0],split.outputs['Z'])
        solid=math_node('SUBTRACT',1.,melt.outputs['Fac'])
        cold_rough=math_node('ADD',.53,math_node('MULTIPLY',coarse.outputs['Fac'],.14))
        l.new(math_node('ADD',math_node('MULTIPLY',cold_rough,solid),math_node('MULTIPLY',melt.outputs['Fac'],.14)),surface.inputs['Roughness'])
        l.new(math_node('ADD',.76,math_node('MULTIPLY',melt.outputs['Fac'],.14)),surface.inputs['Metallic'])
        oxide=n.new('ShaderNodeValToRGB');oxide.color_ramp.elements[0].position=.18;oxide.color_ramp.elements[0].color=(.105,.112,.119,1)
        oxide.color_ramp.elements[1].position=.78;oxide.color_ramp.elements[1].color=(.21,.22,.23,1)
        patch=oxide.color_ramp.elements.new(.90);patch.color=(.14,.135,.125,1)
        l.new(coarse.outputs['Fac'],oxide.inputs[0])
        tint=n.new('ShaderNodeMixRGB');tint.inputs[2].default_value=(.24,.25,.27,1)
        l.new(melt.outputs['Fac'],tint.inputs[0]);l.new(oxide.outputs['Color'],tint.inputs[1]);l.new(tint.outputs['Color'],surface.inputs['Base Color'])
    l.new(height,bump.inputs['Height']);l.new(normal_strength,bump.inputs['Strength']);l.new(bump.outputs[0],surface.inputs['Normal'])
    if overlay:
        oxide=attr('oxide_color');l.new(oxide.outputs['Color'],surface.inputs['Base Color'])
        alpha=attr('thermal_alpha');transparent=n.new('ShaderNodeBsdfTransparent');mix=n.new('ShaderNodeMixShader')
        l.new(alpha.outputs['Fac'],mix.inputs[0]);l.new(transparent.outputs[0],mix.inputs[1]);l.new(surface.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
    else:l.new(surface.outputs[0],out.inputs['Surface'])
    return m


def _emission_material(name,color,strength,transparent=False):
    import bpy
    m=bpy.data.materials.new(name);m.use_nodes=True;n,l=m.node_tree.nodes,m.node_tree.links;n.clear()
    out=n.new('ShaderNodeOutputMaterial');em=n.new('ShaderNodeEmission')
    em.inputs['Color'].default_value=(*color,1);em.inputs['Strength'].default_value=strength
    if transparent:
        tr=n.new('ShaderNodeBsdfTransparent');mix=n.new('ShaderNodeMixShader');mix.inputs[0].default_value=.09
        l.new(tr.outputs[0],mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
    else:l.new(em.outputs[0],out.inputs['Surface'])
    return m,em


class WeldingFX(FusionSurfaceMixin,SpatterCollisionMixin):
    def __init__(self,name,seam_points,outward,offset=(0,0,0),process=None,quality='hero',seed=27,collection=None):
        import bpy
        self.name=str(name);self.offset=np.asarray(offset,float);self.seed=int(seed);self.card=dict(process or {});self.quality=quality
        self.process=MAGProcess(self.card)
        self.collection=collection or bpy.data.collections.new(name+'_ThermalWeldV5')
        if collection is None:bpy.context.scene.collection.children.link(self.collection)
        seam=np.asarray(seam_points,float);norm=np.asarray(outward,float)
        if norm.shape==(3,):norm=np.tile(norm,(len(seam),1))
        self.points,self.normals,self.s=_sample_path(seam,norm,.00045 if quality=='hero' else .0007)
        self.length=float(self.s[-1]);self.closed=bool(self.card.get('closed_seam',np.linalg.norm(seam[0]-seam[-1])<1e-5))
        if self.closed:
            self.points,self.normals,self.s=self.points[:-1],self.normals[:-1],self.s[:-1]
        self.card['closed_seam']=self.closed
        path=self.card.get('thermal_cache_path')
        if path is None:path=build_field(seam,self.card)
        with np.load(path) as header:version=int(__import__('json').loads(str(header['params'])).get('model_version',__import__('json').loads(str(header['params'])).get('version',5)))
        if version>=7:
            from phase_field_v7 import ThermalField as FieldClass
        elif version>=6:
            from thermal_process_v6 import ThermalField as FieldClass
        else:FieldClass=ThermalField
        self.field=FieldClass(path);self.thermal_cache_path=str(path)
        self.is_weaving=bool(hasattr(self.field,'section') and np.max(abs(np.asarray(self.field.schedule.get('across_m',[0.]))))>1e-5)
        self.bases=np.asarray([_surface_basis(self.points[(i+1)%len(self.points)]-self.points[(i-1)%len(self.points)] if self.closed else self.points[min(i+1,len(self.points)-1)]-self.points[max(0,i-1)],normal) for i,normal in enumerate(self.normals)])
        if self.closed:
            self.curvature=(np.roll(self.bases[:,0],-1,axis=0)-np.roll(self.bases[:,0],1,axis=0))/(2*self.length/len(self.points))
        else:
            self.curvature=np.gradient(self.bases[:,0],self.s,axis=0)
        self.cap=float(np.mean(abs(self.normals[:,2])))>.96
        self._build_geometry()
        self.core_mat,self.core_shader=_emission_material(name+'_CompactArc',(0.72,.84,1.),40)
        self.plasma_mat,self.plasma_shader=_emission_material(name+'_DiffusePlasma',(.20,.39,1.),18,True)
        self.core=self._sphere('ArcAttachment',self.core_mat);self.plasma=self._sphere('TaperedPlasma',self.plasma_mat)
        light=bpy.data.lights.new(name+'_ArcReflectedLight','POINT');light.color=(.56,.73,1.);light.energy=0;light.shadow_soft_size=.0045
        self.light=_link_object(name+'_ArcReflectedLight',light,self.collection)
        self.hot_materials=[]
        for i,T in enumerate(np.linspace(500,2200,24)):
            matname='V5 shared metal droplet %02d'%i
            if bpy.data.materials.get(matname):
                self.hot_materials.append(bpy.data.materials[matname]);continue
            mat=_thermal_material(matname)
            # Cached sphere materials receive constant-temperature attributes
            # via per-object color-independent conventional shader values.
            n,l=mat.node_tree.nodes,mat.node_tree.links
            surf=next(x for x in n if x.type=='BSDF_PRINCIPLED')
            for socket in ('Emission Color','Emission Strength','Roughness','Normal','Base Color','Metallic'):
                for link in list(surf.inputs[socket].links):l.remove(link)
            surf.inputs['Emission Strength'].default_value=1.
            surf.inputs['Base Color'].default_value=(.20,.21,.22,1);surf.inputs['Metallic'].default_value=.86 if T>1720 else .76
            rgb=_visible_rgb(T);surf.inputs['Emission Color'].default_value=(*rgb,1);surf.inputs['Roughness'].default_value=.17 if T>1720 else .44
            self.hot_materials.append(mat)
        self.drops=[self._sphere('TransferDrop%02d'%i,self.hot_materials[19]) for i in range(4)]
        self.bridge=self._sphere('ShortCircuitWireNeck',self.hot_materials[18])
        self.particles=[dict(obj=self._sphere('PhysicalSpatter%02d'%i,self.hot_materials[20]),streak=self._streak('ShutterTrace%02d'%i),birth=-100.,life=.24,origin=np.zeros(3),velocity=np.zeros(3),radius=.00012) for i in range(192 if quality=='hero' else 24)]
        self.fume=[dict(obj=self._sphere('BuoyantFume%02d'%i,self._fume_material()),birth=-100.,origin=np.zeros(3)) for i in range(4 if quality=='hero' else 0)]
        self._reset_spatter_statistics()
        self.last_fume_event=None
        self.last_time=None;self.next_particle=0;self.last_transfer_event=None;self.part_matrix=np.eye(4);self._last_part_world=None
        self.last_diagnostics={}
        self._last_field_time=None;self._last_field_result=None
        self._last_geometry_area=None;self._last_geometry_liquid=None;self._last_across=None
        self._enthalpy_T=np.linspace(293.15,3000,4096);self._enthalpy_h=steel_enthalpy(self._enthalpy_T)

    def _reset_spatter_statistics(self):
        self._spatter_stats=dict(emitted=0,volume_m3=0.,family_count=[0,0],family_volume_m3=[0.,0.],
            diameter_min_m=0.,diameter_max_m=0.,diameter_sum_m=0.,pool_exhaustions=0,
            peak_live=0,event_volume_residual_m3=0.,diameter_bin_upper_um=[40,60,80,100,140,200,350,500],diameter_bin_count=[0]*9)

    def _spatter_slot(self,birth):
        for j in range(len(self.particles)):
            i=(self.next_particle+j)%len(self.particles);particle=self.particles[i]
            if particle['birth']+particle['life']<=birth or (particle.get('sim',{}).get('birth')==particle['birth'] and particle.get('sim',{}).get('absorbed',False)):
                self.next_particle=(i+1)%len(self.particles);return particle
        self._spatter_stats['pool_exhaustions']+=1
        i=min(range(len(self.particles)),key=lambda j:self.particles[j]['birth'])
        self.next_particle=(i+1)%len(self.particles);return self.particles[i]

    def _sphere(self,suffix,material):
        obj=_link_object(self.name+'_'+suffix,_unit_sphere_mesh(),self.collection)
        if len(obj.data.materials)==0:obj.data.materials.append(material)
        obj.material_slots[0].link='OBJECT';obj.material_slots[0].material=material
        self._hide(obj,True);return obj

    def _hide(self,obj,hidden):
        hidden=bool(hidden)
        if not hasattr(self,'_visibility_states'):self._visibility_states={}
        if self._visibility_states.get(obj) is hidden:return
        obj.hide_render=hidden;obj.hide_set(hidden)
        self._visibility_states[obj]=hidden

    def _build_geometry(self):
        import bpy
        count=len(self.points);u=np.linspace(-1,1,11)
        if self.cap:
            top=np.column_stack([u,.34*np.sqrt(np.maximum(0,1-u*u))])
            profile=np.r_[top,[[1.,-.045],[0.,-.075],[-1.,-.045]]]
        else:
            top=np.column_stack([u/math.sqrt(2),np.full(len(u),1/math.sqrt(2))+.10*np.sin((u+1)*math.pi/2)])
            profile=np.r_[top,[[0.,-.055]]]
        self.profile=profile;self.span=len(profile)
        x,z=profile.T
        self.profile_area=abs(float(np.sum(x*np.roll(z,-1)-z*np.roll(x,-1))*.5))
        self.top_count=len(u)
        faces=[]
        for i in range(count if self.closed else count-1):
            nxt=(i+1)%count
            for j in range(self.span):
                k=i*self.span+j;b=i*self.span+(j+1)%self.span
                faces.append((k,b,nxt*self.span+(j+1)%self.span,nxt*self.span+j))
        if not self.closed:
            faces.append(tuple(range(self.span-1,-1,-1)))
            faces.append(tuple((count-1)*self.span+j for j in range(self.span)))
        mesh=bpy.data.meshes.new(self.name+'_ClosedMassDeposit')
        mesh.from_pydata(np.repeat(self.points,self.span,axis=0).tolist(),[],faces);mesh.update()
        mesh.materials.append(_thermal_material(self.name+'_TemperatureDrivenDeposit'))
        self.deposit=_link_object(self.name+'_RootFilledDeposit',mesh,self.collection)
        for p in mesh.polygons:p.use_smooth=True
        self.deposit_faces=faces
        self.deposit_quads=np.asarray([f for f in faces if len(f)==4],np.int32)
        # HAZ and base-metal melting live on the actual adjoining faces.
        self.haz_u=np.linspace(-.009,.009,37)
        verts=[]
        for p,(_,side,normal) in zip(self.points,self.bases):
            for cross in self.haz_u:
                move=side*cross if self.cap else (normal+np.sign(cross)*side)*abs(cross)/math.sqrt(2)
                verts.append(p+move+normal*.000025)
        hfaces=[];width=len(self.haz_u)
        for i in range(count if self.closed else count-1):
            nxt=(i+1)%count
            for j in range(width-1):k=i*width+j;hfaces.append((k,k+1,nxt*width+j+1,nxt*width+j))
        mesh=bpy.data.meshes.new(self.name+'_BaseMetalThermalSurface');mesh.from_pydata(np.asarray(verts).tolist(),[],hfaces);mesh.update()
        mesh.materials.append(_thermal_material(self.name+'_ThermalBaseMetal',True))
        self.haz=_link_object(self.name+'_BaseMetalThermalSurface',mesh,self.collection)
        for p in mesh.polygons:p.use_smooth=True
        self.haz_positions=np.asarray(verts,float)

    def set_part_transform(self,transform=None):
        from mathutils import Matrix
        self.part_matrix=np.eye(4) if transform is None else np.asarray(transform,float)
        world=self.part_matrix.copy();world[:3,3]+=self.offset
        if self._last_part_world is not None and np.array_equal(world,self._last_part_world):return
        self._last_part_world=world.copy()
        self.deposit.matrix_world=Matrix(world.tolist());self.haz.matrix_world=Matrix(world.tolist())

    def _temperature_attributes(self,mesh,temperature,peak=None,alpha=None,liquid_fraction=None):
        T=np.asarray(temperature,float).ravel();liquid=np.clip((T-1720)/60,0,1) if liquid_fraction is None else np.clip(np.asarray(liquid_fraction,float).ravel(),0,1)
        _attribute(mesh,'temperature_K','FLOAT',T)
        _attribute(mesh,'liquid_fraction','FLOAT',liquid)
        _attribute(mesh,'thermal_emission','FLOAT_COLOR',np.c_[_visible_rgb(T),np.ones(len(T))])
        if alpha is not None:
            peak=np.asarray(peak,float).ravel();oxide=np.clip((peak-550)/700,0,1)
            color=np.array([.18,.20,.22])*(1-oxide[:,None])+np.array([.075,.06,.045])*oxide[:,None]
            color=color*(1-liquid[:,None])+np.array([.24,.21,.16])*liquid[:,None]
            _attribute(mesh,'oxide_color','FLOAT_COLOR',np.c_[color,np.ones(len(T))])
            _attribute(mesh,'thermal_alpha','FLOAT',alpha)

    def _update_deposit(self,time):
        if getattr(self,'fusion_enabled',False):return self._update_fused_deposit(time)
        time=float(np.clip(time,self.field.times[0],self.field.times[-1]))
        if self._last_field_time is not None and time==self._last_field_time:
            return self._last_field_result
        area=np.maximum(0,self.field.area(time,self.s))
        if self.is_weaving:
            _,weave_center,weave_sigma=self.field.section(time,self.s)
        else:weave_center=np.zeros_like(self.s);weave_sigma=np.full_like(self.s,.00165)
        center_T=self.field.sample(time,self.s,0);liquid=np.clip((center_T-1720)/60,0,1)
        mesh=self.deposit.data
        changed=self._last_geometry_area is None or not np.allclose(area,self._last_geometry_area,rtol=1e-6,atol=1e-13) or not np.array_equal(liquid,self._last_geometry_liquid) or (self.is_weaving and not np.allclose(weave_center,getattr(self,'_last_weave_center',np.full_like(weave_center,np.inf)),atol=1e-7,rtol=1e-5))
        if changed:
            scale=np.sqrt(area/max(self.profile_area,1e-12))
            # A small irregular freeze pattern; no evenly spaced scallop coils.
            ripple=.006*np.sin(self.s/0.00073*2*math.pi+1.7*np.sin(self.s/.0021))+.003*np.sin(self.s/.00031*2*math.pi+.7)
            profiles=np.tile(self.profile,(len(self.points),1,1))
            if self.is_weaving:
                width_factor=np.clip(weave_sigma/.00165,1.,1.35)
                if self.cap:
                    profiles[:,:,0]*=width_factor[:,None]
                    profiles[:,:,1]/=width_factor[:,None]
                else:
                    # Maintain toes ON both joint faces while a weave spreads
                    # mass. Solve a mild convex/concave crown from fixed area,
                    # rather than making several independent serpentine tubes.
                    asym=np.clip(weave_center/np.maximum(scale*.707,1e-5),-.35,.35)*.45
                    left=np.c_[-np.ones(len(self.s)),np.ones(len(self.s))]/math.sqrt(2)*width_factor[:,None]*(1-asym[:,None])
                    right=np.c_[np.ones(len(self.s)),np.ones(len(self.s))]/math.sqrt(2)*width_factor[:,None]*(1+asym[:,None])
                    u=np.linspace(0,1,self.top_count)
                    profiles[:,:self.top_count]=left[:,None,:]*(1-u[None,:,None])+right[:,None,:]*u[None,:,None]
                    def ring_area(q):
                        x,z=q[:,:,0],q[:,:,1]
                        return abs(np.sum(x*np.roll(z,-1,axis=1)-z*np.roll(x,-1,axis=1),axis=1)*.5)
                    base_area=ring_area(profiles);test=profiles.copy();test[:,:self.top_count,1]+=np.sin(math.pi*u)[None,:]
                    darea=ring_area(test)-base_area
                    crown=np.clip((self.profile_area-base_area)/np.maximum(darea,1e-8),-.25,.22)
                    profiles[:,:self.top_count,1]+=crown[:,None]*np.sin(math.pi*u)[None,:]
            topfade=np.sin(np.linspace(0,math.pi,self.top_count))
            profiles[:,:self.top_count,1]+=ripple[:,None]*topfade[None,:]*(1-liquid[:,None])
            # Preserve the retained wire area exactly when the tiny crown changes.
            x,z=profiles[:,:,0],profiles[:,:,1]
            A=abs(np.sum(x*np.roll(z,-1,axis=1)-z*np.roll(x,-1,axis=1),axis=1)*.5)
            scale=np.sqrt(area/np.maximum(A,1e-12))
            side=self.bases[:,1];normal=self.bases[:,2]
            # Curved paths need the sweep Jacobian. Otherwise an outward fillet
            # around a pipe quietly gains mass in proportion to R+centroid.
            cross=x*np.roll(z,-1,axis=1)-z*np.roll(x,-1,axis=1)
            signed_area=np.sum(cross,axis=1)*.5
            cx=np.sum((x+np.roll(x,-1,axis=1))*cross,axis=1)/(6*signed_area)
            cz=np.sum((z+np.roll(z,-1,axis=1))*cross,axis=1)/(6*signed_area)
            direction=side*cx[:,None]+normal*cz[:,None]
            curvature_moment=np.sum(self.curvature*direction,axis=1)
            for _ in range(4):
                jacobian=np.maximum(.65,1-curvature_moment*scale)
                scale=np.sqrt(area/(np.maximum(A,1e-12)*jacobian))
            center_shift=side*weave_center[:,None] if self.is_weaving and self.cap else np.zeros_like(self.points)
            vertices=self.points[:,None,:]+center_shift[:,None,:]+scale[:,None,None]*(profiles[:,:,0,None]*side[:,None,:]+profiles[:,:,1,None]*normal[:,None,:])
            mesh.vertices.foreach_set('co',vertices.astype(np.float32).ravel());mesh.update()
            # Full shared vertices plus area-weighted outward normals give a
            # continuous solid surface; roots and explicit endcaps close the joint.
            normals=np.zeros_like(vertices.reshape(-1,3));flat=vertices.reshape(-1,3)
            quads=self.deposit_quads;a,b,c,d=quads.T
            n=np.cross(flat[b]-flat[a],flat[c]-flat[a])+np.cross(flat[c]-flat[a],flat[d]-flat[a])
            for j in range(4):np.add.at(normals,quads[:,j],n)
            norms=np.linalg.norm(normals,axis=1,keepdims=True);normals/=np.maximum(norms,1e-15)
            fallback=np.repeat(normal,self.span,axis=0);normals=np.where(norms>1e-12,normals,fallback)
            mesh.normals_split_custom_set_from_vertices(normals.tolist())
            across=profiles[:,:,0]*scale[:,None]
            if self.is_weaving:
                across=across+weave_center[:,None] if self.cap else across*math.sqrt(2)
            self._last_across=across
            self._last_geometry_area=area.copy();self._last_geometry_liquid=liquid.copy();self._last_weave_center=weave_center.copy()
        across=self._last_across
        T=self.field.sample(time,np.repeat(self.s[:,None],self.span,axis=1),across)
        self._temperature_attributes(mesh,T)
        # Source field on unfolded faces: no hand-painted constant orange band.
        S=np.repeat(self.s[:,None],len(self.haz_u),axis=1);U=np.repeat(self.haz_u[None,:],len(self.s),axis=0)
        baseT=self.field.sample(time,S,U);peak=self.field.sample(time,S,U,peak=True)
        edge=np.clip(1-abs(U)/.009,0,1)
        alpha=np.clip((peak-500)/500,0,1)*edge
        self._temperature_attributes(self.haz.data,baseT,peak,alpha.ravel())
        self._last_field_time=time
        self._last_field_result=(float(area.max()),float(np.sum(area)*self.length/len(area) if self.closed else np.trapz(area,self.s)),float(center_T.max()),int(np.sum(liquid>.5)))
        return self._last_field_result

    def _align_sphere(self,obj,center,axis,radius,length):
        from mathutils import Vector
        obj.location=center;obj.rotation_mode='QUATERNION'
        obj.rotation_quaternion=Vector((0,0,1)).rotation_difference(Vector(_unit(axis).tolist()))
        obj.scale=(radius,radius,max(radius,length*.5));self._hide(obj,False)

    def _particle_temperature(self,age,radius,initial_T=2050.):
        # Lumped particle enthalpy with convection/radiation and latent heat,
        # rather than an arbitrary color-versus-age/exponential ramp.
        h=float(steel_enthalpy(initial_T));remaining=age
        area_mass=3/(7850*radius)
        while remaining>1e-9:
            dt=min(.002,remaining);T=float(np.interp(h,self._enthalpy_h,self._enthalpy_T))
            h-=dt*area_mass*(22*(T-293.15)+.7*5.670374419e-8*(T**4-293.15**4));remaining-=dt
        return float(np.interp(max(0,h),self._enthalpy_h,self._enthalpy_T))

    def _streak(self,suffix):
        import bpy
        name='V5 shared shutter-integrated spark radiance'
        material=bpy.data.materials.get(name)
        if material is None:
            material=bpy.data.materials.new(name);material.use_nodes=True
            nodes,links=material.node_tree.nodes,material.node_tree.links;nodes.clear()
            out=nodes.new('ShaderNodeOutputMaterial');emit=nodes.new('ShaderNodeEmission');info=nodes.new('ShaderNodeObjectInfo')
            emit.inputs['Strength'].default_value=12. # sensor radiance response for subpixel warm metal; no extra mass/heat
            transparent=nodes.new('ShaderNodeBsdfTransparent');add=nodes.new('ShaderNodeAddShader')
            links.new(info.outputs['Color'],emit.inputs['Color']);links.new(transparent.outputs[0],add.inputs[0]);links.new(emit.outputs[0],add.inputs[1]);links.new(add.outputs[0],out.inputs['Surface'])
        data=bpy.data.curves.new(self.name+'_'+suffix,'CURVE');data.dimensions='3D'
        data.resolution_u=1;data.bevel_depth=.00007;data.bevel_resolution=0
        spline=data.splines.new('POLY');spline.points.add(8)
        data.materials.append(material)
        obj=_link_object(self.name+'_'+suffix,data,self.collection);self._hide(obj,True)
        return obj

    def _fume_material(self):
        import bpy
        name='V5 shared optically thin welding fume'
        material=bpy.data.materials.get(name)
        if material:return material
        material=bpy.data.materials.new(name);material.use_nodes=True
        n,l=material.node_tree.nodes,material.node_tree.links;n.clear()
        out=n.new('ShaderNodeOutputMaterial');volume=n.new('ShaderNodeVolumePrincipled')
        volume.inputs['Color'].default_value=(.46,.53,.62,1);volume.inputs['Anisotropy'].default_value=.20
        coords=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=3.2;noise.inputs['Detail'].default_value=2
        l.new(coords.outputs['Generated'],noise.inputs['Vector'])
        dist=n.new('ShaderNodeVectorMath');dist.operation='DISTANCE';dist.inputs[1].default_value=(.5,.5,.5)
        l.new(coords.outputs['Generated'],dist.inputs[0])
        taper=n.new('ShaderNodeMapRange');taper.inputs['From Max'].default_value=.5;taper.inputs['To Min'].default_value=.75;taper.inputs['To Max'].default_value=0;taper.clamp=True
        l.new(dist.outputs['Value'],taper.inputs['Value'])
        mul=n.new('ShaderNodeMath');mul.operation='MULTIPLY';l.new(noise.outputs['Fac'],mul.inputs[0]);l.new(taper.outputs[0],mul.inputs[1])
        info=n.new('ShaderNodeObjectInfo');fade=n.new('ShaderNodeMath');fade.operation='MULTIPLY'
        l.new(mul.outputs[0],fade.inputs[0]);l.new(info.outputs['Alpha'],fade.inputs[1]);l.new(fade.outputs[0],volume.inputs['Density']);l.new(volume.outputs[0],out.inputs['Volume'])
        return material

    @staticmethod
    def _flight_position(origin,velocity,age,radius):
        # Linearized spherical drag plus gravity; same trajectory is sampled
        # over the shutter window instead of stretching a fat emissive sphere.
        ages=np.asarray(age,float)[...,None]
        gamma=max(.1,3*1.2*.47/(8*7850*radius)*np.linalg.norm(velocity))
        decay=np.exp(-gamma*ages);travel=(1-decay)/gamma
        return origin+velocity*travel+np.array([0,0,-9.81/gamma])*(ages-travel)

    def _update_transfer(self,time,contact,tip,normal,tangent,active,power_fraction,dt):
        p=self.process;frequency=p.frequency;phase=(time*frequency)%1
        exposure=float(self.card.get('exposure_s',1/120))
        electrical=p.integrate(max(0,time-exposure),time,64)
        gain=float(electrical['arc_energy_J']/max(exposure*p.mean_power,1e-12))*power_fraction if active else 0.
        gap=np.linalg.norm(tip-contact);axis=_unit(tip-contact)
        active=bool(active and .00015<gap<.010)
        self._arc_is_active=active
        if active and .00015<gap<.010:
            self._align_sphere(self.core,contact+axis*.0005,axis,.00055,max(.0003,min(.0011,gap*.3)))
            self.core_shader.inputs['Strength'].default_value=32*gain
            self._align_sphere(self.plasma,(tip+contact)*.5,axis,.00075,gap*.88)
            self.plasma_shader.inputs['Strength'].default_value=14*gain
            self.light.location=contact+axis*min(.0025,gap*.5)
            self.light.data.energy=.08*p.efficiency*p.mean_power/2500*gain
        else:
            self._hide(self.core,True);self._hide(self.plasma,True);self.light.data.energy=0
        schedule=self.field.schedule
        wire_fraction=float(np.interp(time,schedule['time_s'],schedule['wfs_fraction']))
        if active and wire_fraction>.3 and p.mode=='short_circuit' and phase<.22:
            self._align_sphere(self.bridge,(tip+contact)*.5,axis,p.wire_diameter*.46,gap)
        else:self._hide(self.bridge,True)
        event_now=int(math.floor(time*frequency-p.detachment_phase))
        flight=min(.007,max(.0015,gap/.7))
        for j,obj in enumerate(self.drops):
            event=event_now-j;birth=(event+p.detachment_phase)/frequency;age=time-birth
            if active and wire_fraction>.05 and 0<=age<=flight:
                f=age/flight;pos=tip*(1-f)+contact*f
                r=p.drop_radius*wire_fraction**(1/3)
                self._align_sphere(obj,pos,axis,r*(.90+.10*math.sin(math.pi*f)),r*2.3)
            else:self._hide(obj,True)
        previous=event_now if self.last_transfer_event is None else max(self.last_transfer_event,event_now-math.ceil(frequency*.30))
        if active and wire_fraction>.05:
            # Two physical metal populations retain the reference effects' fine
            # fast grains / larger slow drops. Their combined expected volume is
            # exactly the process loss (1-retention)*WFS, not extra visual mass.
            fine_fragments=(8 if p.mode=='short_circuit' else 9) if self.quality=='hero' else 1
            families=((1,fine_fragments,.90,.65,4.,.075,.14),(30,1,.10,.45,1.5,.40,.65)) if p.mode=='short_circuit' else ((2,fine_fragments,.85,1.,2.8,.08,.15),(75,1,.15,.35,1.1,.35,.60))
            side=_unit(np.cross(tangent,normal),(0,1,0))
            for event in range(previous+1,event_now+1):
                for kind,(stride,fragments,mass_fraction,vmin,vmax,lmin,lmax) in enumerate(families):
                    if (event+self.seed)%stride:continue
                    event_volume=p.raw_volume_rate*(1-p.retention)/frequency*stride*mass_fraction
                    birth=(event+p.detachment_phase)/frequency
                    r=np.random.default_rng((event*7919+self.seed+kind*104729)%2**32)
                    weights=np.clip(r.lognormal(0,.42,fragments),.5,2.);weights/=weights.sum()
                    births=birth+np.arange(fragments)*.00013
                    fractions=np.interp(births,schedule['time_s'],schedule['wfs_fraction'])
                    volumes=event_volume*weights*fractions;budget=event_volume*float(weights@fractions)
                    self._spatter_stats['event_volume_residual_m3']=max(self._spatter_stats['event_volume_residual_m3'],abs(float(volumes.sum())-budget))
                    for fragment,raw in enumerate(volumes):
                        if raw<=0:continue
                        radius=(3*float(raw)/(4*math.pi))**(1/3);actual_birth=float(births[fragment])
                        particle=self._spatter_slot(actual_birth)
                        previous_pose=getattr(self,'_transfer_previous',None)
                        blend=float(np.clip((actual_birth-previous_pose[0])/max(time-previous_pose[0],1e-9),0,1)) if previous_pose is not None else 1.
                        birth_contact=contact if previous_pose is None else previous_pose[1]*(1-blend)+contact*blend
                        along=float(np.interp(actual_birth,schedule['time_s'],schedule['progress']))*self.length
                        across=float(np.interp(actual_birth,schedule['time_s'],schedule.get('across_m',np.zeros(len(schedule['time_s'])))))
                        source_T=float(self.field.sample(actual_birth,along,across))
                        wire_T=self.field.wire_temperature_at(actual_birth,along) if hasattr(self.field,'wire_temperature_at') else None
                        source_T=max(1900.,min(2600.,max(source_T,float(wire_T) if wire_T is not None else 0.)))
                        # 2..4 m/s fine-grain engineering subrange within the
                        # <=10 m/s CO2-GMAW observations of Tanaka et al.(2002),
                        # doi:10.2207/qjjws.20.363; not a calibrated camera fit.
                        azimuth=r.uniform(0,2*math.pi);elevation=r.uniform(.20,1.05)
                        dn=math.sin(elevation);ds=math.cos(azimuth)*math.cos(elevation);dtan=math.sin(azimuth)*math.cos(elevation)
                        if not self.cap:ds=float(np.clip(ds,-dn*.85,dn*.85))
                        direction=_unit(normal*dn+side*ds+tangent*dtan)
                        speed=r.uniform(.65,1.6) if kind==0 and p.mode=='short_circuit' and r.random()<.60 else r.uniform(2.,4.) if kind==0 and p.mode=='short_circuit' else r.uniform(vmin,vmax)
                        stats=self._spatter_stats;stats['emitted']+=1;stats['volume_m3']+=float(raw);stats['family_count'][kind]+=1;stats['family_volume_m3'][kind]+=float(raw)
                        stats['diameter_min_m']=min(stats['diameter_min_m'],2*radius) if stats['diameter_min_m'] else 2*radius;stats['diameter_max_m']=max(stats['diameter_max_m'],2*radius);stats['diameter_sum_m']+=2*radius
                        stats['diameter_bin_count'][int(np.searchsorted(stats['diameter_bin_upper_um'],2*radius*1e6,side='right'))]+=1
                        particle.update(birth=actual_birth,radius=radius,life=float(r.uniform(lmin,lmax)),origin=birth_contact+normal*(radius+.00022),
                          velocity=direction*speed,temperature0=source_T,kind=kind)
        self.last_transfer_event=event_now
        count=0;bounce_count=0;family_counts=[0,0];live_count=0;near_count=0
        for particle in self.particles:
            obj=particle['obj'];streak=particle['streak']
            state=advance_spatter(particle,time,trace=self._trace_particle,part_world=self._particle_world)
            if state is None:
                self._hide(obj,True);self._hide(streak,True);continue
            live_count+=1
            radius=particle['radius'];T=state['temperature_K'];bounce_count+=state['bounces']
            positions=shutter_positions(state,time,exposure,9)
            length=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
            # Physical shutter path and footprint/time dilution. The declared
            # display gain is sensor response, not particle heat or radius.
            rgb=_visible_rgb(T)*min(1.,2*radius/max(length,2*radius))*float(self.card.get('spatter_camera_gain',100.))
            if state['absorbed'] or float(np.max(rgb))<.004:
                self._hide(obj,True);self._hide(streak,True);continue
            if state['stuck'] or length<radius*2:
                obj.location=state['position'];obj.scale=(radius,radius,radius)
                material_index=int(np.clip(round((T-500)/1700*23),0,23))
                obj.material_slots[0].material=self.hot_materials[material_index]
                self._hide(obj,False);self._hide(streak,True)
            else:
                streak.color=(*np.clip(rgb,0,1),1)
                streak.data.bevel_depth=max(.000025,radius*.60)
                for k,(point,position) in enumerate(zip(streak.data.splines[0].points,positions)):
                    point.co=(*position,1);point.radius=.60+.40*k/8
                self._hide(streak,False);self._hide(obj,True)
            count+=1;family_counts[particle.get('kind',0)]+=1
            if np.linalg.norm(state['position']-contact)<.008:near_count+=1
        self._spatter_family_counts=family_counts;self._spatter_bounces=bounce_count
        self._spatter_stats['peak_live']=max(self._spatter_stats['peak_live'],live_count);self._spatter_near_count=near_count
        # Thin buoyant fume is an appearance proxy (not a gas/fluid solver).
        if self.fume and normal[2]<-.4:
            for item in self.fume:self._hide(item['obj'],True);item['birth']=-100.
        if self.fume and normal[2]>=-.4:
            event=int(math.floor(time*5))
            if active and event!=self.last_fume_event:
                item=self.fume[event%len(self.fume)];item.update(birth=time,origin=contact+normal*.008)
            self.last_fume_event=event
            for i,item in enumerate(self.fume):
                age=time-item['birth'];obj=item['obj']
                if age<0 or age>.85:self._hide(obj,True);continue
                obj.location=item['origin']+np.array([.015*age,.008*age,.12*age+.025*age*age])
                size=.003+age*.020;obj.scale=(size,size*.8,size*1.7)
                obj.color=(1,1,1,float(np.sin(math.pi*age/.85))*.65)
                self._hide(obj,False)
        self._transfer_previous=(time,np.asarray(contact,float).copy())
        return gain,count,float(electrical['current_A'])*power_fraction if active else 0.,float(electrical['voltage_V']) if active else 0.

    def update(self,time,contact,wire_tip,active,progress,normal=None,travel_speed=None,power_fraction=1.,part_transform=None,nozzle_world=None):
        time=float(time)
        if self.last_time is not None and time<self.last_time-1e-7:
            self.last_transfer_event=None
            self._reset_spatter_statistics();self._transfer_previous=None
            for p in self.particles:p['birth']=-100
        dt=0 if self.last_time is None else max(0,time-self.last_time)
        self.set_part_transform(part_transform)
        self._particle_frame(time)
        contact=np.asarray(contact,float)+self.offset;tip=np.asarray(wire_tip,float)+self.offset
        i=min(len(self.points)-1,max(0,round(float(progress)*(len(self.points)-1))))
        world_R=self.part_matrix[:3,:3];tangent=world_R@self.bases[i,0]
        outward=_unit(normal if normal is not None else world_R@self.bases[i,2])
        self._current_progress=float(progress)
        area,volume,Tmax,liquid_rings=self._update_deposit(time)
        self.surface_contact_world=self.pool_surface_point(contact,progress) if active else contact.copy()
        self.electrode_tip_world=tip.copy()
        extension=.015
        axis_out=_unit(np.asarray(nozzle_world,float)-tip) if nozzle_world is not None else _unit(tip-contact)
        nozzle=np.asarray(nozzle_world,float) if nozzle_world is not None else tip+axis_out*.015
        if active and getattr(self,'fusion_enabled',False):
            wanted=self.surface_contact_world+axis_out*float(self.card.get('sim_tcp_standoff_mm',3.))/1000
            extension=float(np.clip((nozzle-wanted)@axis_out,.009,.020))
            self.electrode_tip_world=nozzle-axis_out*extension
            self._last_burned_extension=extension
        elif nozzle_world is not None and hasattr(self,'_last_burned_extension'):
            extension=self._last_burned_extension
            self.electrode_tip_world=nozzle-axis_out*extension
        self.visible_electrode_extension_m=extension
        gain,count,current,voltage=self._update_transfer(time,self.surface_contact_world,self.electrode_tip_world,outward,tangent,bool(active),float(power_fraction),dt)
        self.last_time=time
        self.last_diagnostics=dict(active=bool(getattr(self,'_arc_is_active',active)),actual_arc_gap_m=float(np.linalg.norm(self.electrode_tip_world-self.surface_contact_world)),visible_electrode_extension_m=self.visible_electrode_extension_m,
          fusion=getattr(self,'fusion_diagnostics',None),arc_exposure_fraction=gain,spatter_visible=count,spatter_speed_range_m_s=[.65,4.] if self.process.mode=='short_circuit' else [1.,2.8],
          spatter_optics='nine exposure samples; substepped quadratic drag + world gravity + actual-CAD CCD/friction/rebound; two metal populations',
          spatter_family_visible=getattr(self,'_spatter_family_counts',[0,0]),spatter_surface_bounces=getattr(self,'_spatter_bounces',0),
          spatter_visible_within_8mm=getattr(self,'_spatter_near_count',0),spatter_pool_capacity=len(self.particles),
          spatter_statistics=dict(self._spatter_stats),spatter_statistics_scope='current replayed interval, not a full-program mass ledger; per-fragment birth-time WFS; frame-pose interpolation',spatter_loss_budget_m3_s=self.process.raw_volume_rate*(1-self.process.retention),
          spatter_nominal_fine_birth_rate_s=self.process.frequency*((8 if self.process.mode=='short_circuit' else 9) if self.quality=='hero' else 1)/(1 if self.process.mode=='short_circuit' else 2),
          current_A=current,voltage_V=voltage,heat_input_J_mm=self.process.heat_per_m/1000,
          peak_deposit_temperature_K=Tmax,liquid_rings=liquid_rings,material_thermal_sources=getattr(self,'material_thermal_diagnostics',None),maximum_bead_area_mm2=area*1e6,
          deposited_geometry_volume_mm3=volume*1e9,thermal_cache=self.thermal_cache_path,
          model=self.field.params.get('model',self.field.params.get('thermal_model','coupled prescribed VI/WFS + mass-conserving 2D enthalpy; no free-surface CFD')))
        return self.last_diagnostics
