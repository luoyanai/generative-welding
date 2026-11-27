"""Connected mother-metal/filler rendering driven by thermal fusion fronts."""
import math
import numpy as np
from capillary_fusion_v7 import solve_section,area_centroid

class FusionSurfaceMixin:
    def attach_workpieces(self,parts,boolean=None):
        """Bind actual CAD bodies. Hero stations render a single UNION boundary.

        The physical fusion front still comes from the phase solver; Boolean
        union is the boundary reconstruction, never the thermal/fusion model.
        """
        self._mother_parts=list(parts);self.fusion_enabled=True
        self.set_spatter_workpieces(parts)
        self._surface_tick_states={}
        if hasattr(self,'_liquid_budget'):del self._liquid_budget
        self._fusion_boolean=(self.quality=='hero') if boolean is None else bool(boolean)
        self._fusion_modifiers=[];self._fusion_geometry_signature=None
        self._fusion_profiles=None;self._fusion_previous_area=None;self._fusion_previous_time=None
        self._fusion_last_result=None;self._fusion_last_time=None
        self._mother_gap=0.
        if self.cap and len(parts)>=2:
            side=self.bases[0,1];p=self.points[0]
            bounds=[]
            for obj in parts:
                v=np.array([x.co[:] for x in obj.data.vertices]);projection=(v-p)@side
                bounds.append((float(projection.min()),float(projection.max()),float(projection.mean())))
            left=[q[1] for q in bounds if q[2]<0];right=[q[0] for q in bounds if q[2]>0]
            if left and right:self._mother_gap=max(0,min(right)-max(left))
        if self._fusion_boolean:
            master=parts[0]
            for i,obj in enumerate(parts[1:]+[self.deposit]):
                mod=master.modifiers.new('THERMAL FUSION | connected boundary %02d'%i,'BOOLEAN')
                mod.operation='UNION';mod.solver='EXACT';mod.object=obj
                if hasattr(mod,'material_mode'):mod.material_mode='TRANSFER'
                mod.show_render=False;mod.show_viewport=False
                self._fusion_modifiers.append(mod)
            # Exact Boolean may duplicate a vertex at a tangent tube/fillet
            # contact, producing a zero-area triangle. Merge only numerical
            # coincidences: 100 nm is 5000x below the thermal voxel pitch.
            cleanup=master.modifiers.new('FUSION numerical coincidences | 100nm','WELD')
            cleanup.merge_threshold=1e-7
            cleanup.show_render=False;cleanup.show_viewport=False
            self._fusion_modifiers.append(cleanup)
            self._restore_fusion_attributes(master)
        self._fusion_bool_on=False
        return self

    def _restore_fusion_attributes(self,master):
        # Exact UNION creates vertices from cold parent edges. Attribute defaults
        # are not temperatures: restore only the deposit-material boundary from
        # the ORIGINAL thermally sampled deposit, without changing geometry.
        import bpy
        tree=bpy.data.node_groups.new(self.name+'_FusionThermalTransfer','GeometryNodeTree')
        tree.interface.new_socket(name='Geometry',in_out='INPUT',socket_type='NodeSocketGeometry')
        tree.interface.new_socket(name='Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
        nodes,links=tree.nodes,tree.links
        incoming=nodes.new('NodeGroupInput');outgoing=nodes.new('NodeGroupOutput')
        source=nodes.new('GeometryNodeObjectInfo');source.transform_space='RELATIVE'
        source.inputs['Object'].default_value=self.deposit
        position=nodes.new('GeometryNodeInputPosition')
        material=nodes.new('GeometryNodeMaterialSelection');material.inputs['Material'].default_value=self.deposit.data.materials[0]
        geometry=incoming.outputs['Geometry']
        for name,kind in [('temperature_K','FLOAT'),('liquid_fraction','FLOAT'),('thermal_emission','FLOAT_COLOR'),('weld_surface_coordinates','FLOAT_VECTOR')]:
            attribute=nodes.new('GeometryNodeInputNamedAttribute');attribute.data_type=kind;attribute.inputs['Name'].default_value=name
            sample=nodes.new('GeometryNodeSampleNearestSurface');sample.data_type=kind
            links.new(source.outputs['Geometry'],sample.inputs['Mesh']);links.new(attribute.outputs['Attribute'],sample.inputs['Value'])
            links.new(position.outputs['Position'],sample.inputs['Sample Position'])
            selected=nodes.new('FunctionNodeBooleanMath');selected.operation='AND'
            links.new(material.outputs['Selection'],selected.inputs[0]);links.new(sample.outputs['Is Valid'],selected.inputs[1])
            store=nodes.new('GeometryNodeStoreNamedAttribute');store.domain='POINT';store.data_type=kind;store.inputs['Name'].default_value=name
            links.new(geometry,store.inputs['Geometry']);links.new(selected.outputs[0],store.inputs['Selection']);links.new(sample.outputs['Value'],store.inputs['Value'])
            geometry=store.outputs['Geometry']
        links.new(geometry,outgoing.inputs['Geometry'])
        modifier=master.modifiers.new('FUSION thermal attributes | valid source surface','NODES');modifier.node_group=tree
        modifier.show_render=False;modifier.show_viewport=False;self._fusion_modifiers.append(modifier)

    def _fusion_visibility(self,on):
        if not getattr(self,'_fusion_boolean',False):return
        # The pipe's real BEVEL->mother UNION boundary can intersect the buried
        # deposit operand. EXACT's self-intersection path is required here;
        # otherwise some valid angular states discard both mother bodies.
        # Keep the original disabled stack for an empty joint and all others.
        if self.quality=='hero' and self.closed and not self.cap and '/pipe_small_v5/' in str(self.thermal_cache_path):
            for modifier in self._fusion_modifiers:
                if modifier.type=='BOOLEAN' and modifier.object==self.deposit and modifier.use_self!=bool(on):
                    modifier.use_self=bool(on)
        if on==self._fusion_bool_on:
            self._hide(self.deposit,on)
            return
        self._fusion_bool_on=on
        for mod in self._fusion_modifiers:mod.show_render=on;mod.show_viewport=on
        for obj in self._mother_parts[1:]:self._hide(obj,on)
        # The operand is represented once in the unified body, never rendered
        # as an additional glowing rod above the two parent pieces.
        self._hide(self.deposit,on)

    def _fusion_front(self,time):
        S=np.repeat(self.s[:,None],len(self.field.y),axis=1)
        U=np.repeat(self.field.y[None,:],len(self.s),axis=0)
        if hasattr(self.field,'fusion_depth'):
            D=self.field.fusion_depth(time,S,U,peak=True)
            actual=True
        else:
            # Background/compatibility presentation only. Final hero caches
            # supply a real actual-geometry phase front through model_version7.
            peak=self.field.sample(time,S,U,peak=True)
            physical=float(self.card.get('physical_plate_thickness_m',self.card.get('thickness_m',.003)))
            D=np.clip((peak-1720)/60,0,1)*physical
            actual=False
        threshold=.000015;left=np.zeros(len(self.s));right=left.copy()
        for i,row in enumerate(D):
            negative=np.flatnonzero((self.field.y<=0)&(row>threshold));positive=np.flatnonzero((self.field.y>=0)&(row>threshold))
            if len(negative):left[i]=-self.field.y[negative[0]]
            if len(positive):right[i]=self.field.y[positive[-1]]
        inner=max(self._mother_gap*.55,.00020)
        if hasattr(self.field,'fusion_depth'):
            a=self.field.fusion_depth(time,self.s,-inner,peak=True);b=self.field.fusion_depth(time,self.s,inner,peak=True)
            depth=np.minimum(a,b)
        else:depth=np.max(D,axis=1)
        return left,right,depth,actual

    def _compute_surface_tick(self,time,index):
        """Advance ONLY on the immutable thermal snapshot clock."""
        A=np.maximum(0,self.field.area(time,self.s));left,right,depth,actual=self._fusion_front(time)
        physical=float(self.card.get('physical_plate_thickness_m',self.card.get('thickness_m',.003)))
        root=self.field.root_fill_area(time,self.s) if hasattr(self.field,'root_fill_area') else None
        T=self.field.sample(time,self.s,0);liquid=np.clip((T-1720)/60,0,1)
        if root is None:root=np.minimum(A,self._mother_gap*np.minimum(depth,physical)) if self.cap else np.zeros_like(A)
        root=np.minimum(A,np.maximum(root,0)) if self.cap and self._mother_gap>1e-6 else np.zeros_like(A)
        born=np.maximum(A-root,0)
        wl=self.field.wire_liquid_fraction(time,self.s) if hasattr(self.field,'wire_liquid_fraction') else None
        if wl is not None:liquid=np.maximum(liquid,wl)
        before=np.maximum(0,self.field.area(max(0,time-.05),self.s));active=((liquid>.04)|((A-before)>2e-10))&(A>1e-9)
        from liquid_pool_budget_v7 import LiquidMassBudget
        if not hasattr(self,'_liquid_budget'):
            self._liquid_budget=LiquidMassBudget(len(A),self.length/len(A) if self.closed else float(np.mean(np.diff(self.s))),self.closed)
        R=self.part_matrix[:3,:3];g=np.array([0.,0.,-9.81]);gn=(self.bases[:,2]@R.T)@g
        allocation=self._liquid_budget.update(time,born,root,active,np.maximum((left+right)*.5,.0002),gn)
        effective=allocation+root;previous=self._surface_tick_states.get(index-1)
        pipe_interface=None
        if self.quality=='hero' and self.closed and not self.cap and np.any(effective>1e-9):
            from closed_pipe_surface_v8 import interface_for
            pipe_interface=interface_for(self)
        sections=[];accounts=[]
        for i,(area,(_,side,normal)) in enumerate(zip(effective,self.bases)):
            if previous is not None and abs(area-previous['A'][i])<1e-12 and liquid[i]<.015:
                sections.append(previous['profiles'][i]);accounts.append(previous['accounts'][i]);continue
            gravity=(float(g@(R@side)),float(g@(R@normal)))
            if pipe_interface is not None:
                q=pipe_interface.section(index,i,area)
            else:
                q=solve_section(area,'cap' if self.cap else 'fillet',left[i],right[i],depth[i],physical,self._mother_gap,gravity,root_fill_area=root[i])
                if np.linalg.norm(self.curvature[i])>1e-5 and area>1e-11:
                    for _ in range(2):
                        _,C=area_centroid(np.r_[q['top'],[[0,0]]]);offset=side*C[0]+normal*C[1]
                        jac=max(.7,1-self.curvature[i]@offset)
                        q=solve_section(area/jac,'cap' if self.cap else 'fillet',left[i],right[i],depth[i],physical,self._mother_gap,gravity,root_fill_area=root[i])
            sections.append(np.r_[q['top'],q['root']]);accounts.append((q['exterior_area'],q['root_gap_area']))
        profiles=np.asarray(sections);accounts=np.asarray(accounts)
        if previous is not None and np.array_equal(profiles,previous['profiles']):profiles=previous['profiles']
        return dict(profiles=profiles,accounts=accounts,A=effective,actual=actual,
            residual=float(abs(np.sum((allocation-born)*self._liquid_budget.weights))*self._liquid_budget.ds))

    def _sample_surface_state(self,time):
        if not hasattr(self,'_surface_tick_states'):self._surface_tick_states={}
        k=int(np.clip(np.searchsorted(self.field.times,time,side='right')-1,0,len(self.field.times)-1));j=min(k+1,len(self.field.times)-1)
        for index in range(len(self._surface_tick_states),j+1):
            self._surface_tick_states[index]=self._compute_surface_tick(float(self.field.times[index]),index)
        a=self._surface_tick_states[k];b=self._surface_tick_states[j]
        u=0. if k==j else float(np.clip((time-self.field.times[k])/(self.field.times[j]-self.field.times[k]),0,1))
        if u<=1e-12:return a
        if u>=1-1e-12:return b
        profiles=a['profiles']*(1-u)+b['profiles']*u
        accounts=a['accounts']*(1-u)+b['accounts']*u
        # Conservatively interpolate mass rather than scaling volume as u^2.
        top=profiles[:,:25];x=top[:,:,0];z=top[:,:,1]
        def exterior_area(xx,zz):
            xx=np.c_[xx,np.zeros(len(xx))];zz=np.c_[zz,np.zeros(len(zz))]
            return abs(np.sum(xx*np.roll(zz,-1,axis=1)-zz*np.roll(xx,-1,axis=1),axis=1)*.5)
        current=exterior_area(x,z);target=accounts[:,0]
        if self.cap:
            factors=np.divide(target,current,out=np.ones_like(target),where=current>1e-20)
            profiles[:,:25,1]*=factors[:,None]
            if self._mother_gap>1e-6:
                d=np.maximum(0,accounts[:,1])/self._mother_gap
                profiles[:,25:,0]=np.array([self._mother_gap*.5,0,-self._mother_gap*.5])[None,:]
                profiles[:,25:,1]=-d[:,None]
        else:
            t=np.linspace(0,1,25);bubble=16*t*t*(1-t)*(1-t)
            gain=(exterior_area(x,z+.001*bubble[None,:])-current)/.001
            correction=np.divide(target-current,gain,out=np.zeros_like(target),where=abs(gain)>1e-12)
            profiles[:,:25,1]+=correction[:,None]*bubble[None,:]
        return dict(profiles=profiles,accounts=accounts,A=a['A']*(1-u)+b['A']*u,
                    actual=a['actual'] and b['actual'],residual=max(a['residual'],b['residual']))

    def _update_fused_deposit(self,time):
        time=float(np.clip(time,self.field.times[0],self.field.times[-1]))
        if self._fusion_last_time is not None and time==self._fusion_last_time:return self._fusion_last_result
        state=self._sample_surface_state(time);profiles=state['profiles'];A=state['A'];actual=state['actual'];accounts=state['accounts']
        centerT=self.field.sample(time,self.s,0);liquid=np.clip((centerT-1720)/60,0,1)
        changed=self._fusion_profiles is None or not np.array_equal(profiles,self._fusion_profiles)
        if changed:
            self._fusion_profiles=profiles.copy();self._fusion_previous_area=A.copy()
            points=self.points[:,None,:]+self.bases[:,1,None,:]*profiles[:,:,0,None]+self.bases[:,2,None,:]*profiles[:,:,1,None]
            self._fused_section_points=points.copy();self._fusion_wire_accounts=np.asarray(accounts)
            mask=A>1e-9;ids=np.flatnonzero(mask);closed=False
            if not len(ids):
                self.deposit.data.clear_geometry();self._fusion_visibility(False);self._hide(self.deposit,True)
                self._fusion_vertex_s=np.empty(0);self._fusion_vertex_u=np.empty(0)
            else:
                if self.closed and len(ids)==len(A):order=np.arange(len(A));closed=True
                elif self.closed:
                    gaps=(np.roll(ids,-1)-ids)%len(A);start=ids[(int(np.argmax(gaps))+1)%len(ids)]
                    order=(start+np.arange(len(ids)))%len(A)
                else:order=np.arange(0,ids[-1]+1)
                rings=points[order];along=self.s[order];across=profiles[order,:,0]*(1 if self.cap else math.sqrt(2))
                # Round a travelling liquid front inside the workpiece. At
                # the ACTUAL free plate edge the buried fusion root ends flush
                # with the parent cut face; extruding that root beyond the edge
                # would fabricate a visible metallic flap and extra filler mass.
                front_round=not closed and (self.closed or self.s[int(order[0])]>.0004)
                back_round=not closed and (self.closed or self.s[int(order[-1])]<self.length-.0004)
                first,last=int(order[0]),int(order[-1]);span=points.shape[1]
                def cap_ring(i,offset,scale):
                    p=self.points[i]+self.bases[i,0]*offset
                    center=np.mean(points[i,:25],axis=0)-self.points[i]
                    return p+center[None,:]*(1-scale)+(points[i]-self.points[i])*scale
                if front_round:
                    rings=np.r_[cap_ring(first,-.00015,.66)[None,:,:],rings]
                    along=np.r_[self.s[first],along];across=np.r_[across[:1],across]
                if back_round:
                    rings=np.r_[rings,cap_ring(last,.00015,.66)[None,:,:]]
                    along=np.r_[along,self.s[last]];across=np.r_[across,across[-1:]]
                span=rings.shape[1];vertices=rings.reshape(-1,3);faces=[]
                for i in range(len(rings) if closed else len(rings)-1):
                    nxt=(i+1)%len(rings)
                    for j in range(span):faces.append((i*span+j,i*span+(j+1)%span,nxt*span+(j+1)%span,nxt*span+j))
                pole_samples=[]
                if not closed:
                    if front_round:
                        pole=self.points[first]-self.bases[first,0]*.00030+np.mean(points[first,:25]-self.points[first],axis=0)
                        k=len(vertices);vertices=np.r_[vertices,[pole]];pole_samples.append((along[0],0))
                        for j in range(span):faces.append((k,(j+1)%span,j))
                    else:faces.append(tuple(range(span-1,-1,-1)))
                    last_base=(len(rings)-1)*span
                    if back_round:
                        pole=self.points[last]+self.bases[last,0]*.00030+np.mean(points[last,:25]-self.points[last],axis=0)
                        k=len(vertices);vertices=np.r_[vertices,[pole]];pole_samples.append((along[-1],0))
                        for j in range(span):faces.append((k,last_base+j,last_base+(j+1)%span))
                    else:faces.append(tuple(last_base+j for j in range(span)))
                mesh=self.deposit.data;mesh.clear_geometry();mesh.from_pydata(vertices.tolist(),[],faces);mesh.update()
                self._particle_surface_dirty=True
                for p in mesh.polygons:p.use_smooth=True
                # Root and toe faces are one watertight operand; geometric C1
                # contacts let normals meet the surviving mother faces smoothly.
                self._fusion_vertex_s=np.repeat(along,span)
                self._fusion_vertex_u=across.ravel()
                for pole_s,pole_u in pole_samples:
                    self._fusion_vertex_s=np.r_[self._fusion_vertex_s,pole_s]
                    self._fusion_vertex_u=np.r_[self._fusion_vertex_u,pole_u]
                envelope=np.sin(np.linspace(0,math.pi,25))**2
                envelope=np.r_[envelope,np.zeros(span-25)]
                envelope=np.r_[np.tile(envelope,len(rings)),np.zeros(len(pole_samples))]
                self._fusion_vertex_blend=envelope.copy()
                coordinates=np.c_[self._fusion_vertex_s,self._fusion_vertex_u,envelope]
                attribute=mesh.attributes.get('weld_surface_coordinates') or mesh.attributes.new('weld_surface_coordinates','FLOAT_VECTOR','POINT')
                attribute.data.foreach_set('vector',coordinates.astype(np.float32).ravel())
                self._hide(self.deposit,False);self._fusion_visibility(True)
            self._fusion_geometry_signature=A.copy()
        wireT=self.field.wire_temperature_at(time,self.s) if hasattr(self.field,'wire_temperature_at') else None
        wireL=self.field.wire_liquid_fraction(time,self.s) if hasattr(self.field,'wire_liquid_fraction') else None
        rendered_peak=float(centerT.max())
        if len(self._fusion_vertex_s):
            parentT=self.field.sample(time,self._fusion_vertex_s,self._fusion_vertex_u)
            parentL=np.clip((parentT-1720)/60,0,1)
            temp=parentT;phase=parentL
            if wireT is not None and wireL is not None:
                # These are the actual section mass averages from the 3D wire
                # cells, not a pointwise free-surface CFD temperature. Blend to
                # the independently sampled mother faces at both wetted toes.
                wt=self.field.wire_temperature_at(time,self._fusion_vertex_s)
                wl=self.field.wire_liquid_fraction(time,self._fusion_vertex_s)
                blend=self._fusion_vertex_blend
                temp=parentT*(1-blend)+wt*blend
                phase=parentL*(1-blend)+wl*blend
            self._temperature_attributes(self.deposit.data,temp,liquid_fraction=phase)
            rendered_peak=float(np.max(temp))
        # Parent-metal faces glow/soften according to their OWN phase/thermal
        # samples. History determines irreversible fusion, not an orange decal.
        S=np.repeat(self.s[:,None],len(self.haz_u),axis=1);U=np.repeat(self.haz_u[None,:],len(self.s),axis=0)
        T=self.field.sample(time,S,U);peak=self.field.sample(time,S,U,peak=True)
        alpha=np.clip((peak-500)/500,0,1)*np.clip(1-abs(U)/.009,0,1)
        self._temperature_attributes(self.haz.data,T,peak,alpha.ravel())
        self._fusion_previous_time=time;self._fusion_last_time=time
        volume=float(np.sum(A)*self.length/len(A) if self.closed else np.trapz(A,self.s))
        active_phase=wireL if wireL is not None else liquid
        self.material_thermal_diagnostics=dict(parent_root_line_peak_K=float(centerT.max()),parent_surface_peak_K=float(T.max()),
            actual_wire_mass_averaged_peak_K=float(np.max(wireT)) if wireT is not None else None,
            actual_wire_mass_averaged_liquid_fraction_max=float(np.max(wireL)) if wireL is not None else None,
            rendered_deposit_peak_K=rendered_peak,liquid_rings_source='actual 3D wire section liquid fraction' if wireL is not None else 'parent centreline fallback',
            mapping='actual mass-averaged wire T/liquid fraction in central filler; C1 envelope to actual mother-surface T/phase at wetted toes; representative section approximation, not pointwise free-surface CFD')
        self._fusion_last_result=(float(A.max()),volume,rendered_peak,int(np.sum(active_phase>.5)))
        self.fusion_diagnostics=dict(actual_3d_fusion_front=actual,parent_gap_mm=self._mother_gap*1000,
            root_gap_filler_area_max_mm2=float(np.max(self._fusion_wire_accounts[:,1]))*1e6 if hasattr(self,'_fusion_wire_accounts') else 0.,
            reconstruction='C1 capillary/wetting free surface + actual CAD mother-metal boundary UNION',
            surface_model='quasi-static surface/gravity energy; connected-pool capillary-pressure redistribution; root fill and solidified metal locked; no liquid-momentum/MHD solver',
            liquid_redistribution_mass_residual_m3=state['residual'],history_clock='immutable thermal snapshot times; conservative area interpolation, independent of rendering cadence')
        return self._fusion_last_result

    def advance_fusion_history(self,target_time,part_transform=None):
        """Evaluate the canonical snapshot history, then render once at target."""
        if not getattr(self,'fusion_enabled',False):return
        self.set_part_transform(part_transform)
        self._update_fused_deposit(float(np.clip(target_time,self.field.times[0],self.field.times[-1])))

    def pool_surface_point(self,nominal_world,progress):
        if not getattr(self,'fusion_enabled',False) or not hasattr(self,'_fused_section_points'):return np.asarray(nominal_world,float)
        R=self.part_matrix[:3,:3];translation=self.part_matrix[:3,3]+self.offset
        local=R.T@(np.asarray(nominal_world,float)-translation)
        i=int(np.clip(round(float(progress)*(len(self.points)-1)),0,len(self.points)-1))
        side=self.bases[i,1];u=float((local-self.points[i])@side)
        top=self._fused_section_points[i,:25];coordinates=(top-self.points[i])@side
        point=np.array([np.interp(u,coordinates,top[:,j]) for j in range(3)])
        return R@point+translation
