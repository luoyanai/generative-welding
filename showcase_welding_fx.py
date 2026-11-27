"""Cached Blender MAG presentation, driven by the measured wire-tip pose.

Distances are metres and time is seconds. These are deterministic presentation
proxies, not a weld-quality, heat-transfer, shielding-gas or fluid solver. The
implementation follows the real-pose attachment and shutdown semantics in
single-pass-reproduction/effects/welding_effects.py, while using a compact arc,
restrained spatter, a continuous fillet/cap deposit and long-lived heat tint.

Blender-side API::
    fx = WeldingFX('cell00', seam, outward, offset=offset, process=card)
    diagnostics = fx.update(t, contact, wire_tip, welding, progress, normal)

All positions passed to update are CELL LOCAL. ``offset`` is applied once.
``progress`` is 0..1 along the seam. New material is deposited only during a
valid, active short arc; deposited geometry persists after shutdown, while
particles already airborne continue falling. Increasing time is expected;
backwards time resets the effect for reproducible shot inspection.
"""
from __future__ import annotations

import math
import numpy as np


def _unit(value, fallback=(0, 0, 1)):
    value = np.asarray(value, dtype=float)
    length = float(np.linalg.norm(value))
    return value / length if length > 1e-10 else np.asarray(fallback, float)


def _sample_path(points, normals, spacing):
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if length[-1] < 1e-5:
        raise ValueError('Welding seam must be at least 0.01 mm long')
    samples = np.linspace(0., length[-1], max(3, math.ceil(length[-1] / spacing) + 1))
    p = np.stack([np.interp(samples, length, points[:, j]) for j in range(3)], axis=1)
    n = np.stack([np.interp(samples, length, normals[:, j]) for j in range(3)], axis=1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-10)
    return p, n, samples


def _surface_basis(tangent, outward):
    tangent = _unit(tangent, (1, 0, 0))
    side = _unit(np.cross(tangent, outward), (0, 1, 0))
    normal = _unit(np.cross(side, tangent))
    if np.dot(normal, outward) < 0:
        side, normal = -side, -normal
    return tangent, side, normal


def _material(name, color, metallic=.5, roughness=.4, emission=None, strength=0):
    import bpy
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (*color, 1)
    bsdf.inputs['Metallic'].default_value = metallic
    bsdf.inputs['Roughness'].default_value = roughness
    if emission:
        bsdf.inputs['Emission Color'].default_value = (*emission, 1)
        bsdf.inputs['Emission Strength'].default_value = strength
    return m


def _link_object(name, data, collection):
    import bpy
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    return obj


def _unit_sphere_mesh():
    import bpy
    import bmesh
    name = 'WeldingFXSharedUnitSphere'
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=1.)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    return mesh


class WeldingFX:
    """One robot's short-arc effect, deposit, cooling track and particle pool."""

    def __init__(self, name, seam_points, outward, offset=(0, 0, 0),
                 process=None, quality='hero', seed=27, collection=None):
        import bpy
        self.name, self.seed = str(name), int(seed)
        self.offset = np.asarray(offset, float)
        self.process = dict(process or {})
        self.quality = quality
        points = np.asarray(seam_points, float).reshape(-1, 3)
        normals = np.asarray(outward, float)
        if normals.shape == (3,):
            normals = np.tile(normals, (len(points), 1))
        if normals.shape != points.shape or not np.isfinite(np.r_[points.ravel(), normals.ravel()]).all():
            raise ValueError('Seam and outward must be finite arrays of shape (N,3)')
        self.points, self.normals, self.distances = _sample_path(points, normals, .0007 if quality == 'hero' else .0014)
        self.length = float(self.distances[-1])
        self.collection = collection or bpy.data.collections.new(name + '_WeldingFX')
        if collection is None:
            bpy.context.scene.collection.children.link(self.collection)
        self.current = float(self.process.get('current_A_approx', self.process.get('current_A', 160)))
        self.voltage = float(self.process.get('voltage_V', 21))
        self.travel_speed = float(self.process.get('travel_m_min', .5)) / 60
        self.wire_diameter = float(self.process.get('wire_diameter_mm', 1.)) / 1000
        self.arc_max_gap = float(self.process.get('arc_max_gap_m', .014))
        self.power_scale = float(np.clip(self.current * self.voltage / (160 * 21), .35, 2.0))
        self.width = float(self.process.get('bead_width_m', .0048 * math.sqrt(self.power_scale)))
        self.pool_capacity = 28 if quality == 'hero' else 7
        self.smoke_capacity = 5 if quality == 'hero' else 0
        self.materials = self._build_materials()
        self._build_deposit()
        self.arc_core = self._sphere('ArcCore', self.materials['arc_core'])
        self.arc_sheath = self._sphere('ArcSheath', self.materials['arc_blue'])
        self.pool = self._sphere('MoltenPool', self.materials['pool'])
        light = bpy.data.lights.new(name + '_ArcLight', 'POINT')
        light.color, light.energy, light.shadow_soft_size = (.52, .70, 1.), 0., .005
        self.light = _link_object(name + '_ArcLight', light, self.collection)
        self.particles = []
        for i in range(self.pool_capacity):
            head = self._sphere('Spatter%02d' % i, self.materials['spark'][0])
            self.particles.append({'obj': head, 'birth': -100., 'life': .2,
                                   'origin': np.zeros(3), 'velocity': np.zeros(3), 'radius': .00018})
        self.smoke = []
        if self.smoke_capacity:
            smoke_material = self._smoke_material()
            for i in range(self.smoke_capacity):
                self.smoke.append({'obj': self._sphere('Fume%02d' % i, smoke_material), 'birth': -100.,
                                   'origin': np.zeros(3), 'velocity': np.zeros(3)})
        self.reset()

    def _build_materials(self):
        materials = {
            'arc_core': _material(self.name + '_WhiteArc', (.7, .85, 1.), 0, .15, (.70, .86, 1.), 100.),
            'arc_blue': _material(self.name + '_BlueArc', (.12, .30, .85), 0, .3, (.10, .28, 1.), 14.),
            'pool': _material(self.name + '_LiquidSteel', (.50, .20, .04), .72, .16, (1., .23, .018), 7.),
            'spark': [], 'bead': [],
        }
        for i in range(7):
            u = i / 6
            color = (1., .025 + .60 * u * u, .002 + .14 * u ** 4)
            materials['spark'].append(_material(self.name + '_SpatterHeat%d' % i, color, .45, .25, color, .4 + 20 * u ** 2))
        # A thin emission/transparent mix lets the white inner plasma show.
        nodes, links = materials['arc_blue'].node_tree.nodes, materials['arc_blue'].node_tree.links
        nodes.clear()
        out = nodes.new('ShaderNodeOutputMaterial')
        mix = nodes.new('ShaderNodeMixShader')
        mix.inputs[0].default_value = .16
        transparent = nodes.new('ShaderNodeBsdfTransparent')
        glow = nodes.new('ShaderNodeEmission')
        glow.inputs['Color'].default_value = (.10, .28, 1., 1)
        glow.inputs['Strength'].default_value = 14.
        links.new(transparent.outputs[0], mix.inputs[1])
        links.new(glow.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], out.inputs['Surface'])
        # A dozen buckets avoid an orange stripe running the whole weld.
        for i in range(12):
            hot = i / 11
            color = (.23 + .09 * hot, .24 - .06 * hot, .255 - .18 * hot)
            emission = (1., max(.004, .24 * hot ** 4), .006 * hot ** 7)
            mat = _material(self.name + '_DepositHeat%02d' % i, color,
                            .82 - .18 * hot, .48 - .29 * hot, emission, 10 * hot ** 5)
            nodes, links = mat.node_tree.nodes, mat.node_tree.links
            bsdf = nodes.get('Principled BSDF')
            noise = nodes.new('ShaderNodeTexNoise')
            noise.inputs['Scale'].default_value = 1800
            noise.inputs['Detail'].default_value = 2.
            bump = nodes.new('ShaderNodeBump')
            bump.inputs['Strength'].default_value = .16
            bump.inputs['Distance'].default_value = .00007
            links.new(noise.outputs['Fac'], bump.inputs['Height'])
            links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
            materials['bead'].append(mat)
        # Colors represent residual oxidation, not glowing base metal.
        materials['haz'] = _material(self.name + '_HeatOxide', (.16, .105, .074), .73, .47)
        nodes, links = materials['haz'].node_tree.nodes, materials['haz'].node_tree.links
        noise = nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = 450
        noise.inputs['Detail'].default_value = 3
        ramp = nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].color = (.055, .058, .07, 1)
        ramp.color_ramp.elements[1].color = (.27, .17, .075, 1)
        ramp.color_ramp.elements.new(.45).color = (.085, .075, .12, 1)
        links.new(noise.outputs['Fac'], ramp.inputs[0])
        links.new(ramp.outputs['Color'], nodes.get('Principled BSDF').inputs['Base Color'])
        # Heat tint fades into the steel; a hard rectangular overlay reads as
        # an applied stripe in a close-up instead of residual oxidation.
        surface = nodes.get('Principled BSDF')
        output = next(n for n in nodes if n.type == 'OUTPUT_MATERIAL')
        attr = nodes.new('ShaderNodeAttribute')
        attr.attribute_name = 'haz_fade'
        transparent = nodes.new('ShaderNodeBsdfTransparent')
        mix = nodes.new('ShaderNodeMixShader')
        links.new(attr.outputs['Fac'], mix.inputs[0])
        links.new(transparent.outputs[0], mix.inputs[1])
        links.new(surface.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], output.inputs['Surface'])
        return materials

    def _sphere(self, suffix, material):
        # A shared unit sphere with per-object material leaves the data reusable.
        obj = _link_object(self.name + '_' + suffix, _unit_sphere_mesh(), self.collection)
        if len(obj.data.materials) == 0:
            obj.data.materials.append(material)
        obj.material_slots[0].link = 'OBJECT'
        obj.material_slots[0].material = material
        obj.hide_render = True
        obj.hide_set(True)
        return obj

    def _smoke_material(self):
        import bpy
        mat = bpy.data.materials.new(self.name + '_ShieldingFume')
        mat.use_nodes = True
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        nodes.clear()
        out = nodes.new('ShaderNodeOutputMaterial')
        volume = nodes.new('ShaderNodeVolumePrincipled')
        volume.inputs['Color'].default_value = (.56, .60, .65, 1)
        volume.inputs['Anisotropy'].default_value = .20
        tex = nodes.new('ShaderNodeTexNoise')
        tex.inputs['Scale'].default_value = 3.
        tex.inputs['Detail'].default_value = 2.
        coords = nodes.new('ShaderNodeTexCoord')
        dist = nodes.new('ShaderNodeVectorMath')
        dist.operation = 'DISTANCE'
        dist.inputs[1].default_value = (.5, .5, .5)
        links.new(coords.outputs['Generated'], dist.inputs[0])
        taper = nodes.new('ShaderNodeMapRange')
        taper.inputs['From Min'].default_value = 0
        taper.inputs['From Max'].default_value = .5
        taper.inputs['To Min'].default_value = .9
        taper.inputs['To Max'].default_value = 0
        taper.clamp = True
        links.new(dist.outputs['Value'], taper.inputs['Value'])
        density = nodes.new('ShaderNodeMath')
        density.operation = 'MULTIPLY'
        links.new(taper.outputs['Result'], density.inputs[0])
        links.new(tex.outputs['Fac'], density.inputs[1])
        links.new(density.outputs[0], volume.inputs['Density'])
        links.new(volume.outputs['Volume'], out.inputs['Volume'])
        return mat

    def _build_deposit(self):
        import bpy
        points, normals, distances = self.points, self.normals, self.distances
        cap = float(np.mean(np.abs(normals[:, 2]))) > .96
        self.basis = [_surface_basis(points[min(i + 1, len(points) - 1)] - points[max(0, i - 1)], n)
                      for i, n in enumerate(normals)]
        rings, haze = [], []
        for point, (tangent, side, normal), distance in zip(points, self.basis, distances):
            ripple = .5 + .5 * math.cos(distance / .00235 * 2 * math.pi)
            width = self.width * .5 * (.98 + .02 * ripple)
            ring, haz = [], []
            for u in np.linspace(-1., 1., 9):
                if cap:
                    ring.append(point + side * width * u + normal * (.00008 + .00105 * math.sqrt(max(0, 1 - u*u)) * (.95 + .05*ripple)))
                    haz.append(point + side * width * 2.45 * u + normal * .000055)
                else:
                    # Joint bisector -> both adjoining surfaces at 45 degrees.
                    ring.append(point + (normal + side*u) * width / math.sqrt(2) + normal * (.00008 + .00065 * math.sin(math.pi*(u+1)/2) * (.95+.05*ripple)))
                    haz.append(point + (normal + side*np.sign(u)) * abs(u) * width * 2.45 / math.sqrt(2) + normal * .000055)
            rings.append(ring)
            haze.append(haz)
        self.segment_count = len(points)-1
        self.deposited_at = np.full(self.segment_count, np.inf)
        self.beam_vertices, self.haze_vertices, faces = [], [], []
        self.segment_faces = []
        for i in range(self.segment_count):
            first = len(self.beam_vertices)
            self.beam_vertices.extend(rings[i]); self.beam_vertices.extend(rings[i+1])
            self.haze_vertices.extend(haze[i]); self.haze_vertices.extend(haze[i+1])
            self.segment_faces.append(list(range(len(faces), len(faces)+8)))
            for j in range(8):
                faces.append((first+j, first+1+j, first+10+j, first+9+j))
        # Calculate normals on the continuous shared-ring surface, then copy
        # them to each independently revealable strip. Local strip normals
        # would change at every duplicate edge and make a zebra/spring weld.
        shared = np.asarray(rings, dtype=float).reshape(-1, 3)
        shared_normals = np.zeros_like(shared)
        for i in range(self.segment_count):
            for j in range(8):
                a, b, c, d = i*9+j, i*9+j+1, (i+1)*9+j+1, (i+1)*9+j
                for tri in ((a,b,c),(a,c,d)):
                    n = np.cross(shared[tri[1]]-shared[tri[0]], shared[tri[2]]-shared[tri[0]])
                    for vertex in tri:
                        shared_normals[vertex] += n
        shared_normals /= np.maximum(np.linalg.norm(shared_normals, axis=1, keepdims=True), 1e-12)
        shared_normals = shared_normals.reshape(-1,9,3)
        self._deposit_normals = np.concatenate([
            np.concatenate([shared_normals[i],shared_normals[i+1]],axis=0)
            for i in range(self.segment_count)
        ], axis=0).astype(np.float32)
        self.beam_vertices = np.asarray(self.beam_vertices, np.float32) + self.offset
        self.haze_vertices = np.asarray(self.haze_vertices, np.float32) + self.offset
        self._vertex_work = self.beam_vertices.copy()
        self._haze_work = self.haze_vertices.copy()
        mesh = bpy.data.meshes.new(self.name + '_DepositedWeldMesh')
        mesh.from_pydata(self.beam_vertices.tolist(), [], faces)
        mesh.update()
        self.deposit = _link_object(self.name+'_DepositedWeld', mesh, self.collection)
        for m in self.materials['bead']:
            mesh.materials.append(m)
        for polygon in mesh.polygons:
            polygon.use_smooth = True
        mesh.normals_split_custom_set_from_vertices(self._deposit_normals.tolist())
        mesh = bpy.data.meshes.new(self.name + '_HeatAffectedZoneMesh')
        mesh.from_pydata(self.haze_vertices.tolist(), [], faces)
        mesh.materials.append(self.materials['haz'])
        mesh.update()
        self.haz = _link_object(self.name + '_HeatAffectedZone', mesh, self.collection)
        fade = mesh.attributes.new('haz_fade', 'FLOAT', 'POINT')
        profile = .76 * np.sqrt(np.maximum(0, 1-np.abs(np.linspace(-1., 1., 9))))
        fade.data.foreach_set('value', np.tile(profile, self.segment_count*2).astype(np.float32))
        for p in mesh.polygons:
            p.use_smooth = True

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.last_time, self.previous_progress = None, 0.
        self.last_active = False
        self.spark_remainder, self.smoke_remainder = 0., 0.
        self.next_particle, self.next_smoke = 0, 0
        self.deposited_at[:] = np.inf
        self._vertex_work[:] = self.points[0] + self.offset
        self._haze_work[:] = self.points[0] + self.offset
        self.deposit.data.vertices.foreach_set('co', self._vertex_work.ravel())
        self.haz.data.vertices.foreach_set('co', self._haze_work.ravel())
        self.deposit.data.update(); self.haz.data.update()
        for particle in self.particles + self.smoke:
            particle['birth'] = -100.
            self._hide(particle['obj'], True)
        for obj in (self.arc_core, self.arc_sheath, self.pool):
            self._hide(obj, True)
        self.light.data.energy = 0

    @staticmethod
    def _hide(obj, hidden):
        obj.hide_render = hidden
        obj.hide_set(hidden)

    def _place_ellipsoid(self, obj, center, axes, scales):
        from mathutils import Matrix
        obj.location = center
        # Local X is travel, Y is transverse, Z is the joint bisector.
        obj.rotation_mode = 'QUATERNION'
        obj.rotation_quaternion = Matrix(np.asarray(axes).T.tolist()).to_quaternion()
        obj.scale = scales
        self._hide(obj, False)

    def _spawn_particles(self, count, time, contact, normal, tangent, side):
        for _ in range(count):
            p = self.particles[self.next_particle % self.pool_capacity]
            self.next_particle += 1
            p['birth'] = time - self.rng.uniform(0, .025)
            p['life'] = self.rng.uniform(.13, .28)
            p['origin'] = contact.copy() + normal * .0008
            angle = self.rng.uniform(0, 2*math.pi)
            velocity = normal * self.rng.uniform(.26, .85) + (side*math.cos(angle)+tangent*math.sin(angle))*self.rng.uniform(.18, .75)
            p['velocity'] = velocity
            p['radius'] = self.rng.uniform(.00008, .00024)

    def update(self, time, contact, wire_tip, active, progress, normal=None,
               travel_speed=None):
        """Update cached geometry and return arc/deposition diagnostics.

        ``active`` must already reflect controller phase and process checks.
        This class additionally suppresses light for an implausible arc gap.
        ``travel_speed`` can override process-card speed in m/s for pre-roll.
        """
        from mathutils import Vector
        time = float(time)
        if not math.isfinite(time):
            raise ValueError('time must be finite')
        if self.last_time is not None and time < self.last_time - 1e-7:
            self.reset()
        initial = self.last_time is None
        dt = min(.1, max(0., time - self.last_time)) if not initial else 1/30
        contact = np.asarray(contact, float) + self.offset
        tip = np.asarray(wire_tip, float) + self.offset
        progress = float(np.clip(progress, 0, 1))
        index = min(self.segment_count-1, int(progress*self.segment_count))
        tangent, side, outward = self.basis[index]
        if normal is not None:
            tangent, side, outward = _surface_basis(tangent, _unit(normal))
        gap_vector = tip - contact
        gap = float(np.linalg.norm(gap_vector))
        active = bool(active and .0002 <= gap <= self.arc_max_gap)
        # A restrained white core with a blue fringe; no metre-scale branches.
        flicker = .91 + .06*math.sin(187*time+self.seed) + .03*math.sin(431*time)
        if active:
            axis = _unit(gap_vector)
            self.arc_core.location = (contact+tip)*.5
            self.arc_core.rotation_mode = 'QUATERNION'
            self.arc_core.rotation_quaternion = Vector((0,0,1)).rotation_difference(Vector(axis.tolist()))
            self.arc_core.scale = (.00043*flicker, .00043*flicker, max(.0002, gap*.51))
            self.arc_sheath.location = (contact+tip)*.5
            self.arc_sheath.rotation_mode = 'QUATERNION'
            self.arc_sheath.rotation_quaternion = self.arc_core.rotation_quaternion
            self.arc_sheath.scale = (.00076*flicker, .00076*flicker, max(.0002, gap*.48))
            self._hide(self.arc_core, False); self._hide(self.arc_sheath, False)
            self.light.location = contact + outward*.005
            self.light.data.energy = .85 * self.power_scale * flicker
            self._place_ellipsoid(self.pool, contact-tangent*.0014+outward*.00065,
                                  (tangent,side,outward), (.0033,self.width*.47,.00085))
            self.spark_remainder += dt * (35 if self.quality == 'hero' else 12) * self.power_scale
            count = int(self.spark_remainder)
            self.spark_remainder -= count
            self._spawn_particles(count, time, contact, outward, tangent, side)
            if self.smoke:
                self.smoke_remainder += dt*4
                if self.smoke_remainder >= 1:
                    self.smoke_remainder %= 1
                    p = self.smoke[self.next_smoke % self.smoke_capacity]
                    self.next_smoke += 1
                    p['birth'], p['origin'] = time, contact + outward*.008
                    p['velocity'] = np.array([.012,.008,.09]) + self.rng.normal(0,.006,3)
        else:
            self._hide(self.arc_core, True); self._hide(self.arc_sheath, True)
            self._hide(self.pool, True)
            self.light.data.energy = 0.
        # Deposition follows successful arc operation; shutdown never erases it.
        start = 0 if initial else int(self.previous_progress*self.segment_count)
        finish = min(self.segment_count, int(math.ceil(progress*self.segment_count)))
        if active or (self.last_active and progress >= 1):
            speed = max(float(travel_speed or self.travel_speed), 1e-4)
            for j in range(start, finish):
                if not np.isfinite(self.deposited_at[j]):
                    age = max(0., (progress*self.length-self.distances[j+1])/speed) if initial else 0.
                    self.deposited_at[j] = time-age
                    sl = slice(j*18,(j+1)*18)
                    self._vertex_work[sl] = self.beam_vertices[sl]
                    self._haze_work[sl] = self.haze_vertices[sl]
            self.deposit.data.vertices.foreach_set('co', self._vertex_work.ravel())
            self.haz.data.vertices.foreach_set('co', self._haze_work.ravel())
            self.deposit.data.update(); self.haz.data.update()
            self.deposit.data.normals_split_custom_set_from_vertices(self._deposit_normals.tolist())
        ages = np.maximum(0, time-self.deposited_at)
        # Liquid -> orange -> dull red -> neutral metallic over ~2 seconds.
        heat = np.where(np.isfinite(self.deposited_at), np.exp(-ages/.47), 0.)
        buckets = np.clip(np.rint(heat*11), 0, 11).astype(int)
        for j, bucket in enumerate(buckets):
            for face in self.segment_faces[j]:
                self.deposit.data.polygons[face].material_index = int(bucket)
        visible_particles = 0
        for p in self.particles:
            age = time-p['birth']
            if age < 0 or age >= p['life']:
                self._hide(p['obj'], True)
                continue
            vel = p['velocity']
            drag = (1-math.exp(-.8*age))/.8
            position = p['origin']+vel*drag+np.array([0,0,-4.905*age*age])
            # Cosmetic table support: keep hot grains from tunneling below z=0.
            if position[2] < self.offset[2]+.0001:
                self._hide(p['obj'], True)
                continue
            velocity = vel*math.exp(-.8*age)+np.array([0,0,-9.81*age])
            obj = p['obj']
            obj.location = position
            obj.rotation_mode = 'QUATERNION'
            obj.rotation_quaternion = Vector((0,0,1)).rotation_difference(Vector(_unit(velocity).tolist()))
            radius = p['radius'] * max(.3, 1-age/p['life'])
            streak = min(.006, np.linalg.norm(velocity)/150)
            obj.scale = (radius,radius,max(radius,streak*.5))
            bucket = int(np.clip(6*(1-age/p['life']),0,6))
            obj.material_slots[0].material = self.materials['spark'][bucket]
            self._hide(obj, False)
            visible_particles += 1
        for p in self.smoke:
            age = time-p['birth']
            if age < 0 or age > 1.1:
                self._hide(p['obj'], True)
                continue
            obj = p['obj']
            obj.location = p['origin']+p['velocity']*age+np.array([.002*math.sin(age*9),0,.025*age*age])
            size = .005+age*.017
            obj.scale = (size,size*.8,size*1.6)
            self._hide(obj, False)
        self.last_time, self.previous_progress, self.last_active = time, progress, active
        return {'active': active, 'arc_gap_m': gap, 'deposited_segments': int(np.isfinite(self.deposited_at).sum()),
                'total_segments': self.segment_count, 'spatter_visible': visible_particles,
                'effect_model': 'cosmetic MAG presentation, no process-quality prediction'}
