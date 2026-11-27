"""Read the actual-geometry 3D solver's sampled surface and fusion front cache."""
import json
import numpy as np
from thermal_process_v5 import ThermalField as BaseField

class ThermalField(BaseField):
    def __init__(self,path):
        super().__init__(path)
        with np.load(path) as z:
            keys=set(z.files)
            self.fusion=z['fusion_depth_m'] if 'fusion_depth_m' in keys else z['fusion_depth']
            self.max_fusion=z['max_fusion_depth_m'] if 'max_fusion_depth_m' in keys else np.maximum.accumulate(self.fusion,axis=0)
            self.wire_temperature=z['wire_temperature_profile'] if 'wire_temperature_profile' in keys else None
            self.wire_liquid=z['wire_liquid_fraction_profile'] if 'wire_liquid_fraction_profile' in keys else None
            self.root_fill=z['root_fill_area_profile'] if 'root_fill_area_profile' in keys else None
            self.mass_centroid=z['mass_centroid'] if 'mass_centroid' in keys else np.zeros_like(self.area_profile)
            self.mass_sigma=z['mass_sigma'] if 'mass_sigma' in keys else np.full_like(self.area_profile,.00165)
    def _sample_data(self,time,along,across,data):
        # Reuse the tested exact bilinear/time interpolation without changing
        # the immutable thermal arrays or manufacturing a temperature field.
        old=self.T
        try:
            self.T=data
            return super().sample(time,along,across)
        finally:self.T=old
    def fusion_depth(self,time,along,across=0,peak=False):
        return self._sample_data(time,along,across,self.max_fusion if peak else self.fusion)
    def wire_temperature_at(self,time,along):
        if self.wire_temperature is None:return None
        k=int(np.clip(np.searchsorted(self.times,time)-1,0,len(self.times)-2));w=float(np.clip((time-self.times[k])/(self.times[k+1]-self.times[k]),0,1))
        return np.interp(along,self.x,self.wire_temperature[k]*(1-w)+self.wire_temperature[k+1]*w,period=self.params['length_m'] if self.params.get('periodic') else None)
    def wire_liquid_fraction(self,time,along):
        if self.wire_liquid is None:return None
        k=int(np.clip(np.searchsorted(self.times,time)-1,0,len(self.times)-2));w=float(np.clip((time-self.times[k])/(self.times[k+1]-self.times[k]),0,1))
        return np.interp(along,self.x,self.wire_liquid[k]*(1-w)+self.wire_liquid[k+1]*w,period=self.params['length_m'] if self.params.get('periodic') else None)
    def root_fill_area(self,time,along):
        if self.root_fill is None:return None
        k=int(np.clip(np.searchsorted(self.times,time)-1,0,len(self.times)-2));w=float(np.clip((time-self.times[k])/(self.times[k+1]-self.times[k]),0,1))
        return np.interp(along,self.x,self.root_fill[k]*(1-w)+self.root_fill[k+1]*w,period=self.params['length_m'] if self.params.get('periodic') else None)
    def section(self,time,along):
        k=int(np.clip(np.searchsorted(self.times,time)-1,0,len(self.times)-2));w=float(np.clip((time-self.times[k])/(self.times[k+1]-self.times[k]),0,1))
        period=self.params['length_m'] if self.params.get('periodic') else None
        center=np.interp(along,self.x,self.mass_centroid[k]*(1-w)+self.mass_centroid[k+1]*w,period=period)
        sigma=np.interp(along,self.x,self.mass_sigma[k]*(1-w)+self.mass_sigma[k+1]*w,period=period)
        return self.area(time,along),center,sigma
