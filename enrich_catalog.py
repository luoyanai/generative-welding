"""Add measured geometry bounds, implementation angles and separate process-card exports."""
from pathlib import Path
import json,hashlib,csv,numpy as np
B=Path(__file__).resolve().parent;rows=json.loads((B/'catalog.json').read_text())
for r in rows:
 folder=B/'parts'/r['id'];g=np.load(folder/'geometry.npz');v=np.concatenate([g[k] for k in g.files if k.startswith('v')]);lo=v.min(0);hi=v.max(0);r['assembly_bounds_m']={'min':lo.tolist(),'max':hi.tolist(),'size':(hi-lo).tolist()}
 if r['family']=='pipe_flange':r['dimensions_m'].update(width=float(hi[0]-lo[0]),length=float(hi[1]-lo[1]));r['pipe_outer_radius_m']=float(np.linalg.norm(np.load(folder/'seam.npz')['points'][0,:2]))
 r['process_card']['implemented_orientation']='TCP axis follows seam outward vectors; flat butt: 10 deg travel tilt; horizontal fillets and lap: zero travel tilt; grid: diagonal access direction; exact matrices in trajectory.npz'
 r['process_card']['application_scope']='reference conditions for a primary seam motion task; no material-specific qualified welding procedure'
 h=hashlib.sha256()
 for name in ['geometry.npz','seam.npz']:h.update((folder/name).read_bytes())
 h.update(json.dumps([r['process_card']['sim_tcp_standoff_mm'],r['process_card']['simulation_travel_speed_m_s']]).encode());r['planning']['input_sha256']=h.hexdigest()
 if r.get('fixtures'):r['geometry_note']='assembly bounds include support fixtures; dimensions_m describe weldment before mounting'
 (folder/'part.json').write_text(json.dumps(r,ensure_ascii=False,indent=2));(folder/'process_card.json').write_text(json.dumps(r['process_card'],ensure_ascii=False,indent=2))
 text=f"# {r['label_zh']} · {r['id']}\n\n工程约束程序化生成。板厚 {r['dimensions_m']['thickness']*1000:.0f} mm，主焊缝长度 {r['seam_length_m']*1000:.1f} mm。\n\n"
 p=r['process_card'];text+=f"参考工艺：MAG/GMAW-S，{p['polarity']}，{p['shielding_gas']}；焊丝 {p['wire_diameter_mm']} mm，送丝 {p['wfs_m_min']} m/min，约 {p['current_A_approx']} A / {p['voltage_V']} V，行走 {p['travel_m_min']} m/min。\n\n"
 text+="这是用于仿真的参考工艺卡，不是经评定的 WPS。材质牌号、接头质量、热输入、预热及层间温度尚未验证；CTWD 参考值未作为 CAD 接触导电嘴的标定结果。\n\n"
 text+=f"仿真 TCP 离缝距离 {p['sim_tcp_standoff_mm']} mm。焊枪 TCP 来自模型几何估计，需实物标定。完整位姿和速度见 trajectory.npz，图中浅灰焊缝展示对应本次选择的主焊缝。\n\n焊缝范围：{r['seam_scope']}\n\n参考：[Lincoln GMAW guide, printed p. 67]({p['source_url']})；[Miller torch-angle guidance]({p['torch_angle_source']})。\n"
 (folder/'process_card.md').write_text(text)
(B/'catalog.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
with (B/'process_cards.csv').open('w',newline='',encoding='utf-8-sig') as f:
 fields=['id','family','split','thickness_mm','seam_length_mm','wire_diameter_mm','wfs_m_min','current_A_approx','voltage_V','travel_m_min','sim_tcp_standoff_mm','status'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for r in rows:w.writerow(dict(id=r['id'],family=r['label_zh'],split=r['split'],thickness_mm=r['dimensions_m']['thickness']*1000,seam_length_mm=round(r['seam_length_m']*1000,2),**{k:r['process_card'][k] for k in fields[5:]}))
print('ENRICHED',len(rows))
