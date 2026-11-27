"""Reproducible CUDA hero cache build, with full film cooling coverage."""
from concurrent.futures import ThreadPoolExecutor
import argparse,hashlib,json,math,os,subprocess,sys
from pathlib import Path
B=Path(__file__).resolve().parent
ORDER=['butt_short_v5','tee_weave_v5','curved_short_v5','overhead_v5','pipe_small_v5']
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--parts',nargs='+',choices=ORDER,default=ORDER);args=parser.parse_args()
    output=B/'visuals/v5/thermal_logs';output.mkdir(parents=True,exist_ok=True)
    cards={p:json.loads((B/'parts_v5'/p/'part.json').read_text()) for p in ORDER}
    total=8+sum(c['schedule']['duration_s'] for c in cards.values());start=5.;jobs=[]
    for part in ORDER:
        card=cards[part];cool=max(5.,total-start-card['schedule']['arc_end_s']+.1)
        if part in args.parts:jobs.append((part,cool))
        start+=card['schedule']['duration_s']
    def build(job):
        part,cool=job
        inputs={name:hashlib.sha256((B/'parts_v5'/part/name).read_bytes()).hexdigest() for name in ('part.json','geometry.npz','seam.npz','source_schedule.npz')}
        with (output/(part+'.log')).open('w') as log:
            subprocess.run([sys.executable,str(B/'weld_pool_3d.py'),part,'--cool',str(cool)],stdout=log,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1'))
        for name,digest in inputs.items():
            if hashlib.sha256((B/'parts_v5'/part/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Thermal input changed during solve: '+part+'/'+name)
        cache=B/'parts_v5'/part/'thermal_3d_v7.npz'
        cache.with_suffix('.provenance.json').write_text(json.dumps(dict(inputs_sha256=inputs,cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),cool_s=cool),indent=2))
        print('CACHE_COMPLETE',part,flush=True)
    with ThreadPoolExecutor(max_workers=2) as workers:list(workers.map(build,jobs))
    print('ALL_HERO_CACHES_COMPLETE',flush=True)
if __name__=='__main__':main()
