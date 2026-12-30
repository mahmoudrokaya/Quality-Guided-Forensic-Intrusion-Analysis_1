"""Run the study in an extracted copy. No arguments runs only the aggregate checks."""
from pathlib import Path
import subprocess,sys,os
root=Path(__file__).resolve().parent
science=root/'code'/'science'
def call(script,*args):
    script=root/script
    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
    print('Running',script.name,*args,flush=True)
    subprocess.run([sys.executable,'-B',str(script),*args],cwd=script.parent,env=env,check=True)
def exp(name,*args):call(science/(name+'.py'),*args)
specs=['17:clean,oof,copies','18:clean,oof,port,copies,raw','U:clean,oof,copies','r17:clean,copies','r18:clean,port,copies,raw']
ds=['17','18','U']
steps=['download','prepare','fit','analysis','cv','baselines','controls','timing','figures','check']
def main():
    args=sys.argv[1:] or ['verify']
    if args==['all']:args=steps
    for step in args:
        if step=='verify':call('verify.py','reference')
        elif step=='download':
            call('cic17/get_inputs.py');call('code/get18.py')
        elif step=='prepare':
            call('cic17/rebuild.py');call('code/samples17.py')
            call('code/fresh17.py');call('code/rebuild18.py')
        elif step=='fit':
            exp('fit',*specs);exp('rules',*[s.replace(',oof','') for s in specs])
        elif step=='analysis':
            exp('probes',*ds);exp('stability');exp('envelope');exp('channels')
            exp('validation');exp('penalties');exp('curves');exp('damage',*ds);exp('port_check')
        elif step=='cv':
            exp('repeat','17','18');exp('compare')
        elif step=='baselines':exp('benchmarks','17','U','18')
        elif step=='controls':
            exp('refit_views',*ds)
            exp('operating_controls','audit',*ds)
            exp('operating_controls','repeat',*ds)
            exp('cutoff_sweep');exp('loss_controls',*ds)
        elif step=='timing':
            exp('runtime_study');exp('runtime_summary')
            exp('runtime_pairs');exp('pair_results');exp('training_cost')
        elif step=='figures':exp('plots')
        elif step=='check':call('verify.py',str(science/'results'))
        else:raise SystemExit('Expected verify, all or one or more stages from '+str(steps))
if __name__=='__main__':main()

