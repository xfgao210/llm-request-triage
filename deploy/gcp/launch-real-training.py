"""CLI controller for a budgeted real admission study.

CPU preflight precedes GPU allocation. The training service lives on the VM,
with bucket-only credentials for periodic result backups. No public IP/port.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--project', required=True)
p.add_argument('--zone', default='us-central1-a')
p.add_argument('--budget-usd', type=float, required=True)
p.add_argument('--max-hours', type=float, required=True)
p.add_argument('--deadline', help='Optional earlier absolute UTC deadline; never extends max-hours')
p.add_argument('--gcloud', default='gcloud')
p.add_argument('--ssh-user', required=True, help='SSH username configured for the temporary VM')
p.add_argument('--bundle', type=Path, default=Path('training-bundle.tar.gz'))
p.add_argument('--constraints', type=Path)
p.add_argument('--output', type=Path, default=Path('control-results'))
p.add_argument('--scripts', type=Path, default=Path(__file__).resolve().parent)
p.add_argument('--resume-preflight', action='store_true',
               help='Resume an existing CPU preflight with its original deadline and resources')
args = p.parse_args()
GCLOUD = args.gcloud
if not 1 < args.budget_usd or not 0 < args.max_hours <= 10:
    p.error('Budget must exceed the $1 setup reserve; runtime must be in (0, 10] hours')
if not args.bundle.is_file():
    p.error('Source bundle does not exist')
PROJECT, ZONE = args.project, args.zone
REGION = ZONE.rsplit('-', 1)[0]
RUN = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S')
CPU, GPU, ROUTER = 'triage-prep-'+RUN, 'triage-train-'+RUN, 'triage-router-'+RUN
BUCKET = PROJECT+'-triage-'+RUN
SA = 'triage-'+RUN
EMAIL = SA+'@'+PROJECT+'.iam.gserviceaccount.com'
OUT = args.output
if not args.resume_preflight:
    OUT.mkdir(parents=True, exist_ok=False)
# $1 download/setup reserve, conservative $3/h allowance for the remaining
# resources. Both this estimate and the VM deadline constrain the run.
HOURS = min(args.max_hours, (args.budget_usd-1.)/3.)
deadline = dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=HOURS)
if args.deadline:
    requested_deadline = dt.datetime.fromisoformat(args.deadline)
    if requested_deadline.tzinfo is None:
        p.error('--deadline requires a timezone')
    deadline = min(deadline, requested_deadline)
train_deadline = deadline-dt.timedelta(minutes=10)
state = dict(run=RUN, project=PROJECT, zone=ZONE, cpu=CPU, gpu=GPU, router=ROUTER,
             bucket=BUCKET, service_account=EMAIL, budget_usd=args.budget_usd,
             hourly_allowance_usd=3, setup_reserve_usd=1, deadline=deadline.isoformat(),
             train_deadline=train_deadline.isoformat(), router_created=False,
             bucket_created=False, service_account_created=False, pga_changed=False,
             training_started=False, final_archive_verified=False)
if args.resume_preflight:
    state = json.loads((OUT/'run.json').read_text(encoding='utf-8'))
    if state['training_started'] or state['project'] != PROJECT or state['zone'] != ZONE:
        raise ValueError('Only a matching CPU-preflight run can be resumed')
    if state['budget_usd'] != args.budget_usd:
        raise ValueError('Resuming cannot change the authorized budget')
    RUN, CPU, GPU, ROUTER = (state[k] for k in ('run', 'cpu', 'gpu', 'router'))
    BUCKET, EMAIL = state['bucket'], state['service_account']
    deadline = dt.datetime.fromisoformat(state['deadline'])
    train_deadline = dt.datetime.fromisoformat(state['train_deadline'])
    if dt.datetime.now(dt.timezone.utc) >= train_deadline:
        raise ValueError('The original training deadline has passed')


def save():
    temp=OUT/'run.json.part';temp.write_text(json.dumps(state,indent=2),encoding='utf-8');temp.replace(OUT/'run.json')


def cli(*args, check=True, timeout=300):
    result=subprocess.run([GCLOUD,*args,'--project='+PROJECT,'--quiet'],
                          capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=timeout)
    with (OUT/'operations.log').open('a',encoding='utf-8') as f:
        f.write(json.dumps(args)+'\n'+result.stdout+result.stderr+'\n')
    if check and result.returncode:
        raise RuntimeError(result.stderr[-2000:])
    return result


def compute(*args, **kwargs):
    return cli('compute',*args,**kwargs)


def ssh(vm, command, **kwargs):
    return compute('ssh',args.ssh_user+'@'+vm,'--zone='+ZONE,'--tunnel-through-iap','--command='+command,**kwargs)


def wait(vm, command, seconds):
    end=time.monotonic()+seconds
    while time.monotonic()<end and (deadline-dt.datetime.now(dt.timezone.utc)).total_seconds()>900:
        r=ssh(vm,command,check=False,timeout=90)
        if r.returncode==0:
            return r.stdout
        if r.returncode==43:
            raise RuntimeError('Preflight failed: '+r.stdout[-2000:])
        print('WAIT',vm,r.returncode,flush=True);time.sleep(20)
    raise TimeoutError('Readiness timeout: '+vm)


common=['--zone='+ZONE,'--machine-type=n1-standard-4','--no-address',
        '--no-restart-on-failure','--maintenance-policy=TERMINATE',
        '--termination-time='+deadline.isoformat(),'--labels=purpose=triage-real-training']
save()
try:
    print('PREFLIGHT_START',json.dumps(state),flush=True)
    if not args.resume_preflight:
        # Read effective availability before spending on preparation.
        project=json.loads(compute('project-info','describe','--format=json').stdout)
        quota=next(q for q in project['quotas'] if q['metric']=='GPUS_ALL_REGIONS')
        if quota['limit']-quota['usage']<1:
            raise RuntimeError('No global GPU quota available')
        cli('services','enable','storage.googleapis.com','iam.googleapis.com')
        cli('storage','buckets','create','gs://'+BUCKET,'--location='+REGION,
            '--uniform-bucket-level-access','--public-access-prevention')
        state['bucket_created']=True;save()
        cli('iam','service-accounts','create',SA,'--display-name=Temporary triage result backup')
        state['service_account_created']=True;save()
        cli('storage','buckets','add-iam-policy-binding','gs://'+BUCKET,
            '--member=serviceAccount:'+EMAIL,'--role=roles/storage.objectUser')
        # The account can access only this private result bucket; no Compute roles/keys.
        subnet=json.loads(compute('networks','subnets','describe','default','--region='+REGION,'--format=json').stdout)
        if not subnet.get('privateIpGoogleAccess',False):
            compute('networks','subnets','update','default','--region='+REGION,'--enable-private-ip-google-access')
            state['pga_changed']=True;save()
        routers=json.loads(compute('routers','list','--format=json').stdout)
        coverage=[r for r in routers if r.get('region','').endswith('/'+REGION)
                  and r.get('network','').endswith('/default') and r.get('nats')]
        if not coverage:
            compute('routers','create',ROUTER,'--region='+REGION,'--network=default')
            state['router_created']=True;save()
            compute('routers','nats','create','triage-nat-'+RUN,'--router='+ROUTER,'--region='+REGION,
                    '--nat-custom-subnet-ip-ranges=default','--auto-allocate-nat-external-ips')
        metadata = 'startup-script='+str(args.scripts/'prepare-training-env.sh')
        if args.constraints:
            metadata += ',triage-constraints='+str(args.constraints.resolve())
        compute('instances','create',CPU,*common,'--instance-termination-action=DELETE',
                '--no-service-account','--no-scopes',
                '--image=pytorch-2-9-cu129-ubuntu-2404-nvidia-580-v20261111',
                '--image-project=deeplearning-platform-release','--boot-disk-size=150GB',
                '--boot-disk-type=pd-balanced','--boot-disk-auto-delete',
                '--metadata-from-file='+metadata)
    wait(CPU,'if [ -f /opt/triage/preflight.failed ]; then sudo tail -n 30 /opt/triage/preflight.log; exit 43; fi; '
         'test -f /opt/triage/preflight.ready',2400)
    print('CPU_PREFLIGHT_PASSED',flush=True)
    (OUT/'preflight.log').write_text(ssh(CPU,'sudo tail -n 100 /opt/triage/preflight.log').stdout,encoding='utf-8')
    compute('instances','stop',CPU,'--zone='+ZONE)
    compute('instances','delete',CPU,'--zone='+ZONE,'--keep-disks=boot')
    compute('instances','create',GPU,*common,'--instance-termination-action=DELETE',
            '--accelerator=type=nvidia-tesla-v100,count=1',
            '--disk=name='+CPU+',boot=yes,auto-delete=yes',
            '--service-account='+EMAIL,'--scopes=https://www.googleapis.com/auth/devstorage.read_write',
            '--metadata-from-file=startup-script='+str(args.scripts/'start-v100-training.sh'))
    wait(GPU,'curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models',900)
    print('BACKEND_READY',flush=True)
    (OUT/'hardware.txt').write_text(ssh(GPU,'nvidia-smi').stdout,encoding='utf-8')
    (OUT/'packages.txt').write_text(ssh(GPU,'cat /opt/triage/v100-packages.txt').stdout,encoding='utf-8')
    cli('storage','cp',str(args.bundle.resolve()),'gs://'+BUCKET+'/inputs/training-bundle.tar.gz')
    config=dict(state)
    config_path=OUT/'config.json'
    config_path.write_text(json.dumps(config,indent=2))
    cli('storage','cp',str(config_path.resolve()),'gs://'+BUCKET+'/inputs/config.json')
    ssh(GPU,'sudo mkdir -p /opt/triage/training && sudo gcloud storage cp gs://'+BUCKET+
        '/inputs/training-bundle.tar.gz /opt/triage/training-bundle.tar.gz --quiet && '
        'sudo tar -xzf /opt/triage/training-bundle.tar.gz -C /opt/triage/training && '
        'sudo gcloud storage cp gs://'+BUCKET+'/inputs/config.json '
        '/opt/triage/training/config.json --quiet')
    # All external packages and model files are cached. Remove our paid NAT now;
    # Private Google Access alone suffices for durable GCS result backups.
    if state['router_created']:
        compute('routers','delete',ROUTER,'--region='+REGION)
        state['router_created']=False;save()
    ssh(GPU,'sudo gcloud storage cp /opt/triage/training/config.json gs://'+BUCKET+'/backup-ready.json')
    check=cli('storage','cat','gs://'+BUCKET+'/backup-ready.json').stdout
    if json.loads(check)['run']!=RUN:
        raise RuntimeError('Durable result backup verification failed')
    command=('sudo systemd-run --unit=triage-training --property=TimeoutStopSec=180 '
             '--setenv=TRIAGE_BUCKET=gs://'+BUCKET+' '
             '--setenv=TRIAGE_TRAIN_DEADLINE='+train_deadline.isoformat()+' '
             '/bin/bash /opt/triage/training/deploy/gcp/run-real-training.sh')
    ssh(GPU,command)
    state['training_started']=True;save()
    print('TRAINING_STARTED',json.dumps(state),flush=True)
    while dt.datetime.now(dt.timezone.utc)<deadline+dt.timedelta(minutes=5):
        final=cli('storage','cat','gs://'+BUCKET+'/final-results.sha256',check=False,timeout=90)
        if final.returncode==0:
            cli('storage','cp','gs://'+BUCKET+'/final-results.tar.gz',str(OUT/'final-results.tar.gz'))
            digest=hashlib.sha256((OUT/'final-results.tar.gz').read_bytes()).hexdigest()
            if digest!=final.stdout.split()[0]:
                raise RuntimeError('Final archive checksum mismatch')
            state['final_archive_verified']=True;save()
            print('FINAL_RESULTS_SAVED',digest,flush=True)
            break
        progress=cli('storage','cat','gs://'+BUCKET+'/results/status.json',check=False,timeout=90)
        if progress.returncode==0:
            (OUT/'training-status.json').write_text(progress.stdout,encoding='utf-8')
            status=json.loads(progress.stdout)
            print('TRAINING_PROGRESS',status.get('state'),status.get('last_episode'),flush=True)
        desc=compute('instances','describe',GPU,'--zone='+ZONE,'--format=value(status)',check=False)
        if desc.returncode or desc.stdout.strip()=='TERMINATED':
            break
        time.sleep(45)
except Exception as exc:
    state['error']=str(exc);save();print('CONTROLLER_ERROR',str(exc),flush=True)
finally:
    # Preserve bucket contents first; they remain durable even if this shell dies.
    if state['bucket_created']:
        cli('storage','rsync','--recursive','gs://'+BUCKET,str(OUT/'bucket-backup'),check=False)
    for vm in (GPU,CPU):
        desc=compute('instances','describe',vm,'--zone='+ZONE,'--format=json',check=False)
        if desc.returncode==0:
            (OUT/(vm+'.json')).write_text(desc.stdout)
            serial=compute('instances','get-serial-port-output',vm,'--zone='+ZONE,check=False)
            (OUT/(vm+'-serial.log')).write_text(serial.stdout[-30000:])
            compute('instances','delete',vm,'--zone='+ZONE,'--delete-disks=all',check=False)
    # A failed GPU insertion may leave the detached CPU boot disk.
    compute('disks','delete',CPU,'--zone='+ZONE,check=False)
    if state['router_created']:
        compute('routers','delete',ROUTER,'--region='+REGION,check=False)
    if state['service_account_created']:
        cli('iam','service-accounts','delete',EMAIL,check=False)
    if state['pga_changed']:
        compute('networks','subnets','update','default','--region='+REGION,
                '--no-enable-private-ip-google-access',check=False)
    save()
    print('CONTROLLER_FINISHED_RESULTS_IN',str(OUT),'BUCKET',BUCKET,flush=True)
