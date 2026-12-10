"""Small loopback CUDA backend for a local presentation, not a vLLM benchmark.

Uses already-downloaded safetensors and a simple fixed-batch Transformers worker.
It exposes the completion subset required by live_learned_demo. Streaming text
is returned after a batch finishes; do not interpret this as per-token TTFT.
"""
import argparse
from collections import deque
from dataclasses import dataclass, field
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time


@dataclass
class Job:
    prompt: list
    output_tokens: int
    done: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False
    text: str = ''
    error: str = ''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--port',type=int,default=8000)
    parser.add_argument('--max-batch-size',type=int,default=4,choices=range(1,17))
    args=parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required; CPU fallback is disabled')
    source=json.loads((args.model_dir/'source.json').read_text(encoding='utf8'))
    if source['model_id']!='Qwen/Qwen2.5-0.5B-Instruct':
        raise ValueError('Expected the recorded Qwen2.5-0.5B-Instruct model')
    for name in ('model.safetensors','config.json','tokenizer.json','tokenizer_config.json'):
        if hashlib.sha256((args.model_dir/name).read_bytes()).hexdigest()!=source['files_sha256'][name]:
            raise ValueError('Model checksum mismatch: '+name)
    tokenizer=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,
        trust_remote_code=False,use_safetensors=True,dtype=torch.float16,
        attn_implementation='sdpa').to('cuda').eval()
    pad=tokenizer.pad_token_id

    def generate(jobs):
        longest=max(len(j.prompt) for j in jobs)
        tokens=torch.full((len(jobs),longest),pad,dtype=torch.long,device='cuda')
        mask=torch.zeros_like(tokens)
        for i,j in enumerate(jobs):
            tokens[i,-len(j.prompt):]=torch.tensor(j.prompt,device='cuda')
            mask[i,-len(j.prompt):]=1
        length=max(j.output_tokens for j in jobs)
        config=GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=length,
            min_new_tokens=length,eos_token_id=None,pad_token_id=pad,use_cache=True)
        with torch.inference_mode():
            output=model.generate(input_ids=tokens,attention_mask=mask,generation_config=config)
        for i,j in enumerate(jobs):
            # Shorter requests use only their requested generated prefix. The
            # simple batch can perform extra work; this is not the study backend.
            j.text=tokenizer.decode(output[i,longest:longest+j.output_tokens].tolist(),skip_special_tokens=False)

    generate([Job([1000]*32,8)])
    pending=deque()
    condition=threading.Condition()

    def worker():
        while True:
            with condition:
                condition.wait_for(lambda:bool(pending))
                condition.wait(timeout=.005)
                batch=[]
                while pending and len(batch)<args.max_batch_size:
                    job=pending.popleft()
                    if not job.cancelled:batch.append(job)
            if not batch:continue
            try:generate(batch)
            except Exception as error:
                for job in batch:job.error=type(error).__name__+': '+str(error)
            finally:
                for job in batch:job.done.set()

    threading.Thread(target=worker,name='cuda-demo-batches',daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'

        def log_message(self,*args):pass

        def json_response(self,value,status=200):
            encoded=json.dumps(value).encode()
            self.send_response(status);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(encoded)));self.end_headers();self.wfile.write(encoded)

        def do_GET(self):
            if self.path!='/v1/models':return self.json_response({'error':'Not found'},404)
            self.json_response(dict(data=[dict(id=source['model_id'])],backend='PyTorch CUDA demo',
                gpu=torch.cuda.get_device_name(0),max_batch_size=args.max_batch_size,
                model_revision=source['revision']))

        def do_POST(self):
            if self.path!='/v1/completions':return self.json_response({'error':'Not found'},404)
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=131072:raise ValueError('Request size')
                body=json.loads(self.rfile.read(size));prompt=body['prompt'];length=body['max_tokens']
                if body.get('model')!=source['model_id'] or body.get('stream') is not True or body.get('ignore_eos') is not True:
                    raise ValueError('Expected the demo model, streaming, and fixed output length')
                if not isinstance(prompt,list) or not 1<=len(prompt)<=2048 or any(type(t) is not int or not 0<=t<model.config.vocab_size for t in prompt):
                    raise ValueError('Invalid token prompt')
                if type(length) is not int or not 1<=length<=256:raise ValueError('Invalid output length')
            except (KeyError,ValueError,TypeError):return self.json_response({'error':'Invalid demo request'},400)
            job=Job(prompt,length)
            with condition:
                if len(pending)>=64:return self.json_response({'error':'Backend queue is full'},503)
                pending.append(job);condition.notify()
            self.send_response(200);self.send_header('Content-Type','text/event-stream')
            self.send_header('Cache-Control','no-cache');self.send_header('Connection','close');self.end_headers()
            try:
                self.wfile.write(b': accepted\n\n');self.wfile.flush()
                started=time.monotonic()
                while not job.done.wait(.5):
                    if time.monotonic()-started>180:
                        job.cancelled=True
                        raise TimeoutError('Backend generation exceeded its limit')
                    self.wfile.write(b': generating\n\n');self.wfile.flush()
                if job.error:
                    item=dict(error=job.error)
                else:
                    item=dict(choices=[dict(text=job.text)],usage=dict(prompt_tokens=len(prompt),completion_tokens=length))
                self.wfile.write(('data: '+json.dumps(item)+'\n\ndata: [DONE]\n\n').encode());self.wfile.flush()
            except (BrokenPipeError,ConnectionError,OSError,TimeoutError):
                job.cancelled=True
            self.close_connection=True

    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    server.daemon_threads=True
    print(json.dumps(dict(status='ready',url=f'http://127.0.0.1:{args.port}',
        model=source['model_id'],revision=source['revision'],gpu=torch.cuda.get_device_name(0),
        backend='PyTorch CUDA demo',max_batch_size=args.max_batch_size)),flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
