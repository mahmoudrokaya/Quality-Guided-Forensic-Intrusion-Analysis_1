import xml.etree.ElementTree as ET
import hashlib,requests,time,json,concurrent.futures,threading
from pathlib import Path
from urllib.parse import quote
root=Path(__file__).resolve().parent
d=root/'original18'
d.mkdir(exist_ok=True)
url='https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com/'
prefix='Processed Traffic Data for ML Algorithms/'
def log(*args):
    with open(root/'fetch.log','a',encoding='utf8') as g:print(time.ctime(),*args,file=g)
def get(data):
    key,n,tag=data
    f=d/Path(key).name
    s=requests.Session()
    link=url+quote(key)
    for i in range(12):
        start=f.stat().st_size if f.exists() else 0
        if start==n:break
        try:
            with s.get(link,stream=True,headers={'Range':'bytes=%s-'%start} if start else {}, timeout=(15,65)) as r:
                r.raise_for_status()
                if start and (r.status_code!=206 or not r.headers['Content-Range'].startswith('bytes '+str(start)+'-')):raise ValueError('Range mismatch')
                if r.headers['ETag'].strip('"')!=tag:raise ValueError('Unexpected ETag')
                log('start',f.name,start,n)
                with f.open('ab') as g:
                    for chunk in r.iter_content(1024*1024):g.write(chunk)
        except Exception as e:
            log(f.name,repr(e))
            time.sleep(2+i)
    assert f.stat().st_size==n
    with f.open('rb') as g:sha=hashlib.file_digest(g,'sha256').hexdigest()
    log('complete',f.name,n,sha)
    return dict(file=f.name,bytes=n,ETag=tag,sha256=sha,url=link)
if __name__=='__main__':
    r=requests.get(url+'?list-type=2&prefix='+quote(prefix[:-1]),timeout=40)
    r.raise_for_status()
    files=[(a.findtext('{*}Key'),int(a.findtext('{*}Size')),a.findtext('{*}ETag').strip('"')) for a in ET.fromstring(r.content).findall('{*}Contents') if a.findtext('{*}Key').endswith('.csv')]
    assert len(files)==10
    (root/'objects.json').write_text(json.dumps(files,indent=2))
    with concurrent.futures.ThreadPoolExecutor(3) as pool:out=list(pool.map(get,files))
    (root/'sources18.json').write_text(json.dumps(out,indent=2))
