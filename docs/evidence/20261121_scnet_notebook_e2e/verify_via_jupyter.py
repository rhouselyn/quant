import base64,json,logging,pathlib,queue,secrets,socket,subprocess,sys,threading,time,warnings
warnings.filterwarnings('ignore')
import paramiko,websocket
logging.getLogger('paramiko').setLevel(logging.CRITICAL)
AB=r'C:\Users\14815\AppData\Local\npm-cache\_npx\6de2aa2fded2970c\node_modules\agent-browser\bin\agent-browser-win32-x64.exe'
SESSION='scnet-2602bc218ff6'
TAG='codex_e2e_20261121_3c49'
ORIGIN='https://n-2120066740007739393.zzai.scnet.cn:58043'
BASE='/jupyter-forward/2120066740007739393/'
def browser(*args):
    r=subprocess.run([AB,'--session',SESSION,*args],capture_output=True,text=True,encoding='utf-8',timeout=40)
    if r.returncode:raise RuntimeError(r.stderr or r.stdout)
    return r.stdout
js="""(async()=>{const xsrf=decodeURIComponent((document.cookie.split('; ').find(x=>x.startsWith('_xsrf='))||'').slice(6));const r=await fetch('/jupyter-forward/2120066740007739393/api/terminals',{method:'POST',headers:{'X-XSRFToken':xsrf}});if(!r.ok)throw Error('terminal '+r.status);return await r.json();})()"""
term=json.loads(browser('eval','-b',base64.b64encode(js.encode()).decode()))['name']
cookies=json.loads(browser('cookies','--json'))['data']['cookies']
host=ORIGIN.split('//')[1].split(':')[0]
matching=[c for c in cookies if host==c['domain'].lstrip('.') or host.endswith('.'+c['domain'].lstrip('.'))]
assert matching,'Missing authenticated browser session'
ws=websocket.create_connection(ORIGIN.replace('https:','wss:')+BASE+'terminals/websocket/'+term,cookie='; '.join(c['name']+'='+c['value'] for c in matching),origin=ORIGIN,http_proxy_host='127.0.0.1',http_proxy_port=7897,timeout=20)
nonce='SCNET_'+secrets.token_hex(8)
remote="""import socket,sys,os,tty,termios,select,base64,time
fd=sys.stdin.fileno();old=termios.tcgetattr(fd);s=socket.create_connection(('127.0.0.1',22),timeout=8)
try:
 tty.setraw(fd);print('NONCE_READY',flush=True);pending=b'';deadline=time.monotonic()+60
 while time.monotonic()<deadline:
  ready,_,_=select.select([fd,s],[],[],1)
  if s in ready:
   data=s.recv(32768)
   if not data:
    print('NONCE_EOF',flush=True);break
   print('NONCE_DATA:'+base64.b64encode(data).decode(),flush=True)
  if fd in ready:
   pending+=os.read(fd,65536)
   while b'\\n' in pending:
    line,pending=pending.split(b'\\n',1)
    if line==b'X':raise SystemExit
    if line:s.sendall(base64.b64decode(line,validate=True))
except Exception as e:
 print('NONCE_ERROR:'+repr(e),flush=True);raise
finally:
 s.close();termios.tcsetattr(fd,termios.TCSANOW,old);print('NONCE_END',flush=True)
""".replace('NONCE',nonce)
code=base64.b64encode(remote.encode()).decode()
ws.send(json.dumps(['stdin','python -u -c "import base64;exec(base64.b64decode(\x27'+code+'\x27))"\r']))
ready=threading.Event();incoming=queue.Queue();stop=threading.Event()
def reader():
    pending='';active=False
    try:
        while not stop.is_set():
            m=json.loads(ws.recv())
            if m[0]!='stdout':continue
            pending+=m[1]
            while '\n' in pending:
                line,pending=pending.split('\n',1);line=line.strip('\r')
                if nonce+'_READY' in line:active=True;ready.set()
                elif active and line.startswith(nonce+'_DATA:'):incoming.put(base64.b64decode(line.split(':',1)[1]))
                elif active and nonce+'_ERROR:' in line:print(line,flush=True)
                elif active and nonce+'_EOF' in line:print('REMOTE_SSH_CLOSED',flush=True)
                elif active and nonce+'_END' in line:incoming.put(b'');return
    except Exception as e:print('BRIDGE_READER_ERROR',type(e).__name__,str(e),flush=True);incoming.put(b'');ready.set()
thread=threading.Thread(target=reader,daemon=True);thread.start()
class Bridge:
    def __init__(self):self.buf=b'';self.timeout=15;self._closed=False
    def settimeout(self,t):self.timeout=t
    def recv(self,n):
        if not self.buf:
            try:self.buf=incoming.get(timeout=self.timeout)
            except queue.Empty:raise socket.timeout()
        data,self.buf=self.buf[:n],self.buf[n:];return data
    def send(self,b):ws.send(json.dumps(['stdin',base64.b64encode(b).decode()+'\n']));return len(b)
    def sendall(self,b):self.send(b)
    def getpeername(self):return ('127.0.0.1',22)
    def close(self):
        if not self._closed:
            self._closed=True
            try:ws.send(json.dumps(['stdin','X\n']))
            except Exception:pass
bridge=Bridge();client=paramiko.SSHClient();client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
try:
    assert ready.wait(15),'Relay failed to start'
    client.connect('scnet-jupyter-bridge',username='root',sock=bridge,key_filename=r'C:\Users\14815\.sclaw\workspace\ai_key\id_ed25519',look_for_keys=False,allow_agent=False,timeout=15,banner_timeout=15,auth_timeout=15)
    _,stdout,stderr=client.exec_command('python /root/private_data/'+TAG+'/probe.py',timeout=20)
    result=stdout.read().decode();error=stderr.read().decode();status=stdout.channel.recv_exit_status()
    assert status==0,(status,error)
    data=json.loads(result);assert data['status']=='PASS' and data['authorized_key_present'] and data['uid']==0
    print(json.dumps(data,ensure_ascii=False,indent=2))
    pathlib.Path(__file__).with_name('run_'+str(data['run_count'])+'.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
finally:
    client.close();bridge.close();time.sleep(1);stop.set();ws.close();thread.join(timeout=2)
    cleanup="""(async()=>{const xsrf=decodeURIComponent((document.cookie.split('; ').find(x=>x.startsWith('_xsrf='))||'').slice(6));const r=await fetch('BASEapi/terminals/TERM',{method:'DELETE',headers:{'X-XSRFToken':xsrf}});if(!r.ok)throw Error('terminal cleanup '+r.status);return {terminal_closed:true};})()""".replace('BASE',BASE).replace('TERM',term)
    browser('eval','-b',base64.b64encode(cleanup.encode()).decode())
