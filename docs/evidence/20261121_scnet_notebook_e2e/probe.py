import pathlib,json,hashlib,socket,os,stat
base=pathlib.Path(__file__).parent
expected={'input.json': 'ee22923d8badf0d151d10e66c38c19b76e3901bbf6c4246aa85fc88d416a67f9', 'fixture.bin': '40aff2e9d2d8922e47afd4648e6967497158785fbd1da870e7110266bf944880', 'system_marker.txt': '5b837a4a633414ec35e8480da6323fc9d429154b07776d0c088d243c65a08baf'}
for name,digest in expected.items():
    path=pathlib.Path('/root/codex_e2e_20261121_3c49/system_marker.txt') if name=='system_marker.txt' else base/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest, name+' hash mismatch'
data=json.loads((base/'input.json').read_text(encoding='utf-8'))
assert data['values']==[3,5,8]
assert (base/'fixture.bin').read_bytes()==bytes(range(256))
keys=pathlib.Path('/root/.ssh/authorized_keys')
assert 'AAAAC3NzaC1lZDI1NTE5AAAAIKbCEc5z9rFRJv/xj9CcDh5hNUCISaJezs2Bi7lv4zBg' in keys.read_text(), 'SSH public key missing'
assert stat.S_IMODE(keys.stat().st_mode)==0o600
result_path=base/'result.json'
count=json.loads(result_path.read_text())['run_count']+1 if result_path.exists() else 1
result={'status':'PASS','run_count':count,'hostname':socket.gethostname(),'uid':os.getuid(),'hashes':expected,'authorized_key_present':True}
result_path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
