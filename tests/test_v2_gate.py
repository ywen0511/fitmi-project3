import hashlib,unittest,sys,json,tempfile,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
GATE=ROOT/'scripts/v2_feedback_gate.py'
class Feedback(unittest.TestCase):
    def test_reference(self):
        source=(ROOT/'AGENTS.md').read_text().split('```python\n')[1].split('```')[0].encode()
        self.assertEqual(source,GATE.read_bytes())
        self.assertEqual(hashlib.sha256(source).hexdigest(),'8a17684f8c441b7db110076065f26747369e55291ec4b224b3305fdd7cdfacb5')
    def test_adversarial(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            h=lambda x:hashlib.sha256(x.encode()).hexdigest()
            keys=[h('a'),h('b')]
            (p/'ids').write_text(json.dumps(keys))
            (p/'fit').write_text('fit')
            for test,reason in [('responsive',''),('offset','no detectable'),('drop','incomplete'),('swapped','wrong fitted'),('private','private or future')]:
                l=list(range(64));u=[v+3 for v in l]
                if test!='offset':u[0]=100
                a=dict(checkpoint=h('wrong' if test=='swapped' else 'fit'),low=l,high=u,replay_low=l,replay_high=u,
                       frozen_low=l,frozen_high=l,private_low=u if test=='private' else l,private_high=u)
                (p/'trace').write_text(''.join(json.dumps(dict(a,probe=k))+'\n' for k in keys[:1 if test=='drop' else 2]))
                r=subprocess.run([sys.executable,GATE,p/'ids',p/'trace',p/'fit'],capture_output=True,text=True)
                self.assertEqual(r.returncode!=0,bool(reason))
                self.assertIn(reason,r.stderr)
