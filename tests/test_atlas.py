"""Standard-library tests of the bilingual atlas and its scientific links."""
import importlib.util
import json
import re
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
D = json.loads((DOCS / 'atlas-data.json').read_text(encoding='utf-8'))

class AtlasTests(unittest.TestCase):
    def test_nodes_complete_and_unique(self):
        ids = [n['id'] for n in D['nodes']]
        self.assertEqual(len(ids), 42)
        self.assertEqual(len(set(ids)), len(ids))
        for n in D['nodes']:
            self.assertTrue(re.fullmatch(r'[a-z0-9]+', n['id']))
            self.assertIn(n['track'], range(len(D['tracks'])))
            for k in ('title','question','explain','mechanism','scope'):
                self.assertEqual(set(n[k]), {'en','es'})
                self.assertTrue(all(v.strip() for v in n[k].values()))
            self.assertTrue(n['formula'] and n['ref'] and n['section'])
            for lang in ('en','es'):
                self.assertLessEqual(n['pages'][lang], D['source']['pages'][lang])
                self.assertGreaterEqual(n['pages'][lang], 1)
    def test_graph_relations_and_connectivity(self):
        ids = {n['id'] for n in D['nodes']}; pairs=set(); adjacent={n:set() for n in ids}
        self.assertEqual(len(D['edges']),56)
        for e in D['edges']:
            self.assertIn(e['a'],ids);self.assertIn(e['b'],ids);self.assertNotEqual(e['a'],e['b'])
            key=(e['a'],e['b']);self.assertNotIn(key,pairs);pairs.add(key)
            self.assertIn(e['kind'], {'method','realisation','completion','boundary','evidence'})
            self.assertEqual(set(e['label']),{'en','es'});self.assertTrue(all(e['label'].values()))
            adjacent[e['a']].add(e['b']);adjacent[e['b']].add(e['a'])
        reached={'contract'};stack=['contract']
        while stack:
            for n in adjacent[stack.pop()]-reached:
                reached.add(n);stack.append(n)
        self.assertEqual(reached,ids)
    def test_full_manuscript_scope(self):
        sections=set()
        for n in D['nodes']:
            sections.update(int(x) for x in re.findall(r'§(\d+)',n['section']))
        # The opening concept covers sections 1 and 2; 2 is also explicit in later nodes.
        self.assertEqual(sections,set(range(1,16)))
        self.assertEqual([a['letter'] for a in D['appendices']],list('ABCDEFGHI'))
        for a in D['appendices']:self.assertIn(a['node'],{n['id'] for n in D['nodes']})
    def test_evidence_paths(self):
        tasks=set(D['tasks']);self.assertEqual(len(tasks),22)
        self.assertEqual({t for n in D['nodes'] for t in n['tasks']},tasks)
        for t,p in D['tasks'].items():
            self.assertTrue((ROOT/p).is_file(),p)
            self.assertTrue((ROOT/'release_evidence'/t/'stdout.log').is_file(),t)
        recorded=json.loads((ROOT/'release_evidence/replay.json').read_text(encoding='utf-8'))
        self.assertEqual({r['task'] for r in recorded['runs']},tasks)
        self.assertTrue(all(r['exit_code']==0 for r in recorded['runs']))
    def test_deterministic_offline_build(self):
        spec=importlib.util.spec_from_file_location('atlas_builder',DOCS/'build_atlas.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        html=(DOCS/'index.html').read_text(encoding='utf-8')
        self.assertEqual(html,mod.render())
        self.assertNotRegex(html,r'<script[^>]+src=')
        self.assertNotRegex(html,r'<link[^>]+rel=[\"\']stylesheet')
        payload=re.search(r'<script type="application/json" id="atlasData">(.*?)</script>',html,re.S).group(1)
        self.assertEqual(json.loads(payload),D)

if __name__=='__main__':unittest.main()
