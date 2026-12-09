import tempfile, unittest
from pathlib import Path
from coding_dataset import normalize_record, prepare_pairs, split_pairs
from autonomous_memory import AutonomousMemory
class PipelineTests(unittest.TestCase):
    def test_normalize(self): self.assertEqual(normalize_record({'instruction':'Write a function','output':'def f(): pass'})['response'],'def f(): pass')
    def test_skip_unpaired(self): self.assertIsNone(normalize_record({'text':'just code'}))
    def test_split(self):
        a,b=split_pairs([{'user_text':str(i),'response':'x'} for i in range(20)]); self.assertEqual(len(a)+len(b),20); self.assertTrue(a and b)
    def test_memory_feedback(self):
        with tempfile.TemporaryDirectory() as d:
            m=AutonomousMemory(Path(d)/'m.db'); m.add_turn('c','user','help'); self.assertEqual(len(m.recent_context('c')),1)
            m.remember('u','User prefers Python',.8); self.assertTrue(m.retrieve('u','Python'))
            m.submit_feedback('prompt','better answer'); row=m.review_feedback()[0]; m.approve_feedback(row['id']); self.assertEqual(len(m.review_feedback('approved')),1)
if __name__=='__main__': unittest.main()
