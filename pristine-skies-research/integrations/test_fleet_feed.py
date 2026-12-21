import contextlib,hashlib,json,sqlite3,tempfile,unittest
from pathlib import Path
from fleet_feed import records,progress,folder_for

class FleetFeedTests(unittest.TestCase):
    def fixture(self,root):
        db=sqlite3.connect(root/'fleet.sqlite3')
        db.execute('CREATE TABLE meta(name TEXT,value TEXT)')
        state={'pid':10,'status':'running','active':[{'job_id':'PS-TW01-000001','family':'PS-TW01','stage':'C:/private/source','round':1,'configuration':1}],
               'max_workers':6,'cpus_per_solver':2,'catalog':[{'id':'PS-TW01','name':'Tube wing','enabled':True,'role':'candidate'}]}
        db.execute('INSERT INTO meta VALUES(?,?)',('live_status',json.dumps(state)))
        db.execute('CREATE TABLE jobs(job_id TEXT,candidate_sha256 TEXT,record_path TEXT,record_sha256 TEXT)')
        row={'job_id':'PS-TW01-000001','candidate_sha256':'a'*64,'family':'PS-TW01','round':1,
             'requirement_version':'3.1.0','native_calls':2,'status':'Unverified','blockers':['Ring circulation unverified'],
             'verified_feasible':False,'benchmark_reached':False,'burned_block_fuel_kg':None}
        raw=json.dumps(row).encode();(root/'r.json').write_bytes(raw)
        db.execute('INSERT INTO jobs VALUES(?,?,?,?)',(row['job_id'],row['candidate_sha256'],'r.json',hashlib.sha256(raw).hexdigest()))
        db.commit();db.close()
    def test_actual_concurrency_and_private_paths_are_separate(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            p=progress(root,lambda pid:True)
            self.assertEqual(p['maxWorkers'],6);self.assertEqual(len(p['active']),1)
            self.assertNotIn('C:/private',json.dumps(p));self.assertTrue(p['catalog'][0]['enabled'])
            self.assertEqual(progress(root,lambda pid:False)['state'],'blocked')
            self.assertEqual(progress(root,lambda pid:False)['active'],[])
    def test_unverified_geometry_never_becomes_a_fuel_result(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root);r=records(root,'3.1.0')[0]
            self.assertIsNone(r['fuelKg']);self.assertFalse(r['verified']);self.assertFalse(r['benchmarkMet'])
            self.assertEqual(r['nativeCalls'],2)
    def test_changed_committed_record_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root);(root/'r.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'checksum'):records(root,'3.1.0')
    def test_outside_record_and_run_paths_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            with contextlib.closing(sqlite3.connect(root/'fleet.sqlite3')) as db:
                db.execute("UPDATE jobs SET record_path='../secret.json'");db.commit()
            with self.assertRaisesRegex(ValueError,'outside'):records(root,'3.1.0')
            with self.assertRaisesRegex(ValueError,'Invalid'):folder_for(root,{'activeFleet':'../escape'})
    def test_cached_positive_without_revalidation_adapter_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root);p=root/'r.json';r=json.loads(p.read_text())
            r.update(verified_feasible=True,benchmark_reached=True,burned_block_fuel_kg=14000)
            raw=json.dumps(r).encode();p.write_bytes(raw)
            with contextlib.closing(sqlite3.connect(root/'fleet.sqlite3')) as db:
                db.execute('UPDATE jobs SET record_sha256=?',(hashlib.sha256(raw).hexdigest(),));db.commit()
            result=records(root,'3.1.0')[0]
            self.assertFalse(result['verified']);self.assertFalse(result['benchmarkMet'])

if __name__=='__main__':unittest.main()
